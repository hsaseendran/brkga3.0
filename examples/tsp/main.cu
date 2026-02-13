#include <brkga3/brkga.cuh>
#include <brkga3/config.hpp>
#include <brkga3/types.cuh>

#include "tsp_decoder.cuh"
#include "tsp_instance.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <chrono>
#include <memory>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <tsp_file> [num_gpus] [num_populations] [pop_size] [generations] [seed]\n",
                     argv[0]);
        return 1;
    }

    const std::string tsp_file = argv[1];
    const int num_gpus     = (argc > 2) ? std::atoi(argv[2]) : 1;
    const int num_pops     = (argc > 3) ? std::atoi(argv[3]) : 1;
    const int pop_size     = (argc > 4) ? std::atoi(argv[4]) : 512;
    const int generations  = (argc > 5) ? std::atoi(argv[5]) : 1000;
    const int seed         = (argc > 6) ? std::atoi(argv[6]) : 42;

    // --- Load TSP instance ---
    std::printf("Loading TSP instance: %s\n", tsp_file.c_str());
    auto instance = tsp::loadTSPLIB(tsp_file);
    std::printf("  Name: %s\n", instance.name.c_str());
    std::printf("  Cities: %u\n", instance.n);

    // --- Configure BRKGA ---
    auto cfg = brkga3::BrkgaConfig::Builder()
        .chromosomeLength(instance.n)
        .decodeMode(brkga3::DecodeMode::PERMUTATION)
        .optimizationSense(brkga3::OptimizationSense::MINIMIZE)
        .populationSize(pop_size)
        .numElites(25)
        .numMutants(25)
        .numParents(2, brkga3::BiasType::LINEAR, 1)
        .numGpus(num_gpus)
        .numPopulations(num_pops)
        .migrationInterval(50)
        .numElitesToMigrate(2)
        .threadsPerBlock(256)
        .seed(seed)
        .build();

    // Override bias CDF to match paper's rho=0.75 (classic 2-parent BRKGA)
    cfg.bias_cdf = {0.75f, 1.0f};

    std::printf("\nBRKGA Configuration:\n");
    std::printf("  GPUs:        %u\n", cfg.num_gpus);
    std::printf("  Pops/GPU:    %u\n", cfg.num_populations);
    std::printf("  Total pops:  %u\n", cfg.totalPopulations());
    std::printf("  Pop size:    %u (per population)\n", cfg.population_size);
    std::printf("  Elites:      %u\n", cfg.num_elites);
    std::printf("  Mutants:     %u\n", cfg.num_mutants);
    std::printf("  Crossover:   %u\n", cfg.num_crossover);
    std::printf("  Parents:     %u\n", cfg.num_parents);
    std::printf("  Generations: %d\n", generations);

    // --- Create decoder factory ---
    auto decoder_factory = [&](int gpu_id) -> std::unique_ptr<brkga3::GpuDecoder> {
        return std::make_unique<tsp::TspDecoder>(instance.distances, instance.n);
    };

    // --- Initialize BRKGA ---
    std::printf("\nInitializing BRKGA...\n");
    brkga3::Brkga brkga(cfg, decoder_factory);

    // --- Run evolution ---
    std::printf("\nStarting evolution...\n");
    auto t_start = std::chrono::high_resolution_clock::now();

    for (int g = 1; g <= generations; ++g) {
        brkga.evolve();

        if (g % 100 == 0 || g == 1) {
            auto best = brkga.getBestFitness();
            auto t_now = std::chrono::high_resolution_clock::now();
            double elapsed_s = std::chrono::duration<double>(t_now - t_start).count();
            std::printf("  Gen %5d | Best: %12.2f | Time: %.3fs\n",
                        g, best, elapsed_s);
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double evo_s = std::chrono::duration<double>(t_end - t_start).count();

    // --- Results ---
    auto best_fitness = brkga.getBestFitness();
    auto best_perm = brkga.getBestPermutation();

    std::printf("\n--- Results ---\n");
    std::printf("Best fitness: %.2f\n", best_fitness);
    std::printf("Total time:   %.3f s\n", evo_s);
    std::printf("Time/gen:     %.3f ms\n", evo_s / generations * 1000.0);
    std::printf("Tour: ");
    for (std::uint32_t i = 0; i < std::min(instance.n, 20u); ++i) {
        std::printf("%u ", best_perm[i]);
    }
    if (instance.n > 20) std::printf("...");
    std::printf("\n");

    if (instance.optimal > 0) {
        float gap = (best_fitness - instance.optimal) / instance.optimal * 100.0f;
        std::printf("Known optimal: %.2f (gap: %.2f%%)\n",
                    instance.optimal, gap);
    }

    return 0;
}
