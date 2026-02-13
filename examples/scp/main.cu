#include <brkga3/brkga.cuh>
#include <brkga3/config.hpp>
#include <brkga3/types.cuh>

#include "scp_decoder.cuh"
#include "scp_instance.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <chrono>
#include <memory>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <scp_file> [num_gpus] [pop_size] [generations]\n",
                     argv[0]);
        return 1;
    }

    const std::string scp_file = argv[1];
    const int num_gpus     = (argc > 2) ? std::atoi(argv[2]) : 1;
    const int pop_size     = (argc > 3) ? std::atoi(argv[3]) : 512;
    const int generations  = (argc > 4) ? std::atoi(argv[4]) : 1000;

    // --- Load SCP instance ---
    std::printf("Loading SCP instance: %s\n", scp_file.c_str());
    auto instance = scp::loadORLibrary(scp_file);
    std::printf("  Name:     %s\n", instance.name.c_str());
    std::printf("  Elements: %u\n", instance.n_elements);
    std::printf("  Sets:     %u\n", instance.n_sets);

    // --- Configure BRKGA ---
    // SCP uses CHROMOSOME mode (no permutation needed)
    auto cfg = brkga3::BrkgaConfig::Builder()
        .chromosomeLength(instance.n_sets)
        .decodeMode(brkga3::DecodeMode::CHROMOSOME)
        .optimizationSense(brkga3::OptimizationSense::MINIMIZE)
        .populationSize(pop_size)
        .elitePercentage(0.10f)
        .mutantPercentage(0.10f)
        .numParents(3, brkga3::BiasType::LINEAR, 1)
        .numGpus(num_gpus)
        .migrationInterval(50)
        .numElitesToMigrate(2)
        .threadsPerBlock(256)
        .seed(42)
        .build();

    std::printf("\nBRKGA Configuration:\n");
    std::printf("  GPUs:        %u\n", cfg.num_gpus);
    std::printf("  Pop size:    %u (per GPU)\n", cfg.population_size);
    std::printf("  Chrom len:   %u (= n_sets)\n", cfg.chromosome_length);
    std::printf("  Elites:      %u\n", cfg.num_elites);
    std::printf("  Mutants:     %u\n", cfg.num_mutants);
    std::printf("  Crossover:   %u\n", cfg.num_crossover);
    std::printf("  Generations: %d\n", generations);

    // --- Create decoder factory ---
    auto decoder_factory = [&](int gpu_id) -> std::unique_ptr<brkga3::GpuDecoder> {
        return std::make_unique<scp::ScpDecoder>(
            instance.costs, instance.set_covers, instance.set_offsets,
            instance.n_elements);
    };

    // --- Run BRKGA ---
    std::printf("\nStarting evolution...\n");
    auto t_start = std::chrono::high_resolution_clock::now();

    brkga3::Brkga brkga(cfg, decoder_factory);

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
    double total_s = std::chrono::duration<double>(t_end - t_start).count();

    // --- Results ---
    auto best_fitness = brkga.getBestFitness();
    auto best_chromosome = brkga.getBestChromosome();

    // Count selected sets
    std::uint32_t selected_count = 0;
    for (std::uint32_t s = 0; s < instance.n_sets; ++s) {
        if (best_chromosome[s] < 0.5f) selected_count++;
    }

    std::printf("\n--- Results ---\n");
    std::printf("Best fitness:    %.2f\n", best_fitness);
    std::printf("Selected sets:   %u / %u\n", selected_count, instance.n_sets);
    std::printf("Total time:      %.3f s\n", total_s);
    std::printf("Time/gen:        %.3f ms\n", total_s / generations * 1000.0);

    if (instance.optimal > 0) {
        float gap = (best_fitness - instance.optimal) / instance.optimal * 100.0f;
        std::printf("Known optimal:   %.2f (gap: %.2f%%)\n",
                    instance.optimal, gap);
    }

    return 0;
}
