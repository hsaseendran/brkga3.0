#include <brkga3/island_manager.cuh>
#include <brkga3/kernels/evolve.cuh>
#include <brkga3/kernels/transpose.cuh>
#include <brkga3/kernels/sort.cuh>
#include <brkga3/utils/cuda_check.cuh>
#include <brkga3/utils/log.hpp>

#include <algorithm>
#include <limits>
#include <utility>

namespace brkga3 {

// ============================================================================
// Construction / Destruction
// ============================================================================

IslandManager::IslandManager(const BrkgaConfig& cfg, DecoderFactory factory)
    : cfg_(cfg)
{
    const int num_gpus = static_cast<int>(cfg_.num_gpus);
    const int available = getDeviceCount();

    if (num_gpus > available) {
        log::error("Requested %d GPUs but only %d available", num_gpus, available);
        throw std::runtime_error("Insufficient GPUs");
    }

    log::info("Initializing %d GPU island(s)", num_gpus);

    // Enable P2P access between all GPU pairs (for migration)
    if (num_gpus > 1) {
        for (int i = 0; i < num_gpus; ++i) {
            setDevice(i);
            for (int j = 0; j < num_gpus; ++j) {
                if (i == j) continue;
                int can_access = 0;
                BRKGA_CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, i, j));
                if (can_access) {
                    cudaError_t err = cudaDeviceEnablePeerAccess(j, 0);
                    if (err == cudaErrorPeerAccessAlreadyEnabled) {
                        cudaGetLastError();  // clear the error
                    } else {
                        BRKGA_CUDA_CHECK(err);
                    }
                    log::debug("GPU %d -> GPU %d: P2P enabled", i, j);
                } else {
                    log::warn("GPU %d -> GPU %d: P2P not available, "
                              "migration will use staged host transfer", i, j);
                }
            }
        }
    }

    // Create populations and decoders
    populations_.reserve(num_gpus);
    decoders_.reserve(num_gpus);

    for (int i = 0; i < num_gpus; ++i) {
        populations_.push_back(Population::create(i, cfg_));
        decoders_.push_back(factory(i));
    }

    // Initialize populations and decoders
    for (int i = 0; i < num_gpus; ++i) {
        setDevice(i);

        // Initialize population (random chromosomes, iota arrays, RNG states)
        populations_[i].initialize(cfg_);

        // Initialize decoder (upload problem data)
        decoders_[i]->initialize(i, cfg_.chromosome_length, cfg_.population_size);
    }

    // Run initial decode + sort on all GPUs
    for (int i = 0; i < num_gpus; ++i) {
        prepareDecodeOnGpu(i);
        decodeOnGpu(i);
        sortFitnessOnGpu(i);
    }

    // Sync all GPUs to ensure initialization is complete
    syncAllGpus();

    log::info("All %d GPU islands initialized", num_gpus);
}

IslandManager::~IslandManager() {
    for (int i = 0; i < static_cast<int>(cfg_.num_gpus); ++i) {
        setDevice(i);
        if (decoders_[i]) {
            decoders_[i]->finalize();
        }
        Population::destroy(populations_[i]);
    }
}

// ============================================================================
// Per-generation pipeline
// ============================================================================

void IslandManager::launchGeneration() {
    const int num_gpus = static_cast<int>(cfg_.num_gpus);

    // Launch the full pipeline on each GPU (non-blocking to host)
    for (int i = 0; i < num_gpus; ++i) {
        evolveOnGpu(i);
        prepareDecodeOnGpu(i);
        decodeOnGpu(i);
        sortFitnessOnGpu(i);

        // Record that this generation is complete on this GPU
        setDevice(i);
        BRKGA_CUDA_CHECK(cudaEventRecord(populations_[i].generation_done,
                                          populations_[i].compute_stream));
    }
}

void IslandManager::syncAllGpus() {
    for (int i = 0; i < static_cast<int>(cfg_.num_gpus); ++i) {
        setDevice(i);
        BRKGA_CUDA_CHECK(cudaStreamSynchronize(populations_[i].compute_stream));
    }
}

void IslandManager::redecodeAllGpus() {
    const int num_gpus = static_cast<int>(cfg_.num_gpus);
    for (int i = 0; i < num_gpus; ++i) {
        prepareDecodeOnGpu(i);
        decodeOnGpu(i);
        sortFitnessOnGpu(i);
    }
}

// ============================================================================
// Evolution step (per GPU)
// ============================================================================

void IslandManager::evolveOnGpu(int gpu_id) {
    setDevice(gpu_id);
    Population& pop = populations_[gpu_id];
    cudaStream_t stream = pop.compute_stream;

    // Step 1: Fill d_chromosomes_tmp with random floats.
    // These serve as random toss values for crossover and random genes for mutants.
    BRKGA_CURAND_CHECK(curandGenerateUniform(
        pop.rng_generator, pop.d_chromosomes_tmp, cfg_.totalGenes()));

    // Step 2: Select parents for crossover chromosomes
    selectParents(
        stream,
        pop.d_parents,
        pop.d_rng_states,
        cfg_.num_crossover,
        cfg_.num_parents,
        cfg_.num_elite_parents,
        cfg_.num_elites,
        cfg_.population_size,
        cfg_.threads_per_block);

    // Step 3: Copy elite chromosomes from old generation to new
    evolveCopyElite(
        stream,
        pop.d_chromosomes_tmp,   // destination
        pop.d_chromosomes,       // source (current gen)
        pop.d_fitness_idx,       // rank -> chromosome index
        cfg_.num_elites,
        cfg_.chromosome_length,
        cfg_.threads_per_block);

    // Step 4: Crossover to generate offspring
    evolveMate(
        stream,
        pop.d_chromosomes_tmp,   // in/out: random toss -> offspring
        pop.d_chromosomes,       // source (current gen)
        pop.d_fitness_idx,
        pop.d_parents,
        pop.d_bias_cdf,
        cfg_.num_elites,
        cfg_.num_mutants,
        cfg_.num_parents,
        cfg_.population_size,
        cfg_.chromosome_length,
        cfg_.threads_per_block);

    // Step 5: Swap generations (d_chromosomes_tmp is now the current generation)
    std::swap(pop.d_chromosomes, pop.d_chromosomes_tmp);
}

// ============================================================================
// Prepare decode (transpose or segmented sort)
// ============================================================================

void IslandManager::prepareDecodeOnGpu(int gpu_id) {
    setDevice(gpu_id);
    Population& pop = populations_[gpu_id];
    cudaStream_t stream = pop.compute_stream;

    if (cfg_.decode_mode == DecodeMode::CHROMOSOME) {
        // Transpose AoS -> SoA for coalesced decoder reads
        transposeAoStoSoA(
            stream,
            pop.d_chromosomes_soa,
            pop.d_chromosomes,
            cfg_.population_size,
            cfg_.chromosome_length);
    } else {
        // Sort genes within each chromosome to produce permutation indices.
        // We need to copy genes to sort_keys_tmp because CUB sort is not in-place.
        BRKGA_CUDA_CHECK(cudaMemcpyAsync(
            pop.d_sort_keys_tmp, pop.d_chromosomes,
            cfg_.totalGenes() * sizeof(Gene),
            cudaMemcpyDeviceToDevice, stream));

        // Reset iota_genes for each sort (CUB overwrites the values)
        fillIotaMod(stream, pop.d_iota_genes,
                    cfg_.totalGenes(), cfg_.chromosome_length);

        sortGenesSegmented(
            stream,
            pop.d_sort_keys_tmp,     // keys out (sorted genes, not needed after)
            pop.d_permutations,      // values out (permutation indices)
            pop.d_sort_keys_tmp,     // keys in (copy of genes)
            pop.d_iota_genes,        // values in (iota mod chrom_len)
            pop.d_cub_seg_sort_tmp,
            pop.cub_seg_sort_tmp_bytes,
            cfg_.population_size,
            cfg_.chromosome_length);
    }
}

// ============================================================================
// Decode (call user's decoder)
// ============================================================================

void IslandManager::decodeOnGpu(int gpu_id) {
    setDevice(gpu_id);
    Population& pop = populations_[gpu_id];

    decoders_[gpu_id]->decode(
        pop.compute_stream,
        cfg_.population_size,
        cfg_.chromosome_length,
        cfg_.decode_mode == DecodeMode::CHROMOSOME ? pop.d_chromosomes_soa : nullptr,
        cfg_.decode_mode == DecodeMode::PERMUTATION ? pop.d_permutations : nullptr,
        pop.d_fitness);
}

// ============================================================================
// Sort fitness to produce ranking
// ============================================================================

void IslandManager::sortFitnessOnGpu(int gpu_id) {
    setDevice(gpu_id);
    Population& pop = populations_[gpu_id];
    cudaStream_t stream = pop.compute_stream;

    // Reset iota for fitness sort input values
    fillIota(stream, pop.d_iota_pop, cfg_.population_size);

    sortFitness(
        stream,
        pop.d_fitness_sorted,
        pop.d_fitness_idx,
        pop.d_fitness,
        pop.d_iota_pop,
        pop.d_cub_sort_fitness_tmp,
        pop.cub_sort_fitness_tmp_bytes,
        cfg_.population_size);
}

// ============================================================================
// Migration: all-pairs exchange with delayed application
// ============================================================================

void IslandManager::migrateSend() {
    const int N = static_cast<int>(cfg_.num_gpus);
    if (N <= 1) return;

    const std::size_t elites_bytes = cfg_.num_elites_to_migrate
                                     * cfg_.chromosome_length * sizeof(Gene);

    for (int i = 0; i < N; ++i) {
        setDevice(i);
        Population& src = populations_[i];

        // Pack elites into send buffer (on compute_stream, after sort)
        packElites(
            src.compute_stream,
            src.d_migration_send_buf,
            src.d_chromosomes,
            src.d_fitness_idx,
            cfg_.num_elites_to_migrate,
            cfg_.chromosome_length,
            cfg_.threads_per_block);

        // Wait for pack to complete before comm_stream reads the buffer
        BRKGA_CUDA_CHECK(cudaEventRecord(src.generation_done,
                                          src.compute_stream));
        BRKGA_CUDA_CHECK(cudaStreamWaitEvent(src.comm_stream,
                                              src.generation_done, 0));

        // Send elites to ALL other GPUs
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            Population& dst = populations_[j];

            // Unique slot for sender i in destination j's recv_buf:
            // senders 0..N-1 (excluding j) map to slots 0..N-2
            int slot = (i < j) ? i : i - 1;

            Gene* dst_offset = dst.d_migration_recv_buf
                               + slot * cfg_.num_elites_to_migrate
                                      * cfg_.chromosome_length;

            BRKGA_CUDA_CHECK(cudaMemcpyPeerAsync(
                dst_offset, j,
                src.d_migration_send_buf, i,
                elites_bytes, src.comm_stream));
        }

        // Record that all sends from this GPU are complete
        BRKGA_CUDA_CHECK(cudaEventRecord(src.migration_sent,
                                          src.comm_stream));
    }

    log::debug("Migration sent (all-pairs, %u GPUs)", cfg_.num_gpus);
}

void IslandManager::migrateApply() {
    const int N = static_cast<int>(cfg_.num_gpus);
    if (N <= 1) return;

    const std::uint32_t total_immigrants =
        (N - 1) * cfg_.num_elites_to_migrate;

    for (int i = 0; i < N; ++i) {
        setDevice(i);
        Population& pop = populations_[i];

        // Wait for ALL source GPUs to finish sending
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            BRKGA_CUDA_CHECK(cudaStreamWaitEvent(pop.compute_stream,
                                                  populations_[j].migration_sent, 0));
        }

        // Unpack all immigrants into worst chromosome slots
        unpackImmigrants(
            pop.compute_stream,
            pop.d_chromosomes,
            pop.d_migration_recv_buf,
            pop.d_fitness_idx,
            total_immigrants,
            cfg_.population_size,
            cfg_.chromosome_length,
            cfg_.threads_per_block);
    }

    log::debug("Migration applied (%u immigrants per GPU from %d senders)",
               total_immigrants, N - 1);
}

// ============================================================================
// Queries
// ============================================================================

int IslandManager::findBestGpu() {
    syncAllGpus();

    int best_gpu = 0;
    Fitness best_fitness = std::numeric_limits<Fitness>::max();

    for (int i = 0; i < static_cast<int>(cfg_.num_gpus); ++i) {
        setDevice(i);
        Fitness f;
        // Copy just the single best fitness value (rank 0)
        BRKGA_CUDA_CHECK(cudaMemcpy(
            &f, populations_[i].d_fitness_sorted,
            sizeof(Fitness), cudaMemcpyDeviceToHost));

        if (cfg_.sense == OptimizationSense::MINIMIZE) {
            if (f < best_fitness) { best_fitness = f; best_gpu = i; }
        } else {
            if (f > best_fitness) { best_fitness = f; best_gpu = i; }
        }
    }

    return best_gpu;
}

Fitness IslandManager::getBestFitness() {
    int best_gpu = findBestGpu();
    setDevice(best_gpu);

    Fitness f;
    BRKGA_CUDA_CHECK(cudaMemcpy(
        &f, populations_[best_gpu].d_fitness_sorted,
        sizeof(Fitness), cudaMemcpyDeviceToHost));
    return f;
}

std::vector<Gene> IslandManager::getBestChromosome() {
    int best_gpu = findBestGpu();
    setDevice(best_gpu);
    Population& pop = populations_[best_gpu];

    // Get the chromosome index of the best (rank 0)
    GeneIndex best_idx;
    BRKGA_CUDA_CHECK(cudaMemcpy(
        &best_idx, pop.d_fitness_idx,
        sizeof(GeneIndex), cudaMemcpyDeviceToHost));

    // Copy the chromosome
    std::vector<Gene> chromosome(cfg_.chromosome_length);
    BRKGA_CUDA_CHECK(cudaMemcpy(
        chromosome.data(),
        pop.d_chromosomes + best_idx * cfg_.chromosome_length,
        cfg_.chromosome_length * sizeof(Gene),
        cudaMemcpyDeviceToHost));

    return chromosome;
}

std::vector<GeneIndex> IslandManager::getBestPermutation() {
    int best_gpu = findBestGpu();
    setDevice(best_gpu);
    Population& pop = populations_[best_gpu];

    // Get the chromosome index of the best (rank 0)
    GeneIndex best_idx;
    BRKGA_CUDA_CHECK(cudaMemcpy(
        &best_idx, pop.d_fitness_idx,
        sizeof(GeneIndex), cudaMemcpyDeviceToHost));

    // Copy the permutation
    std::vector<GeneIndex> perm(cfg_.chromosome_length);
    BRKGA_CUDA_CHECK(cudaMemcpy(
        perm.data(),
        pop.d_permutations + best_idx * cfg_.chromosome_length,
        cfg_.chromosome_length * sizeof(GeneIndex),
        cudaMemcpyDeviceToHost));

    return perm;
}

} // namespace brkga3
