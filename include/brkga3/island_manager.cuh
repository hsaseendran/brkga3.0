#pragma once

#include "config.hpp"
#include "population.cuh"
#include "decoder.cuh"
#include <vector>
#include <memory>
#include <functional>

namespace brkga3 {

// ============================================================================
// IslandManager — orchestrates multi-GPU evolution pipeline
//
// Each GPU owns one Population (island). The manager:
//   1. Launches the per-generation pipeline on all GPUs concurrently
//   2. Handles inter-GPU elite migration (ring topology, delayed application)
//   3. Queries results (best fitness/chromosome across all GPUs)
//
// All synchronization uses cudaEvent + cudaStreamWaitEvent.
// No cudaDeviceSynchronize is ever called.
// ============================================================================

class IslandManager {
public:
    // Factory function: called once per GPU to create a decoder instance.
    // Each GPU gets its own decoder with its own copy of problem data.
    using DecoderFactory = std::function<std::unique_ptr<GpuDecoder>(int gpu_id)>;

    IslandManager(const BrkgaConfig& cfg, DecoderFactory factory);
    ~IslandManager();

    // Non-copyable, non-movable
    IslandManager(const IslandManager&) = delete;
    IslandManager& operator=(const IslandManager&) = delete;

    // ---- Per-generation pipeline ----

    // Launch the full pipeline for one generation on all GPUs.
    // Steps per GPU (all on compute_stream, non-blocking to host):
    //   1. curandGenerateUniform (random toss + mutant genes)
    //   2. selectParents
    //   3. evolveCopyElite
    //   4. evolveMate
    //   5. swap(d_chromosomes, d_chromosomes_tmp)
    //   6. transpose (CHROMOSOME mode) or segmented sort (PERMUTATION mode)
    //   7. decode
    //   8. sortFitness
    //   9. cudaEventRecord(generation_done)
    void launchGeneration();

    // Block host until all GPUs finish the current generation.
    void syncAllGpus();

    // ---- Migration ----

    // Send top elites from each GPU to its neighbor (ring topology).
    // Uses comm_stream, does not block compute_stream.
    void migrateSend();

    // Apply previously received immigrants (overwrites worst chromosomes).
    // Waits on migration_ready event before proceeding.
    void migrateApply();

    // Re-decode and re-sort all GPUs (e.g., after migration apply).
    // This ensures immigrants get proper fitness rankings.
    void redecodeAllGpus();

    // ---- Queries (involves D→H transfer) ----

    // Get the best fitness across all GPUs. Syncs all GPUs first.
    Fitness getBestFitness();

    // Get the best chromosome (raw genes). Syncs all GPUs first.
    std::vector<Gene> getBestChromosome();

    // Get the best permutation. Syncs all GPUs first.
    // Only valid for PERMUTATION decode mode.
    std::vector<GeneIndex> getBestPermutation();

    // ---- Access ----
    const Population& population(int gpu_id) const { return populations_[gpu_id]; }
    Population& population(int gpu_id) { return populations_[gpu_id]; }

private:
    BrkgaConfig cfg_;
    std::vector<Population> populations_;
    std::vector<std::unique_ptr<GpuDecoder>> decoders_;

    // Internal pipeline steps (operate on a single GPU)
    void evolveOnGpu(int gpu_id);
    void prepareDecodeOnGpu(int gpu_id);
    void decodeOnGpu(int gpu_id);
    void sortFitnessOnGpu(int gpu_id);

    // Find which GPU has the best fitness (syncs first)
    int findBestGpu();
};

} // namespace brkga3
