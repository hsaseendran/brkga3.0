#pragma once

#include <brkga3/decoder.cuh>
#include <brkga3/utils/cuda_check.cuh>

#include <vector>
#include <cstdint>

namespace scp {

// ============================================================================
// SCP GPU Decoder — thread-per-chromosome, CHROMOSOME mode
//
// Uses SoA layout: d_genes_soa[set_j * pop_size + chrom_i]
// Adjacent threads (adjacent chrom_i) access adjacent memory — coalesced!
//
// Decoding:
//   Gene < 0.5 => set is selected; add its cost
//   If any element is uncovered, add large penalty
//
// Set membership stored in CSR (Compressed Sparse Row) format:
//   d_set_covers[d_set_offsets[s] .. d_set_offsets[s+1]) = elements covered by set s
// ============================================================================

__global__ void scpDecodeKernel(
    const brkga3::Gene* __restrict__ d_genes_soa,     // [n_sets x pop_size] SoA
    const float*        __restrict__ d_costs,          // [n_sets]
    const std::uint32_t* __restrict__ d_set_covers,    // CSR values
    const std::uint32_t* __restrict__ d_set_offsets,   // CSR offsets [n_sets+1]
    std::uint32_t*       __restrict__ d_covered,       // [pop_size * n_elements] scratch
    brkga3::Fitness*     __restrict__ d_fitness,       // [pop_size]
    std::uint32_t pop_size,
    std::uint32_t n_sets,
    std::uint32_t n_elements)
{
    const unsigned chrom_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (chrom_id >= pop_size) return;

    // Clear coverage bitmap
    std::uint32_t* my_covered = d_covered + chrom_id * n_elements;
    for (std::uint32_t e = 0; e < n_elements; ++e) {
        my_covered[e] = 0;
    }

    float cost = 0.0f;

    // Evaluate each set
    for (std::uint32_t s = 0; s < n_sets; ++s) {
        // SoA access: coalesced across threads!
        float gene = d_genes_soa[s * pop_size + chrom_id];

        if (gene < 0.5f) {
            cost += d_costs[s];
            // Mark covered elements
            for (std::uint32_t j = d_set_offsets[s]; j < d_set_offsets[s + 1]; ++j) {
                my_covered[d_set_covers[j]] = 1;
            }
        }
    }

    // Penalty for uncovered elements
    for (std::uint32_t e = 0; e < n_elements; ++e) {
        if (!my_covered[e]) {
            cost += 1e6f;
        }
    }

    d_fitness[chrom_id] = cost;
}

class ScpDecoder : public brkga3::GpuDecoder {
public:
    ScpDecoder(const std::vector<float>& costs,
               const std::vector<std::uint32_t>& set_covers,
               const std::vector<std::uint32_t>& set_offsets,
               std::uint32_t n_elements)
        : host_costs_(costs)
        , host_set_covers_(set_covers)
        , host_set_offsets_(set_offsets)
        , n_elements_(n_elements)
        , n_sets_(static_cast<std::uint32_t>(costs.size()))
    {}

    void initialize(int gpu_id, std::uint32_t chromosome_length,
                    std::uint32_t population_size) override {
        gpu_id_ = gpu_id;
        pop_size_ = population_size;
        brkga3::setDevice(gpu_id);

        // Upload costs
        BRKGA_CUDA_CHECK(cudaMalloc(&d_costs_, n_sets_ * sizeof(float)));
        BRKGA_CUDA_CHECK(cudaMemcpy(d_costs_, host_costs_.data(),
                                     n_sets_ * sizeof(float),
                                     cudaMemcpyHostToDevice));

        // Upload CSR structure
        BRKGA_CUDA_CHECK(cudaMalloc(&d_set_covers_,
                                     host_set_covers_.size() * sizeof(std::uint32_t)));
        BRKGA_CUDA_CHECK(cudaMemcpy(d_set_covers_, host_set_covers_.data(),
                                     host_set_covers_.size() * sizeof(std::uint32_t),
                                     cudaMemcpyHostToDevice));

        BRKGA_CUDA_CHECK(cudaMalloc(&d_set_offsets_,
                                     host_set_offsets_.size() * sizeof(std::uint32_t)));
        BRKGA_CUDA_CHECK(cudaMemcpy(d_set_offsets_, host_set_offsets_.data(),
                                     host_set_offsets_.size() * sizeof(std::uint32_t),
                                     cudaMemcpyHostToDevice));

        // Allocate coverage scratch space
        BRKGA_CUDA_CHECK(cudaMalloc(&d_covered_,
                                     pop_size_ * n_elements_ * sizeof(std::uint32_t)));
    }

    void decode(cudaStream_t stream,
                std::uint32_t population_size,
                std::uint32_t chromosome_length,
                const brkga3::Gene*      d_genes_soa,
                const brkga3::GeneIndex* /*d_permutations*/,
                brkga3::Fitness*         d_fitness) override {
        constexpr unsigned BLOCK = 256;
        unsigned grid = (population_size + BLOCK - 1) / BLOCK;

        scpDecodeKernel<<<grid, BLOCK, 0, stream>>>(
            d_genes_soa, d_costs_, d_set_covers_, d_set_offsets_,
            d_covered_, d_fitness,
            population_size, n_sets_, n_elements_);
        BRKGA_CUDA_CHECK_LAST();
    }

    void finalize() override {
        brkga3::setDevice(gpu_id_);
        if (d_costs_)       { cudaFree(d_costs_);       d_costs_ = nullptr; }
        if (d_set_covers_)  { cudaFree(d_set_covers_);  d_set_covers_ = nullptr; }
        if (d_set_offsets_) { cudaFree(d_set_offsets_); d_set_offsets_ = nullptr; }
        if (d_covered_)     { cudaFree(d_covered_);     d_covered_ = nullptr; }
    }

private:
    const std::vector<float>& host_costs_;
    const std::vector<std::uint32_t>& host_set_covers_;
    const std::vector<std::uint32_t>& host_set_offsets_;
    std::uint32_t n_elements_ = 0;
    std::uint32_t n_sets_ = 0;
    int gpu_id_ = -1;
    std::uint32_t pop_size_ = 0;

    float*         d_costs_       = nullptr;
    std::uint32_t* d_set_covers_  = nullptr;
    std::uint32_t* d_set_offsets_ = nullptr;
    std::uint32_t* d_covered_     = nullptr;
};

} // namespace scp
