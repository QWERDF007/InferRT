#pragma once

#include "PatchBuffers.hpp"
#include "PatchIndex.hpp"
#include "Vectors.cuh"

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <inferrt/features/RoiPatchLibrary.hpp>
#include <inferrt/ops/HDBSCAN.hpp>

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <utility>
#include <vector>

namespace irt::features::patch {

void copyRows(Vectors dst, Vectors src, int count, cudaStream_t stream);

class PatchBank
{
public:
    PatchBank() = default;
    PatchBank(const PatchBank &) = delete;
    PatchBank &operator=(const PatchBank &) = delete;
    ~PatchBank();

    void configure(int device, int dim, bool fp8, bool has_area);

    int dim() const noexcept
    {
        return dim_;
    }

    int stride() const noexcept
    {
        return stride_;
    }

    bool fp8() const noexcept
    {
        return fp8_;
    }

    bool hasArea() const noexcept
    {
        return has_area_;
    }

    size_t size() const noexcept
    {
        return ids_.size();
    }

    const std::vector<int64_t> &ids() const noexcept
    {
        return ids_;
    }

    Vectors view() const noexcept;

    void append(Vectors src, const std::vector<int64_t> &new_ids, cudaStream_t stream);

    void validateAppendIds(const std::vector<RoiFeatureItem> &items, std::set<int64_t> &incoming) const;
    void reserveForAppend(size_t extra_rows, cudaStream_t stream);
    void appendSlice(Vectors src, size_t offset_from_base, int count, cudaStream_t stream);
    void commitAppendIds(const std::vector<RoiFeatureItem> &items, std::set<int64_t> &incoming, cudaStream_t stream);

    void searchBatch(Vectors query, int n, int top_k, float shape_weight, Hit *host_out, cudaStream_t stream);

    ops::HDBSCANResult cluster(const ops::HDBSCANConfig &config, float shape_weight, cudaStream_t stream);

    void exportIndex(PatchIndex &out, uint64_t engine_fp, uint32_t method, float shape_weight,
                     const std::vector<float> &cal_peaks, cudaStream_t stream) const;

    void importIndex(const PatchIndex &in, cudaStream_t stream);

private:
    struct GemmPlan;
    struct GemmPlanDeleter
    {
        void operator()(GemmPlan *plan) noexcept;
    };

    void reserveCapacity(size_t cap, cudaStream_t stream);
    void ensureBlas();

    int                    device_{0};
    int                    dim_{0};
    int                    stride_{0};
    bool                   fp8_{false};
    bool                   has_area_{false};
    size_t                 capacity_{0};
    std::vector<int64_t>   ids_;
    std::set<int64_t>      known_;

    PatchDeviceBuffer      cls_;
    PatchDeviceBuffer      patch_;
    PatchDeviceBuffer      valid_;
    PatchDeviceBuffer      area_;
    PatchDeviceBuffer      norm_;
    PatchDeviceBuffer      q_norm_;
    PatchDeviceBuffer      q_pad_;
    PatchDeviceBuffer      tile_rows_;
    PatchDeviceBuffer      scores_;
    PatchDeviceBuffer      best_;
    PatchDeviceBuffer      indices_;
    PatchDeviceBuffer      pairs_;
    PatchDeviceBuffer      final_hits_;
    PatchDeviceBuffer      blas_ws_;

    cublasLtHandle_t                                                        blas_{nullptr};
    std::map<std::pair<int, int>, std::unique_ptr<GemmPlan, GemmPlanDeleter>> plans_;
};

} // namespace irt::features::patch
