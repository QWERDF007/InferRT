#include "PatchBank.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/core/Tensor.hpp>

#include <algorithm>
#include <climits>

namespace irt::features::patch {

namespace {

int pad16(int n) noexcept
{
    return (n + 15) / 16 * 16;
}

constexpr size_t kBlasWorkspaceBytes = 16ull << 20;

} // namespace

struct PatchBank::GemmPlan
{
    cublasLtMatmulDesc_t           desc{nullptr};
    cublasLtMatrixLayout_t         a{nullptr};
    cublasLtMatrixLayout_t         b{nullptr};
    cublasLtMatrixLayout_t         c{nullptr};
    cublasLtMatmulPreference_t     pref{nullptr};
    cublasLtMatmulHeuristicResult_t algo{};

    ~GemmPlan()
    {
        if (pref)
            cublasLtMatmulPreferenceDestroy(pref);
        if (c)
            cublasLtMatrixLayoutDestroy(c);
        if (b)
            cublasLtMatrixLayoutDestroy(b);
        if (a)
            cublasLtMatrixLayoutDestroy(a);
        if (desc)
            cublasLtMatmulDescDestroy(desc);
    }

    void setup(cublasLtHandle_t handle, int d, int rows, int n, bool fp8)
    {
        checkBlas(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "cublasLtMatmulDescCreate");
        auto tr = CUBLAS_OP_T;
        checkBlas(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &tr, sizeof(tr)),
                  "cublasLtMatmulDescSetAttribute");
        const cudaDataType_t dtype = fp8 ? CUDA_R_8F_E4M3 : CUDA_R_16F;
        checkBlas(cublasLtMatrixLayoutCreate(&a, dtype, d, rows, d), "cublasLtMatrixLayoutCreate A");
        checkBlas(cublasLtMatrixLayoutCreate(&b, dtype, d, n, d), "cublasLtMatrixLayoutCreate B");
        checkBlas(cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, rows, n, rows), "cublasLtMatrixLayoutCreate C");
        checkBlas(cublasLtMatmulPreferenceCreate(&pref), "cublasLtMatmulPreferenceCreate");
        const uint64_t ws_bytes = kBlasWorkspaceBytes;
        checkBlas(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                                       sizeof(ws_bytes)),
                  "cublasLtMatmulPreferenceSetAttribute");
        int found = 0;
        checkBlas(cublasLtMatmulAlgoGetHeuristic(handle, desc, a, b, c, c, pref, 1, &algo, &found),
                  "cublasLtMatmulAlgoGetHeuristic");
        if (found <= 0 || algo.state != CUBLAS_STATUS_SUCCESS)
            throw Exception(Status::ERROR_DEVICE, fp8 ? "GPU lacks cuBLASLt FP8 support"
                                                      : "GPU lacks cuBLASLt FP16 support");
    }
};

void PatchBank::GemmPlanDeleter::operator()(GemmPlan *plan) noexcept
{
    delete plan;
}

PatchBank::~PatchBank()
{
    cudaSetDevice(device_);
    plans_.clear();
    if (blas_)
    {
        cublasLtDestroy(blas_);
        blas_ = nullptr;
    }
}

void PatchBank::configure(int device, int dim, bool fp8, bool has_area)
{
    device_   = device;
    dim_      = dim;
    stride_   = pad16(dim);
    fp8_      = fp8;
    has_area_ = has_area;
    capacity_ = 0;
    ids_.clear();
    known_.clear();
    cls_.reset();
    patch_.reset();
    valid_.reset();
    area_.reset();
    norm_.reset();
    plans_.clear();

    checkGpu(cudaSetDevice(device_));
    if (fp8_)
    {
        cudaDeviceProp prop{};
        checkGpu(cudaGetDeviceProperties(&prop, device_));
        if (prop.major * 10 + prop.minor < 89)
            throw Exception(Status::ERROR_NOT_IMPLEMENTED, "FP8 gallery bank requires SM89+ GPU (got SM %d.%d)",
                            prop.major, prop.minor);
    }
}

Vectors PatchBank::view() const noexcept
{
    return {
        cls_.data(),
        patch_.data(),
        static_cast<uint8_t *>(valid_.data()),
        stride_,
        16,
        fp8_,
        has_area_ ? static_cast<uint8_t *>(area_.data()) : nullptr,
    };
}

void PatchBank::ensureBlas()
{
    if (!blas_)
        checkBlas(cublasLtCreate(&blas_), "cublasLtCreate");
}

void PatchBank::reserveCapacity(size_t cap, cudaStream_t stream)
{
    if (cap <= capacity_)
        return;
    const size_t elem      = fp8_ ? 1u : 2u;
    const size_t cls_bytes = cap * size_t(stride_) * elem;
    // Allow 15 padded rows beyond capacity so cuBLASLt tiles starting near tail never overread.
    cls_.need(cls_bytes + 15u * size_t(stride_) * elem, true, stream);
    patch_.need(cls_bytes * 16u, true, stream);
    valid_.need(cap * 16u, true, stream);
    if (has_area_)
        area_.need(cap * 16u, true, stream);
    if (fp8_)
        norm_.need(cap * sizeof(float), true, stream);
    capacity_ = cap;
}

void PatchBank::validateAppendIds(const std::vector<RoiFeatureItem> &items, std::set<int64_t> &incoming) const
{
    if (items.size() > static_cast<size_t>(INT_MAX - 15) - ids_.size())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Too many ROI rows");
    incoming.clear();
    for (const auto &item : items)
    {
        if (known_.contains(item.roi_id) || !incoming.insert(item.roi_id).second)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Duplicate ROI identity: %lld",
                            static_cast<long long>(item.roi_id));
    }
}

void PatchBank::reserveForAppend(size_t extra_rows, cudaStream_t stream)
{
    const size_t needed = ids_.size() + extra_rows;
    if (needed > capacity_)
    {
        const size_t grown = std::max(needed, std::min<size_t>(INT_MAX - 15, std::max<size_t>(64, capacity_ * 2)));
        reserveCapacity(size_t(pad16(int(grown))), stream);
    }
}

void copyRows(Vectors dst, Vectors src, int count, cudaStream_t stream)
{
    const size_t bytes = size_t(count) * src.stride * (src.fp8 ? 1u : 2u);
    checkGpu(cudaMemcpyAsync(dst.cls, src.cls, bytes, cudaMemcpyDeviceToDevice, stream));
    checkGpu(cudaMemcpyAsync(dst.patch, src.patch, bytes * size_t(src.cells), cudaMemcpyDeviceToDevice, stream));
    checkGpu(
        cudaMemcpyAsync(dst.valid, src.valid, size_t(count) * size_t(src.cells), cudaMemcpyDeviceToDevice, stream));
    if (dst.area && src.area)
        checkGpu(
            cudaMemcpyAsync(dst.area, src.area, size_t(count) * size_t(src.cells), cudaMemcpyDeviceToDevice, stream));
}

void PatchBank::appendSlice(Vectors src, size_t offset_from_base, int count, cudaStream_t stream)
{
    if (count <= 0)
        return;
    auto dst = view().at(int(ids_.size() + offset_from_base));
    copyRows(dst, src, count, stream);
    if (fp8_)
        fp8InverseNorm(dst, count, norm_.as<float>(capacity_) + ids_.size() + offset_from_base, stream);
}

void PatchBank::commitAppendIds(const std::vector<RoiFeatureItem> &items, std::set<int64_t> &incoming, cudaStream_t)
{
    ids_.reserve(ids_.size() + items.size());
    for (const auto &item : items) ids_.push_back(item.roi_id);
    known_.merge(incoming);
}

void PatchBank::append(Vectors src, const std::vector<int64_t> &new_ids, cudaStream_t stream)
{
    std::set<int64_t> incoming;
    for (int64_t id : new_ids)
    {
        if (known_.contains(id) || !incoming.insert(id).second)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Duplicate ROI identity: %lld", static_cast<long long>(id));
    }
    reserveForAppend(new_ids.size(), stream);
    appendSlice(src, 0, int(new_ids.size()), stream);
    ids_.insert(ids_.end(), new_ids.begin(), new_ids.end());
    known_.merge(incoming);
}

void PatchBank::searchBatch(Vectors query, int n, int top_k, float shape_weight, Hit *host_out, cudaStream_t stream)
{
    if (n <= 0)
        return;
    const int rows = int(ids_.size());
    if (rows <= 0 || top_k <= 0 || top_k > 50)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Empty gallery or invalid top_k");

    const int k    = std::min(rows, std::max(5, top_k));
    const int take = std::min(k, top_k);
    const auto lib = view();

    int   *ids_dev = rows > k ? indices_.as<int>(size_t(n) * k) : nullptr;
    float *best    = nullptr;

    if (ids_dev && rows <= 32)
    {
        smallCandidates(query, lib, n, dim_, 0, rows, k, ids_dev,
                        fp8_ ? static_cast<const float *>(norm_.data()) : nullptr, stream);
    }
    else if (ids_dev)
    {
        ensureBlas();
        const float *q_inv = nullptr;
        if (fp8_)
        {
            float *qn = q_norm_.as<float>(size_t(n));
            fp8InverseNorm(query, n, qn, stream);
            q_inv = qn;
        }
        best             = best_.as<float>(size_t(n) * k);
        const int    ld  = pad16(std::min(rows, 4096));
        const int    b   = pad16(n);
        const size_t elem = fp8_ ? 1u : 2u;

        const void *q_ptr = query.cls;
        if (n != b)
        {
            auto *qp = q_pad_.need(size_t(b) * stride_ * elem);
            checkGpu(cudaMemcpyAsync(qp, query.cls, size_t(n) * stride_ * elem, cudaMemcpyDeviceToDevice, stream));
            checkGpu(cudaMemsetAsync(static_cast<char *>(qp) + size_t(n) * stride_ * elem, 0,
                                     size_t(b - n) * stride_ * elem, stream));
            q_ptr = qp;
        }

        auto &pl = plans_[{ld, b}];
        if (!pl)
        {
            pl = std::unique_ptr<GemmPlan, GemmPlanDeleter>(new GemmPlan());
            pl->setup(blas_, stride_, ld, b, fp8_);
        }

        float *dist_dev = scores_.as<float>(size_t(ld) * b);
        void  *ws       = blas_ws_.need(kBlasWorkspaceBytes);

        for (int off = 0; off < rows; off += std::min(4096, rows - off))
        {
            const int   m    = std::min(4096, rows - off);
            auto        tile = lib.at(off);
            const void *a_ptr = tile.cls;
            if (m < ld)
            {
                const size_t row_bytes = size_t(stride_) * elem;
                auto        *padded    = tile_rows_.as<uint8_t>(size_t(ld) * row_bytes);
                checkGpu(cudaMemcpyAsync(padded, tile.cls, size_t(m) * row_bytes, cudaMemcpyDeviceToDevice, stream));
                checkGpu(cudaMemsetAsync(padded + size_t(m) * row_bytes, 0, size_t(ld - m) * row_bytes, stream));
                a_ptr = padded;
            }
            const float alpha = fp8_ ? (1.0f / 65536.0f) : 1.0f;
            const float beta  = 0.0f;
            checkBlas(cublasLtMatmul(blas_, pl->desc, &alpha, a_ptr, pl->a, q_ptr, pl->b, &beta, dist_dev, pl->c,
                                     dist_dev, pl->c, &pl->algo.algo, ws, kBlasWorkspaceBytes, stream),
                      "cublasLtMatmul search");
            mergeCandidates(dist_dev, ld, fp8_ ? static_cast<const float *>(norm_.data()) + off : nullptr, q_inv, n,
                            m, off, k, best, ids_dev, off == 0, stream);
        }
    }

    auto *pairs_dev = pairs_.as<Hit>(size_t(n) * k);
    rankPatches(query, lib, n, dim_, 4, k, ids_dev, best, 0, 0.4f, shape_weight, pairs_dev, stream);
    auto *out_dev = final_hits_.as<Hit>(size_t(n) * take);
    selectRanked(pairs_dev, n, k, take, out_dev, stream);
    checkGpu(cudaPeekAtLastError());
    checkGpu(cudaMemcpyAsync(host_out, out_dev, size_t(n) * take * sizeof(Hit), cudaMemcpyDeviceToHost, stream));
}

ops::HDBSCANResult PatchBank::cluster(const ops::HDBSCANConfig &config, float shape_weight, cudaStream_t stream)
{
    checkGpu(cudaSetDevice(device_));
    const size_t n = ids_.size();
    if (n < 2)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Clustering needs at least two ROIs");

    const size_t       pairs = checkedSizeMul(n, n - 1, "ROI pairs") / 2;
    std::vector<float> distances(pairs, 0.0f);
    const size_t       block  = std::min<size_t>(32, n);
    auto              *device = pairs_.as<Hit>(block * n);
    std::vector<Hit>   host(block * n);
    const auto         lib = view();

    for (size_t start = 0; start < n; start += block)
    {
        const int rows = int(std::min(block, n - start));
        rankPatches(lib.at(int(start)), lib, rows, dim_, 4, int(n), nullptr, nullptr, 0, 0.4f, shape_weight, device,
                    stream);
        checkGpu(cudaMemcpyAsync(host.data(), device, size_t(rows) * n * sizeof(Hit), cudaMemcpyDeviceToHost, stream));
        checkGpu(cudaStreamSynchronize(stream));
        for (int b = 0; b < rows; ++b)
            for (size_t j = 0; j < n; ++j)
            {
                const size_t i = start + size_t(b);
                if (i == j)
                    continue;
                const size_t lo = std::min(i, j);
                const size_t hi = std::max(i, j);
                const size_t at = pairs - (n - lo) * (n - lo - 1) / 2 + hi - lo - 1;
                const Hit hit = host[size_t(b) * n + j];
                if (hit.id < 0)
                    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Non-finite ROI pair score");
                distances[at] += 0.5f * (1.0f - std::clamp(hit.score, -1.0f, 1.0f));
            }
    }
    return ops::hdbscanPrecomputed(distances, int64_t(n), config);
}

void PatchBank::exportIndex(PatchIndex &out, uint64_t engine_fp, uint32_t method, float shape_weight,
                            const std::vector<float> &cal_peaks, cudaStream_t stream) const
{
    if (ids_.empty())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Empty ROI gallery");
    checkGpu(cudaSetDevice(device_));
    checkGpu(cudaStreamSynchronize(stream));
    out.engine       = engine_fp;
    out.stride       = uint64_t(stride_);
    out.method       = method;
    out.shape_weight = shape_weight;
    out.resize(ids_.size(), fp8_, has_area_, cal_peaks.size());
    out.ids               = ids_;
    out.calibration_peaks = cal_peaks;
    checkGpu(cudaMemcpy(out.cls.data(), cls_.data(), out.cls.size(), cudaMemcpyDeviceToHost));
    checkGpu(cudaMemcpy(out.patch.data(), patch_.data(), out.patch.size(), cudaMemcpyDeviceToHost));
    checkGpu(cudaMemcpy(out.valid.data(), valid_.data(), out.valid.size(), cudaMemcpyDeviceToHost));
    if (has_area_)
        checkGpu(cudaMemcpy(out.area.data(), area_.data(), out.area.size(), cudaMemcpyDeviceToHost));
}

void PatchBank::importIndex(const PatchIndex &in, cudaStream_t stream)
{
    checkGpu(cudaSetDevice(device_));
    std::set<int64_t> incoming(in.ids.begin(), in.ids.end());
    if (incoming.size() != in.ids.size())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Duplicate index IDs");

    const size_t n = in.ids.size();
    if (capacity_ != 0 || !ids_.empty())
        throw Exception(Status::INVALID_OPERATION, "Import requires an unused patch bank");

    if (n > 0)
    {
        reserveCapacity(size_t(pad16(int(n))), stream);
        checkGpu(cudaMemcpyAsync(cls_.data(), in.cls.data(), in.cls.size(), cudaMemcpyHostToDevice, stream));
        checkGpu(cudaMemcpyAsync(patch_.data(), in.patch.data(), in.patch.size(), cudaMemcpyHostToDevice, stream));
        checkGpu(cudaMemcpyAsync(valid_.data(), in.valid.data(), in.valid.size(), cudaMemcpyHostToDevice, stream));
        if (has_area_)
            checkGpu(cudaMemcpyAsync(area_.data(), in.area.data(), in.area.size(), cudaMemcpyHostToDevice, stream));
        if (fp8_)
            fp8InverseNorm(view(), int(n), norm_.as<float>(capacity_), stream);
        checkGpu(cudaStreamSynchronize(stream));
    }

    ids_   = in.ids;
    known_ = std::move(incoming);
}

} // namespace irt::features::patch
