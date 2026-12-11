#include "PatchEngineBuilder.hpp"

#include "PatchBuffers.hpp"

#include <NvInfer.h>
#include <NvInferVersion.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/model/IModel.h>
#include <inferrt/model/ModelFactory.h>
#include <inferrt/model/ModelFeatures.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace irt::features::patch {
namespace {

using namespace nvinfer1;

class BuilderLogger final : public ILogger
{
public:
    std::string last_error;

    void log(Severity severity, const char *msg) noexcept override
    {
        if (severity <= Severity::kERROR)
        {
            try
            {
                last_error = msg ? msg : "";
            }
            catch (...)
            {
            }
        }
    }
};

uint16_t floatToHalfBits(float v) noexcept
{
    const __half h = __float2half_rn(v);
    uint16_t     bits{};
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

template<class T>
void appendBytes(std::vector<char> &out, const std::vector<T> &arr)
{
    const auto *raw = reinterpret_cast<const char *>(arr.data());
    out.insert(out.end(), raw, raw + arr.size() * sizeof(T));
}

void appendHalf(std::vector<char> &out, const std::vector<float> &arr)
{
    std::vector<uint16_t> half(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) half[i] = floatToHalfBits(arr[i]);
    appendBytes(out, half);
}

void appendTransposedHalf(std::vector<char> &out, const std::vector<float> &src, int out_rows, int in_cols)
{
    std::vector<uint16_t> half(size_t(in_cols) * out_rows);
    for (int r = 0; r < out_rows; ++r)
        for (int c = 0; c < in_cols; ++c) half[size_t(c) * out_rows + r] = floatToHalfBits(src[size_t(r) * in_cols + c]);
    appendBytes(out, half);
}

float packE4M3(std::vector<uint8_t> &dst, const std::vector<float> &src, float limit)
{
    float peak = 0.0f;
    for (float v : src)
    {
        if (!std::isfinite(v))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Non-finite DINO weight in FP8 packing");
        peak = std::max(peak, std::abs(v));
    }
    const float scale = std::max(peak / limit, 1e-8f);
    dst.reserve(dst.size() + src.size());
    for (float v : src)
    {
        const __nv_fp8_e4m3 q(v / scale);
        dst.push_back(q.__x);
    }
    return scale;
}

struct BuilderArena
{
    std::vector<std::vector<float>>    f32;
    std::vector<std::vector<uint16_t>> f16;
    std::vector<std::vector<uint8_t>>  u8;
    std::vector<std::vector<int64_t>>  i64;

    Weights addF32(std::vector<float> data)
    {
        f32.push_back(std::move(data));
        return Weights{DataType::kFLOAT, f32.back().data(), static_cast<int64_t>(f32.back().size())};
    }

    Weights addF16(const std::vector<float> &data)
    {
        std::vector<uint16_t> half(data.size());
        for (size_t i = 0; i < data.size(); ++i) half[i] = floatToHalfBits(data[i]);
        f16.push_back(std::move(half));
        return Weights{DataType::kHALF, f16.back().data(), static_cast<int64_t>(f16.back().size())};
    }

    Weights addRawF16(std::vector<uint16_t> data)
    {
        f16.push_back(std::move(data));
        return Weights{DataType::kHALF, f16.back().data(), static_cast<int64_t>(f16.back().size())};
    }

    Weights addI32Bytes(std::vector<uint8_t> bytes)
    {
        if (bytes.size() % 4 != 0)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "FP8 packed byte buffer must be 4-byte aligned");
        u8.push_back(std::move(bytes));
        return Weights{DataType::kINT32, u8.back().data(), static_cast<int64_t>(u8.back().size() / 4)};
    }

    Weights addI64(std::vector<int64_t> data)
    {
        i64.push_back(std::move(data));
        return Weights{DataType::kINT64, i64.back().data(), static_cast<int64_t>(i64.back().size())};
    }
};

Dims zerosLike(const Dims &dims) noexcept
{
    Dims out{};
    out.nbDims = dims.nbDims;
    for (int32_t i = 0; i < out.nbDims; ++i) out.d[i] = 0;
    return out;
}

Dims onesLike(const Dims &dims) noexcept
{
    Dims out{};
    out.nbDims = dims.nbDims;
    for (int32_t i = 0; i < out.nbDims; ++i) out.d[i] = 1;
    return out;
}

ITensor *shapeWithFirstDimOf(INetworkDefinition *net, BuilderArena &arena, ITensor &like,
                             std::initializer_list<int64_t> tail)
{
    auto *shape = net->addShape(like)->getOutput(0);
    auto *batch = net->addSlice(*shape, Dims{1, {0}}, Dims{1, {1}}, Dims{1, {1}})->getOutput(0);
    if (tail.size() == 0)
        return batch;
    auto                  *tail_const = net->addConstant(Dims{1, {static_cast<int64_t>(tail.size())}},
                                                         arena.addI64(std::vector<int64_t>(tail)))
                           ->getOutput(0);
    std::array<ITensor *, 2> parts{batch, tail_const};
    auto                  *cat = net->addConcatenation(parts.data(), 2);
    cat->setAxis(0);
    return cat->getOutput(0);
}

ITensor *broadcastFirstDim(INetworkDefinition *net, BuilderArena &arena, ITensor &constant, ITensor &like,
                           DataType dtype)
{
    const Dims dims = constant.getDimensions();
    size_t     vol  = 1;
    std::vector<int64_t> tail;
    for (int32_t i = 1; i < dims.nbDims; ++i)
    {
        vol *= static_cast<size_t>(dims.d[i]);
        tail.push_back(dims.d[i]);
    }
    Dims scalar_dims{};
    scalar_dims.nbDims = dims.nbDims;
    for (int32_t i = 0; i < dims.nbDims; ++i) scalar_dims.d[i] = 1;

    Weights seed_w = (dtype == DataType::kHALF) ? arena.addRawF16(std::vector<uint16_t>(vol, 0))
                                                : arena.addF32(std::vector<float>(vol, 0.0f));
    Weights fill_w = (dtype == DataType::kHALF) ? arena.addRawF16({0}) : arena.addF32({0.0f});

    auto *zero_seed = net->addConstant(dims, seed_w)->getOutput(0);
    auto *zero_view = net->addSlice(*zero_seed, zerosLike(dims), dims, onesLike(dims));
    zero_view->setMode(SampleMode::kFILL);
    auto *shape = net->addShape(like)->getOutput(0);
    auto *batch = net->addSlice(*shape, Dims{1, {0}}, Dims{1, {1}}, Dims{1, {1}})->getOutput(0);
    auto *tail_const
        = net->addConstant(Dims{1, {static_cast<int64_t>(tail.size())}}, arena.addI64(std::move(tail)))->getOutput(0);
    std::array<ITensor *, 2> parts{batch, tail_const};
    auto                    *cat = net->addConcatenation(parts.data(), 2);
    cat->setAxis(0);
    auto *fill_val = net->addConstant(scalar_dims, fill_w)->getOutput(0);
    zero_view->setInput(2, *cat->getOutput(0));
    zero_view->setInput(4, *fill_val);
    return net->addElementWise(*zero_view->getOutput(0), constant, ElementWiseOperation::kSUM)->getOutput(0);
}

ITensor *slicePreserveBatch(INetworkDefinition *net, BuilderArena &arena, ITensor &input, const Dims &start,
                            std::initializer_list<int64_t> tail)
{
    Dims size{};
    size.nbDims = 1 + static_cast<int32_t>(tail.size());
    size.d[0]   = 1;
    int idx     = 1;
    for (int64_t v : tail) size.d[idx++] = v;
    auto *slice = net->addSlice(input, start, size, onesLike(size));
    slice->setInput(2, *shapeWithFirstDimOf(net, arena, input, tail));
    return slice->getOutput(0);
}

ITensor *addLayerNorm3D(INetworkDefinition *net, BuilderArena &arena, ITensor &input, const std::vector<float> &w,
                        const std::vector<float> &b, int dim, float eps)
{
    auto *scale = net->addConstant(Dims3{1, 1, dim}, arena.addF32(w))->getOutput(0);
    auto *bias  = net->addConstant(Dims3{1, 1, dim}, arena.addF32(b))->getOutput(0);
    const uint32_t axes = 1u << 2;
#if NV_TENSORRT_MAJOR >= 11
    auto *norm = net->addNormalizationV2(input, *scale, *bias, axes);
#else
    auto *norm = net->addNormalization(input, *scale, *bias, axes);
#endif
    norm->setEpsilon(eps);
    norm->setPrecision(DataType::kFLOAT);
    norm->setOutputType(0, DataType::kFLOAT);
    return norm->getOutput(0);
}

ITensor *addLinear3D(INetworkDefinition *net, BuilderArena &arena, ITensor &input, const std::vector<float> &w,
                     const std::vector<float> &b, int out_dim, int in_dim)
{
    auto *wc     = net->addConstant(Dims3{1, out_dim, in_dim}, arena.addF32(w))->getOutput(0);
    auto *matmul = net->addMatrixMultiply(input, MatrixOperation::kNONE, *wc, MatrixOperation::kTRANSPOSE)->getOutput(0);
    if (b.empty())
        return matmul;
    auto *bc = net->addConstant(Dims3{1, 1, out_dim}, arena.addF32(b))->getOutput(0);
    return net->addElementWise(*matmul, *bc, ElementWiseOperation::kSUM)->getOutput(0);
}

std::vector<float> applyScaleToRows(const std::vector<float> &mat, const std::vector<float> &scale, int rows, int cols)
{
    std::vector<float> out(mat.size());
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) out[size_t(r) * cols + c] = mat[size_t(r) * cols + c] * scale[size_t(r)];
    return out;
}

std::vector<float> applyScaleToVec(const std::vector<float> &vec, const std::vector<float> &scale)
{
    std::vector<float> out(vec.size());
    for (size_t i = 0; i < vec.size(); ++i) out[i] = vec[i] * scale[i];
    return out;
}

void validateDinoV3WeightsForFastPath(const irt::model::internal::DinoV3Weights &w)
{
    if ((w.embed_dim != 384 && w.embed_dim != 768) || w.depth != 12
        || (w.embed_dim == 384 && w.num_heads != 6) || (w.embed_dim == 768 && w.num_heads != 12)
        || w.patch_size != 16 || w.extra_tokens != 4 || w.layers.size() != 12)
        throw Exception(Status::ERROR_INVALID_ARGUMENT,
                        "Fast DINOv3 patch engine requires 12-layer ViT-S/16 or ViT-B/16 weights");
}

std::vector<char> serializeBuilderNetwork(IBuilder &builder, INetworkDefinition &net, IBuilderConfig &cfg,
                                          const BuilderLogger &logger)
{
    std::unique_ptr<IHostMemory> mem(builder.buildSerializedNetwork(net, cfg));
    if (!mem || mem->size() == 0)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "TensorRT engine build failed: %s",
                        logger.last_error.c_str());
    const auto *raw = static_cast<const char *>(mem->data());
    return {raw, raw + mem->size()};
}

} // namespace

HalfEncoderWeights packHalfEncoderWeights(const irt::model::internal::DinoV3Weights &w, int fixed_grid)
{
    validateDinoV3WeightsForFastPath(w);
    const int c = w.embed_dim;

    HalfEncoderWeights out;
    out.layers.reserve(12 * (12 * size_t(c) * c * 2 + 15 * size_t(c) * 4));
    for (int i = 0; i < 12; ++i)
    {
        const auto &l = w.layers[size_t(i)];
        appendTransposedHalf(out.layers, l.qkv_weight, 3 * c, c);
        appendTransposedHalf(out.layers, l.proj_weight, c, c);
        appendTransposedHalf(out.layers, l.fc1_weight, 4 * c, c);
        appendTransposedHalf(out.layers, l.fc2_weight, c, 4 * c);

        appendBytes(out.layers, l.norm1_weight);
        appendBytes(out.layers, l.norm1_bias);
        appendBytes(out.layers, l.qkv_bias);
        appendBytes(out.layers, l.proj_bias);
        appendBytes(out.layers, l.ls1_gamma);
        appendBytes(out.layers, l.norm2_weight);
        appendBytes(out.layers, l.norm2_bias);
        appendBytes(out.layers, l.fc2_bias);
        appendBytes(out.layers, l.ls2_gamma);
        appendBytes(out.layers, l.fc1_bias);
    }

    appendHalf(out.patch, w.patch_weight);
    appendHalf(out.patch, w.patch_bias);
    appendHalf(out.patch, w.cls_token);
    appendHalf(out.patch, w.register_tokens);
    appendBytes(out.patch, w.norm_weight);
    appendBytes(out.patch, w.norm_bias);

    const int head_dim = c / w.num_heads;
    if (fixed_grid > 0)
    {
        appendHalf(out.rope, irt::model::internal::makeDinoV3RopeTable(fixed_grid, fixed_grid, head_dim, w.rope_periods, false));
        appendHalf(out.rope, irt::model::internal::makeDinoV3RopeTable(fixed_grid, fixed_grid, head_dim, w.rope_periods, true));
    }
    else
    {
        for (bool make_sin : {false, true})
            for (int k = 1; k <= 8; ++k)
                appendHalf(out.rope, irt::model::internal::makeDinoV3RopeTable(3, 3 * k, head_dim, w.rope_periods, make_sin));
    }
    return out;
}

Fp8LocalWeights packFp8LocalWeights(const irt::model::internal::DinoV3Weights &w, const Fp8CalibrationData &cal)
{
    validateDinoV3WeightsForFastPath(w);
    const int c = w.embed_dim;

    Fp8LocalWeights out;
    out.dim          = c;
    out.norm_epsilon = w.norm_epsilon;

    const float patch_w_scale = packE4M3(out.patch_w, w.patch_weight, 448.0f);
    out.patch_scale           = patch_w_scale / 128.0f;

    out.patch_b.reserve(size_t(c));
    for (float v : w.patch_bias) out.patch_b.push_back(floatToHalfBits(v));

    out.special.reserve(size_t(5 * c));
    for (float v : w.cls_token) out.special.push_back(floatToHalfBits(v));
    for (float v : w.register_tokens) out.special.push_back(floatToHalfBits(v));

    out.norm.reserve(size_t(2 * c));
    out.norm.insert(out.norm.end(), w.norm_weight.begin(), w.norm_weight.end());
    out.norm.insert(out.norm.end(), w.norm_bias.begin(), w.norm_bias.end());

    const int head_dim = c / w.num_heads;
    for (int k = 1; k <= 8; ++k)
    {
        const auto cs = irt::model::internal::makeDinoV3RopeTable(3, 3 * k, head_dim, w.rope_periods, false);
        const auto sn = irt::model::internal::makeDinoV3RopeTable(3, 3 * k, head_dim, w.rope_periods, true);
        for (float v : cs) out.rope_cos.push_back(floatToHalfBits(v));
        for (float v : sn) out.rope_sin.push_back(floatToHalfBits(v));
    }

    for (int i = 0; i < 12; ++i)
    {
        const auto &l = w.layers[size_t(i)];
        auto       &p = out.params[size_t(i)];
        auto       &lw = out.layer_w[size_t(i)];
        auto       &lv = out.layer_v[size_t(i)];

        const float p0 = std::max(cal.peaks[size_t(i) * 4 + 0], 448e-8f);
        const float p1 = std::max(cal.peaks[size_t(i) * 4 + 1], 448e-8f);
        const float p2 = std::max(cal.peaks[size_t(i) * 4 + 2], 448e-8f);
        const float p3 = std::max(cal.peaks[size_t(i) * 4 + 3], 448e-8f);

        p.a[0]  = p0 / 16.0f;
        p.a[1]  = packE4M3(lw, l.qkv_weight, 3840.0f / float(c));
        p.a[2]  = p1 / 16.0f;
        p.a[3]  = packE4M3(lw, l.proj_weight, 3840.0f / float(c));
        p.a[4]  = p2 / 16.0f;
        p.a[5]  = packE4M3(lw, l.fc1_weight, 3840.0f / float(c));
        p.a[6]  = p3 / 8.0f;
        p.a[7]  = packE4M3(lw, l.fc2_weight, 1920.0f / float(c));
        p.a[8]  = packE4M3(lw, l.fc1_bias, 448.0f);
        p.a[9]  = w.norm_epsilon;
        p.a[10] = w.norm_epsilon;

        lv.reserve(size_t(11 * c));
        lv.insert(lv.end(), l.norm1_weight.begin(), l.norm1_weight.end());
        lv.insert(lv.end(), l.norm1_bias.begin(), l.norm1_bias.end());
        lv.insert(lv.end(), l.qkv_bias.begin(), l.qkv_bias.end());
        lv.insert(lv.end(), l.proj_bias.begin(), l.proj_bias.end());
        lv.insert(lv.end(), l.ls1_gamma.begin(), l.ls1_gamma.end());
        lv.insert(lv.end(), l.norm2_weight.begin(), l.norm2_weight.end());
        lv.insert(lv.end(), l.norm2_bias.begin(), l.norm2_bias.end());
        lv.insert(lv.end(), l.fc2_bias.begin(), l.fc2_bias.end());
        lv.insert(lv.end(), l.ls2_gamma.begin(), l.ls2_gamma.end());
    }

    return out;
}

std::vector<char> buildFp16PackedEngine(const irt::model::internal::DinoV3Weights &w, int side, int max_batch, int device)
{
    validateDinoV3WeightsForFastPath(w);
    if (side <= 0 || side % 16 != 0 || max_batch < 1)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid FP16 packed engine geometry");

    checkGpu(cudaSetDevice(device));
    BuilderLogger                     logger;
    std::unique_ptr<IBuilder>         builder(createInferBuilder(logger));
    if (!builder)
        throw Exception(Status::ERROR_DEVICE, "Failed to create TensorRT builder");
    if (!builder->platformHasFastFp16())
        throw Exception(Status::ERROR_NOT_IMPLEMENTED, "GPU lacks fast FP16 support");

    std::unique_ptr<INetworkDefinition> net(builder->createNetworkV2(0));
    std::unique_ptr<IBuilderConfig>     cfg(builder->createBuilderConfig());
    if (!net || !cfg)
        throw Exception(Status::ERROR_DEVICE, "Failed to create TensorRT network or config");

    BuilderArena arena;
    const int    grid      = side / 16;
    const int    num_patch = grid * grid;
    const int    prefix    = 5;
    const int    c         = w.embed_dim;
    const int    heads     = w.num_heads;
    const int    head_dim  = c / heads;

    auto *input = net->addInput("roi_halfpatch", DataType::kHALF, Dims3{-1, num_patch, 768});
    auto *pw_h  = net->addConstant(Dims3{1, c, 768}, arena.addF16(w.patch_weight))->getOutput(0);
    auto *pb_h  = net->addConstant(Dims3{1, 1, c}, arena.addF16(w.patch_bias))->getOutput(0);
    auto *mm    = net->addMatrixMultiply(*input, MatrixOperation::kNONE, *pw_h, MatrixOperation::kTRANSPOSE)->getOutput(0);
    auto *emb_h = net->addElementWise(*mm, *pb_h, ElementWiseOperation::kSUM)->getOutput(0);
    auto *patches = net->addCast(*emb_h, DataType::kFLOAT)->getOutput(0);

    std::vector<float> special_vec;
    special_vec.reserve(size_t(prefix * c));
    special_vec.insert(special_vec.end(), w.cls_token.begin(), w.cls_token.end());
    special_vec.insert(special_vec.end(), w.register_tokens.begin(), w.register_tokens.end());
    auto *special_c = net->addConstant(Dims3{1, prefix, c}, arena.addF32(std::move(special_vec)))->getOutput(0);
    auto *special_b = broadcastFirstDim(net.get(), arena, *special_c, *patches, DataType::kFLOAT);

    std::array<ITensor *, 2> tok_parts{special_b, patches};
    auto                    *tok_cat = net->addConcatenation(tok_parts.data(), 2);
    tok_cat->setAxis(1);
    ITensor *x = tok_cat->getOutput(0);

    auto *cos_t = net->addConstant(
                         Dims4{1, 1, num_patch, head_dim},
                         arena.addF32(irt::model::internal::makeDinoV3RopeTable(grid, grid, head_dim, w.rope_periods, false)))
                      ->getOutput(0);
    auto *sin_t = net->addConstant(
                         Dims4{1, 1, num_patch, head_dim},
                         arena.addF32(irt::model::internal::makeDinoV3RopeTable(grid, grid, head_dim, w.rope_periods, true)))
                      ->getOutput(0);

    auto *neg_one    = net->addConstant(Dims4{1, 1, 1, 1}, arena.addF32({-1.0f}))->getOutput(0);
    auto *scale_qk   = net->addConstant(Dims4{1, 1, 1, 1}, arena.addF32({1.0f / std::sqrt(float(head_dim))}))->getOutput(0);
    auto *half_const = net->addConstant(Dims3{1, 1, 1}, arena.addF32({0.5f}))->getOutput(0);
    auto *one_const  = net->addConstant(Dims3{1, 1, 1}, arena.addF32({1.0f}))->getOutput(0);
    auto *inv_sqrt2  = net->addConstant(Dims3{1, 1, 1}, arena.addF32({0.70710678118654752440f}))->getOutput(0);

    auto rotateRope = [&](ITensor &tensor) -> ITensor *
    {
        auto *prefix_s = slicePreserveBatch(net.get(), arena, tensor, Dims4{0, 0, 0, 0}, {heads, prefix, head_dim});
        auto *patch_s  = slicePreserveBatch(net.get(), arena, tensor, Dims4{0, 0, prefix, 0}, {heads, num_patch, head_dim});
        auto *hi_half  = slicePreserveBatch(net.get(), arena, *patch_s, Dims4{0, 0, 0, head_dim / 2},
                                            {heads, num_patch, head_dim / 2});
        auto *lo_half  = slicePreserveBatch(net.get(), arena, *patch_s, Dims4{0, 0, 0, 0}, {heads, num_patch, head_dim / 2});
        auto *neg_hi   = net->addElementWise(*hi_half, *neg_one, ElementWiseOperation::kPROD)->getOutput(0);
        std::array<ITensor *, 2> swapped{neg_hi, lo_half};
        auto                    *swapped_cat = net->addConcatenation(swapped.data(), 2);
        swapped_cat->setAxis(3);
        auto *p_cos = net->addElementWise(*patch_s, *cos_t, ElementWiseOperation::kPROD)->getOutput(0);
        auto *h_sin = net->addElementWise(*swapped_cat->getOutput(0), *sin_t, ElementWiseOperation::kPROD)->getOutput(0);
        auto *rot   = net->addElementWise(*p_cos, *h_sin, ElementWiseOperation::kSUM)->getOutput(0);
        std::array<ITensor *, 2> joined{prefix_s, rot};
        auto                    *joined_cat = net->addConcatenation(joined.data(), 2);
        joined_cat->setAxis(2);
        return joined_cat->getOutput(0);
    };

    const int seq = prefix + num_patch;
    for (int i = 0; i < 12; ++i)
    {
        const auto &l  = w.layers[size_t(i)];
        auto       *n1 = addLayerNorm3D(net.get(), arena, *x, l.norm1_weight, l.norm1_bias, c, w.norm_epsilon);
        auto       *qkv = addLinear3D(net.get(), arena, *n1, l.qkv_weight, l.qkv_bias, 3 * c, c);
        auto        makeHead = [&](int idx) -> ITensor *
        {
            auto *sl = slicePreserveBatch(net.get(), arena, *qkv, Dims3{0, 0, idx * c}, {seq, c});
            auto *sh = net->addShuffle(*sl);
            sh->setReshapeDimensions(Dims4{0, seq, heads, head_dim});
            sh->setSecondTranspose(Permutation{0, 2, 1, 3});
            return sh->getOutput(0);
        };
        auto *q     = rotateRope(*makeHead(0));
        auto *k     = rotateRope(*makeHead(1));
        auto *v     = makeHead(2);
        auto *q_sc  = net->addElementWise(*q, *scale_qk, ElementWiseOperation::kPROD)->getOutput(0);
        auto *qk    = net->addMatrixMultiply(*q_sc, MatrixOperation::kNONE, *k, MatrixOperation::kTRANSPOSE)->getOutput(0);
        auto *sm    = net->addSoftMax(*qk);
        sm->setAxes(1u << 3);
        sm->setPrecision(DataType::kFLOAT);
        sm->setOutputType(0, DataType::kFLOAT);
        auto *pv     = net->addMatrixMultiply(*sm->getOutput(0), MatrixOperation::kNONE, *v, MatrixOperation::kNONE)->getOutput(0);
        auto *merged = net->addShuffle(*pv);
        merged->setFirstTranspose(Permutation{0, 2, 1, 3});
        merged->setReshapeDimensions(Dims3{0, seq, c});

        // Fold layer_scale1 into proj output projection.
        const auto proj_w_folded = applyScaleToRows(l.proj_weight, l.ls1_gamma, c, c);
        const auto proj_b_folded = applyScaleToVec(l.proj_bias, l.ls1_gamma);
        auto      *attn_out      = addLinear3D(net.get(), arena, *merged->getOutput(0), proj_w_folded, proj_b_folded, c, c);
        x                        = net->addElementWise(*x, *attn_out, ElementWiseOperation::kSUM)->getOutput(0);

        auto *n2     = addLayerNorm3D(net.get(), arena, *x, l.norm2_weight, l.norm2_bias, c, w.norm_epsilon);
        auto *fc1    = addLinear3D(net.get(), arena, *n2, l.fc1_weight, l.fc1_bias, 4 * c, c);
        auto *erf_in = net->addElementWise(*fc1, *inv_sqrt2, ElementWiseOperation::kPROD)->getOutput(0);
        auto *erf    = net->addUnary(*erf_in, UnaryOperation::kERF)->getOutput(0);
        auto *one_p  = net->addElementWise(*erf, *one_const, ElementWiseOperation::kSUM)->getOutput(0);
        auto *half_a = net->addElementWise(*fc1, *half_const, ElementWiseOperation::kPROD)->getOutput(0);
        auto *gelu   = net->addElementWise(*half_a, *one_p, ElementWiseOperation::kPROD)->getOutput(0);

        // Fold layer_scale2 into fc2 output projection.
        const auto fc2_w_folded = applyScaleToRows(l.fc2_weight, l.ls2_gamma, c, 4 * c);
        const auto fc2_b_folded = applyScaleToVec(l.fc2_bias, l.ls2_gamma);
        auto      *mlp_out      = addLinear3D(net.get(), arena, *gelu, fc2_w_folded, fc2_b_folded, c, 4 * c);
        x                  = net->addElementWise(*x, *mlp_out, ElementWiseOperation::kSUM)->getOutput(0);
    }

    auto *x_norm    = addLayerNorm3D(net.get(), arena, *x, w.norm_weight, w.norm_bias, c, w.norm_epsilon);
    auto *cls_slice = slicePreserveBatch(net.get(), arena, *x_norm, Dims3{0, 0, 0}, {1, c});
    auto *cls_shuf  = net->addShuffle(*cls_slice);
    cls_shuf->setReshapeDimensions(Dims2{0, c});
    auto *cls_out   = cls_shuf->getOutput(0);
    auto *patch_out = slicePreserveBatch(net.get(), arena, *x_norm, Dims3{0, prefix, 0}, {num_patch, c});

    cls_out->setName("cls");
    patch_out->setName("x_norm_patchtokens");
    cls_out->setType(DataType::kFLOAT);
    patch_out->setType(DataType::kFLOAT);
    net->markOutput(*cls_out);
    net->markOutput(*patch_out);

    auto *prof = builder->createOptimizationProfile();
    if (!prof || !prof->setDimensions(input->getName(), OptProfileSelector::kMIN, Dims3{1, num_patch, 768})
        || !prof->setDimensions(input->getName(), OptProfileSelector::kOPT,
                                Dims3{std::min(max_batch, 50), num_patch, 768})
        || !prof->setDimensions(input->getName(), OptProfileSelector::kMAX, Dims3{max_batch, num_patch, 768})
        || cfg->addOptimizationProfile(prof) < 0)
        throw Exception(Status::ERROR_DEVICE, "Failed to configure TensorRT profile for FP16 packed engine");

    cfg->setFlag(BuilderFlag::kFP16);
    cfg->setFlag(BuilderFlag::kPREFER_PRECISION_CONSTRAINTS);
    return serializeBuilderNetwork(*builder, *net, *cfg, logger);
}

std::vector<char> buildFp8FusedEngine(const irt::model::internal::DinoV3Weights &w, const Fp8CalibrationData &cal,
                                      int side, int max_batch, int device)
{
    if (!fp8FusedSupported())
        throw Exception(Status::ERROR_NOT_IMPLEMENTED, "CUTLASS FP8 fused blocks require CUDA >= 12.8 and CUTLASS");
    validateDinoV3WeightsForFastPath(w);

    const int grid      = side / 16;
    const int num_patch = grid * grid;
    if (side <= 0 || side % 16 != 0 || num_patch + 5 > 77 || max_batch < 1)
        throw Exception(Status::ERROR_INVALID_ARGUMENT,
                        "FP8 fused engine requires side divisible by 16 with <= 72 patches (side <= 128)");

    checkGpu(cudaSetDevice(device));
    cudaDeviceProp prop{};
    checkGpu(cudaGetDeviceProperties(&prop, device));
    if (prop.major * 10 + prop.minor < 89)
        throw Exception(Status::ERROR_NOT_IMPLEMENTED, "FP8 fused engine requires SM89+ GPU (got SM %d.%d)",
                        prop.major, prop.minor);

    auto packed = packFp8LocalWeights(w, cal);

    BuilderLogger             logger;
    std::unique_ptr<IBuilder> builder(createInferBuilder(logger));
    if (!builder)
        throw Exception(Status::ERROR_DEVICE, "Failed to create TensorRT builder");
    if (!registerFp8Blocks(builder->getPluginRegistry()))
        throw Exception(Status::ERROR_DEVICE, "Failed to register DinoRoiPatch / DinoRoiBlockH TensorRT plugins");
    if (!builder->platformHasFastFp16())
        throw Exception(Status::ERROR_NOT_IMPLEMENTED, "GPU lacks fast FP16 support for FP8 fused engine");

    std::unique_ptr<INetworkDefinition> net(builder->createNetworkV2(0));
    std::unique_ptr<IBuilderConfig>     cfg(builder->createBuilderConfig());
    if (!net || !cfg)
        throw Exception(Status::ERROR_DEVICE, "Failed to create TensorRT network or config");

    BuilderArena                            arena;
    std::vector<std::unique_ptr<IPluginV3>> owned_plugins;

    auto makePlugin = [&](const char *name, const float *scales, int count) -> IPluginV3 &
    {
        auto *base    = builder->getPluginRegistry().getCreator(name, "1", "");
        auto *creator = dynamic_cast<IPluginCreatorV3One *>(base);
        if (!creator)
            throw Exception(Status::ERROR_DEVICE, "Missing TensorRT plugin creator: %s", name);
        PluginField           field{"scales", scales, PluginFieldType::kFLOAT32, count};
        PluginFieldCollection fc{1, &field};
        std::unique_ptr<IPluginV3> inst(creator->createPlugin(name, &fc, TensorRTPhase::kBUILD));
        if (!inst)
            throw Exception(Status::ERROR_DEVICE, "Failed to create TensorRT plugin instance: %s", name);
        owned_plugins.push_back(std::move(inst));
        return *owned_plugins.back();
    };

    const int c = w.embed_dim;
    auto     *input     = net->addInput("roi_p16", DataType::kFP8, Dims3{-1, num_patch, 768});
    auto     *pw_const  = net->addConstant(Dims{1, {int64_t(packed.patch_w.size() / 4)}},
                                           arena.addI32Bytes(std::move(packed.patch_w)))
                           ->getOutput(0);
    auto     *pb_const  = net->addConstant(Dims{1, {c}}, arena.addRawF16(std::move(packed.patch_b)))->getOutput(0);
    std::array<ITensor *, 3> patch_in{input, pw_const, pb_const};
    auto *patch_layer = net->addPluginV3(patch_in.data(), 3, nullptr, 0, makePlugin("DinoRoiPatch", &packed.patch_scale, 1));
    if (!patch_layer)
        throw Exception(Status::ERROR_DEVICE, "Failed to add DinoRoiPatch plugin layer");
    auto *patches_h = patch_layer->getOutput(0);

    auto *special_c = net->addConstant(Dims3{1, 5, c}, arena.addRawF16(std::move(packed.special)))->getOutput(0);
    auto *special_b = broadcastFirstDim(net.get(), arena, *special_c, *patches_h, DataType::kHALF);
    std::array<ITensor *, 2> tok_in{special_b, patches_h};
    auto                    *tok_cat = net->addConcatenation(tok_in.data(), 2);
    tok_cat->setAxis(1);
    ITensor *hidden = tok_cat->getOutput(0);

    const int head_dim = c / w.num_heads;
    auto     *cos_c    = net->addConstant(
                         Dims2{num_patch, head_dim},
                         arena.addF16(irt::model::internal::makeDinoV3RopeTable(grid, grid, head_dim, w.rope_periods, false)))
                      ->getOutput(0);
    auto     *sin_c    = net->addConstant(
                         Dims2{num_patch, head_dim},
                         arena.addF16(irt::model::internal::makeDinoV3RopeTable(grid, grid, head_dim, w.rope_periods, true)))
                      ->getOutput(0);

    for (int i = 0; i < 12; ++i)
    {
        auto *w_const = net->addConstant(Dims{1, {int64_t(packed.layer_w[size_t(i)].size() / 4)}},
                                         arena.addI32Bytes(std::move(packed.layer_w[size_t(i)])))
                            ->getOutput(0);
        auto *v_const = net->addConstant(Dims{1, {int64_t(packed.layer_v[size_t(i)].size())}},
                                         arena.addF32(std::move(packed.layer_v[size_t(i)])))
                            ->getOutput(0);
        std::array<ITensor *, 5> block_in{hidden, cos_c, sin_c, w_const, v_const};
        auto *blk = net->addPluginV3(block_in.data(), 5, nullptr, 0,
                                     makePlugin("DinoRoiBlockH", packed.params[size_t(i)].a, 11));
        if (!blk)
            throw Exception(Status::ERROR_DEVICE, "Failed to add DinoRoiBlockH plugin layer %d", i);
        hidden = blk->getOutput(0);
    }

    auto *hidden_f32 = net->addCast(*hidden, DataType::kFLOAT)->getOutput(0);
    auto *x_norm     = addLayerNorm3D(net.get(), arena, *hidden_f32, w.norm_weight, w.norm_bias, c, w.norm_epsilon);
    auto *cls_slice  = slicePreserveBatch(net.get(), arena, *x_norm, Dims3{0, 0, 0}, {1, c});
    auto *cls_shuf   = net->addShuffle(*cls_slice);
    cls_shuf->setReshapeDimensions(Dims2{0, c});
    auto *cls_out   = cls_shuf->getOutput(0);
    auto *patch_out = slicePreserveBatch(net.get(), arena, *x_norm, Dims3{0, 5, 0}, {num_patch, c});

    cls_out->setName("cls");
    patch_out->setName("x_norm_patchtokens");
    cls_out->setType(DataType::kFLOAT);
    patch_out->setType(DataType::kFLOAT);
    net->markOutput(*cls_out);
    net->markOutput(*patch_out);

    auto *prof = builder->createOptimizationProfile();
    if (!prof || !prof->setDimensions(input->getName(), OptProfileSelector::kMIN, Dims3{1, num_patch, 768})
        || !prof->setDimensions(input->getName(), OptProfileSelector::kOPT,
                                Dims3{std::min(max_batch, 50), num_patch, 768})
        || !prof->setDimensions(input->getName(), OptProfileSelector::kMAX, Dims3{max_batch, num_patch, 768})
        || cfg->addOptimizationProfile(prof) < 0)
        throw Exception(Status::ERROR_DEVICE, "Failed to configure TensorRT profile for FP8 fused engine");

    cfg->setFlag(BuilderFlag::kFP8);
    cfg->setFlag(BuilderFlag::kFP16);
    cfg->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 512ULL << 20);
    return serializeBuilderNetwork(*builder, *net, *cfg, logger);
}

std::vector<char> buildStandardEngine(const std::filesystem::path &weights_file, const RoiPatchConfig &config,
                                      int device)
{
    auto cfg = std::make_unique<model::IModelConfig>();
    cfg->setRuntime(model::ModelRuntime{model::ModelRuntime::Backend::TensorRT,
                                        model::ModelRuntime::Device::GPU, device});
    cfg->setPrecision(config.precision);
    cfg->setInputShapes({
        {1, 3, config.input_size, config.input_size}
    });
    cfg->setDynamicBatchRange(1, std::min(config.max_batch, 50), config.max_batch);
    cfg->setFeatureOnly(true);
    cfg->setFeatureTensorNames({"cls", "x_norm_patchtokens"});
    cfg->setOutputTensorNames({"cls", "x_norm_patchtokens"});

    auto built = model::CreateModel(config.model_name, std::move(cfg));
    if (!built)
        throw Exception(Status::ERROR_NOT_IMPLEMENTED, "Unsupported ROI patch model: %s", config.model_name.c_str());

    built->build(weights_file.string());

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto tmp_engine
        = tmp_dir / ("inferrt_std_patch_" + std::to_string(std::hash<std::string>{}(weights_file.string())) + ".engine");
    struct Cleanup
    {
        std::filesystem::path p;
        ~Cleanup()
        {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } cleanup{tmp_engine};

    built->save(tmp_engine.string());
    std::ifstream in(tmp_engine, std::ios::binary | std::ios::ate);
    if (!in)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed to read serialized standard engine");
    const auto sz = in.tellg();
    if (sz <= 0)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Serialized standard engine is empty");
    std::vector<char> bytes(static_cast<size_t>(sz));
    in.seekg(0);
    in.read(bytes.data(), sz);
    if (!in)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed reading serialized standard engine bytes");
    return bytes;
}

} // namespace irt::features::patch
