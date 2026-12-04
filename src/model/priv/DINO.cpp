#include "DINO.hpp"

#include "GraphBuilder.hpp"
#include "Weights.hpp"

#include <NvInfer.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/model/IModel.h>
#include <inferrt/model/ModelFactory.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace irt::model {
namespace {

using priv::Binary;
using priv::GraphTensor;
using priv::Unary;
constexpr float kPi = 3.14159265358979323846F;

/**
 * @brief DINO 构建期派生出的输入几何信息。
 */
struct DINOInputGeometry
{
    int batch;         ///< 配置中的默认 batch；建网时第 0 维可由 TensorRT profile 动态决定。
    int channels;      ///< 输入通道数，应为 3。
    int height;        ///< 输入图像高度。
    int width;         ///< 输入图像宽度。
    int grid_h;        ///< patch 网格高度。
    int grid_w;        ///< patch 网格宽度。
    int num_patches;   ///< patch token 数量。
    int prefix_tokens; ///< cls token + register/storage token 数量。
    int num_tokens;    ///< prefix token + patch token 总数。
    int head_dim;      ///< 单个 attention head 的通道维度。
};

constexpr const char *kDINOTag = "DINO";

inline const nvinfer1::Weights &requireWeight(const WeightsMap &weights_map, const std::string &key,
                                              int64_t expected_count = -1)
{
    return irt::model::requireWeight(weights_map, key, kDINOTag, expected_count);
}

/**
 * @brief 返回第一个存在的权重 key。
 */
const nvinfer1::Weights &requireAnyWeight(const WeightsMap &weights_map, const std::vector<std::string> &candidate_keys,
                                          int64_t expected_count)
{
    for (const auto &key : candidate_keys)
    {
        if (hasWeight(weights_map, key))
        {
            return requireWeight(weights_map, key, expected_count);
        }
    }

    throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Missing DINO weight: %s", candidate_keys.front().c_str());
}

/**
 * @brief 获取 float 权重中的单个元素。
 */
float weightValue(const nvinfer1::Weights &weights, int64_t index)
{
    const auto *values = static_cast<const float *>(weights.values);
    return values[index];
}

std::vector<float> resolveRopePeriods(const WeightsMap &weights_map, const DINOInputGeometry &geometry)
{
    const int period_count = geometry.head_dim / 4;
    if (hasWeight(weights_map, "rope_embed.periods"))
    {
        const auto        &periods = requireWeight(weights_map, "rope_embed.periods", period_count);
        std::vector<float> values(static_cast<size_t>(period_count));
        for (int i = 0; i < period_count; ++i)
        {
            values[static_cast<size_t>(i)] = weightValue(periods, i);
        }
        return values;
    }

    std::vector<float> values(static_cast<size_t>(period_count));
    for (int i = 0; i < period_count; ++i)
    {
        values[static_cast<size_t>(i)]
            = std::pow(100.0F, 2.0F * static_cast<float>(i) / static_cast<float>(geometry.head_dim / 2));
    }
    return values;
}

std::vector<float> makeRopeTable(const DINOInputGeometry &geometry, const std::vector<float> &periods, bool make_sin)
{
    const size_t table_size = irt::checkedSizeProduct(
        {static_cast<size_t>(geometry.num_patches), static_cast<size_t>(geometry.head_dim)}, "DINO RoPE table");
    std::vector<float> table(table_size);
    size_t             offset = 0;

    for (int y = 0; y < geometry.grid_h; ++y)
    {
        const float coord_h = 2.0F * ((static_cast<float>(y) + 0.5F) / static_cast<float>(geometry.grid_h)) - 1.0F;
        for (int x = 0; x < geometry.grid_w; ++x)
        {
            const float coord_w = 2.0F * ((static_cast<float>(x) + 0.5F) / static_cast<float>(geometry.grid_w)) - 1.0F;

            std::vector<float> half_angles;
            half_angles.reserve(static_cast<size_t>(geometry.head_dim / 2));
            for (const float period : periods)
            {
                half_angles.push_back(2.0F * kPi * coord_h / period);
            }
            for (const float period : periods)
            {
                half_angles.push_back(2.0F * kPi * coord_w / period);
            }

            for (int repeat = 0; repeat < 2; ++repeat)
            {
                (void)repeat;
                for (const float angle : half_angles)
                {
                    table[offset++] = make_sin ? std::sin(angle) : std::cos(angle);
                }
            }
        }
    }
    return table;
}

int swigluHiddenDim(const DINOTransformerSpec &spec)
{
    const int raw_hidden = static_cast<int>(std::lround(static_cast<float>(spec.embed_dim) * spec.mlp_ratio));
    const int reduced    = static_cast<int>(static_cast<float>(raw_hidden) * 2.0F / 3.0F);
    const int align      = std::max(1, spec.swiglu_align);
    return reduced + ((align - (reduced % align)) % align);
}

DINOInputGeometry resolveInputGeometry(const DINOTransformerSpec &spec, const IModelConfig &config)
{
    const auto       &shape = config.inputShape();
    DINOInputGeometry geometry{};
    geometry.batch    = static_cast<int>(shape[0]);
    geometry.channels = static_cast<int>(shape[1]);
    geometry.height   = static_cast<int>(shape[2]);
    geometry.width    = static_cast<int>(shape[3]);

    if (geometry.batch <= 0)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "DINO requires a positive batch size, got %d",
                             geometry.batch);
    }
    if (geometry.channels != 3)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "DINO requires 3 input channels, got %d",
                             geometry.channels);
    }
    if (geometry.height % spec.patch_size != 0 || geometry.width % spec.patch_size != 0)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "DINO input H/W must be divisible by patch size %d, got H=%d W=%d", spec.patch_size,
                             geometry.height, geometry.width);
    }
    if (spec.embed_dim % spec.num_heads != 0)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "DINO embed_dim (%d) must be divisible by num_heads (%d)",
                             spec.embed_dim, spec.num_heads);
    }

    geometry.grid_h        = geometry.height / spec.patch_size;
    geometry.grid_w        = geometry.width / spec.patch_size;
    geometry.num_patches   = geometry.grid_h * geometry.grid_w;
    geometry.prefix_tokens = 1 + spec.extra_tokens;
    geometry.num_tokens    = geometry.prefix_tokens + geometry.num_patches;
    geometry.head_dim      = spec.embed_dim / spec.num_heads;

    if (spec.version == DINOVersion::V3 && geometry.head_dim % 4 != 0)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "DINOv3 RoPE requires head_dim divisible by 4, got %d",
                             geometry.head_dim);
    }
    return geometry;
}

class DinoGraph
{
public:
    DinoGraph(priv::GraphBuilder &graph, const WeightsMap &weights, const DINOTransformerSpec &spec,
              const IModelConfig &config)
        : g(graph)
        , w(weights)
        , s(spec)
        , geo(resolveInputGeometry(s, config))
        , c(config)
    {
    }

    void build()
    {
        const int   d = s.embed_dim, n = geo.num_patches, h = s.num_heads, k = geo.head_dim, p = geo.prefix_tokens;
        const auto &sh = c.inputShape();
        auto image     = g.input(c.inputTensorNames().at(0), {c.dynamicBatch() ? -1 : sh[0], 3, geo.height, geo.width});
        named["input"] = image;
        auto y         = g.conv(
            image,
            weight("patch_embed.proj.weight", checkedWeightProduct({d, 3, s.patch_size, s.patch_size}, "DINO patch")),
            weight("patch_embed.proj.bias", d), d, s.patch_size, s.patch_size);
        auto patches         = g.transpose(g.reshape(y, {0, d, n}), {0, 2, 1});
        named["patch_embed"] = patches;
        auto        cls      = g.expandBatch(g.constant({1, 1, d}, weight("cls_token", d)), patches);
        GraphTensor extra;
        if (s.extra_tokens)
            extra = g.expandBatch(g.constant({1, s.extra_tokens, d},
                                             requireAnyWeight(w, {"register_tokens", "reg_token", "storage_tokens"},
                                                              int64_t(s.extra_tokens) * d)),
                                  patches);
        GraphTensor full_pos;
        if (s.version == DINOVersion::V2)
        {
            auto pos = weight("pos_embed");
            auto len = pos.count / d;
            if (pos.count % d || (len != n && len != n + 1 && len != n + p))
                throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "DINOv2 pos_embed token count mismatch");
            auto table = g.constant({1, len, d}, pos);
            if (len == n + 1)
            {
                cls     = g.binary(Binary::Add, cls, g.slice(table, 1, 0, 1));
                patches = g.binary(Binary::Add, patches, g.slice(table, 1, 1, n));
            }
            else if (len == n)
                patches = g.binary(Binary::Add, patches, table);
            else
                full_pos = table;
        }
        auto x = s.extra_tokens ? g.concat({cls, extra, patches}, 1) : g.concat({cls, patches}, 1);
        if (!full_pos.id.empty())
            x = g.binary(Binary::Add, x, full_pos);
        named["tokens"] = x;
        if (finishFeatures())
            return;
        GraphTensor sin, cos;
        if (s.version == DINOVersion::V3)
        {
            auto periods = resolveRopePeriods(w, geo);
            sin          = g.constant({1, 1, n, k}, g.own(makeRopeTable(geo, periods, true)));
            cos          = g.constant({1, 1, n, k}, g.own(makeRopeTable(geo, periods, false)));
        }
        for (int i = 0; i < s.depth; ++i)
        {
            const auto key     = "blocks." + std::to_string(i);
            auto       input   = norm(x, key + ".norm1");
            const auto qkvName = key + ".attn.qkv";
            auto       bias    = emptyWeights();
            if (hasWeight(w, qkvName + ".bias"))
            {
                bias = weight(qkvName + ".bias", 3 * d);
                if (s.version == DINOVersion::V3 && hasWeight(w, qkvName + ".bias_mask"))
                {
                    auto              *v = static_cast<const float *>(bias.values);
                    std::vector<float> copy(v, v + 3 * d);
                    std::fill(copy.begin() + d, copy.begin() + 2 * d, 0.f);
                    bias = g.own(std::move(copy));
                }
            }
            else if (hasWeight(w, key + ".attn.q_bias") || hasWeight(w, key + ".attn.v_bias"))
            {
                std::vector<float> qkv(3 * d, 0.f);
                std::copy_n(static_cast<const float *>(weight(key + ".attn.q_bias", d).values), d, qkv.begin());
                std::copy_n(static_cast<const float *>(weight(key + ".attn.v_bias", d).values), d, qkv.begin() + 2 * d);
                bias = g.own(std::move(qkv));
            }
            auto qkv   = g.linear(input, weight(qkvName + ".weight", int64_t(d) * 3 * d), bias, 3 * d);
            auto heads = [&](int idx)
            {
                return g.transpose(g.reshape(g.slice(qkv, 2, idx * d, d), {0, n + p, h, k}), {0, 2, 1, 3});
            };
            auto q = heads(0), keys = heads(1), v = heads(2);
            if (s.version == DINOVersion::V3)
            {
                auto rotate = [&](const GraphTensor &t)
                {
                    auto patch = g.slice(t, 2, p, n);
                    auto half  = g.concat(
                        {g.unary(Unary::Neg, g.slice(patch, 3, k / 2, k / 2)), g.slice(patch, 3, 0, k / 2)}, 3);
                    return g.concat({g.slice(t, 2, 0, p), g.binary(Binary::Add, g.binary(Binary::Mul, patch, cos),
                                                                   g.binary(Binary::Mul, half, sin))},
                                    2);
                };
                q    = rotate(q);
                keys = rotate(keys);
            }
            auto prob
                = g.softmax(g.matmul(g.binary(Binary::Mul, q, g.scalar(4, 1.f / std::sqrt(float(k)))), keys, true), 3);
            auto attn = g.reshape(g.transpose(g.matmul(prob, v), {0, 2, 1, 3}), {0, n + p, d});
            x         = residual(x, linear(attn, key + ".attn.proj", d), key, 1);
            auto z    = norm(x, key + ".norm2");
            auto mlp  = key + ".mlp.";
            if (s.mlp_kind == DINOMlpKind::Mlp)
            {
                auto a   = linear(z, mlp + "fc1", int(std::lround(float(d) * s.mlp_ratio)));
                auto erf = g.unary(Unary::Erf, g.binary(Binary::Mul, a, g.scalar(3, .7071067811865475f)));
                z        = linear(g.binary(Binary::Mul, g.binary(Binary::Mul, a, g.scalar(3, .5f)),
                                           g.binary(Binary::Add, erf, g.scalar(3, 1.f))),
                                  mlp + "fc2", d);
            }
            else
            {
                int         hidden = swigluHiddenDim(s);
                GraphTensor gate, val;
                std::string end;
                if (s.mlp_kind == DINOMlpKind::PackedSwiGLU)
                {
                    auto both = linear(z, mlp + (hasWeight(w, mlp + "w12.weight") ? "w12" : "fc1"), hidden * 2);
                    gate      = g.slice(both, 2, 0, hidden);
                    val       = g.slice(both, 2, hidden, hidden);
                }
                else
                {
                    gate = linear(z, mlp + (hasWeight(w, mlp + "w1.weight") ? "w1" : "fc1_g"), hidden);
                    val  = linear(z, mlp + (hasWeight(w, mlp + "w2.weight") ? "w2" : "fc1_x"), hidden);
                }
                z = linear(g.binary(Binary::Mul, g.binary(Binary::Mul, gate, g.unary(Unary::Sigmoid, gate)), val),
                           mlp + (hasWeight(w, mlp + "w3.weight") ? "w3" : "fc2"), d);
            }
            x          = residual(x, z, key, 2);
            named[key] = named["block" + std::to_string(i)] = x;
            if (finishFeatures())
                return;
        }
        named["x_prenorm"] = x;
        x                  = norm(x, "norm");
        named["norm"]      = x;
        auto output        = g.reshape(g.slice(x, 1, 0, 1), {0, d});
        named["cls"] = named["pre_logits"] = named["x_norm_clstoken"] = output;
        if (s.extra_tokens)
            named["extra_tokens"] = named[s.version == DINOVersion::V2 ? "x_norm_regtokens" : "x_storage_tokens"]
                = g.slice(x, 1, 1, s.extra_tokens);
        named["x_norm_patchtokens"] = g.slice(x, 1, p, n);
        if (finishFeatures())
            return;
        if (c.featureOnly())
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Requested DINO feature is unavailable");
        if (c.outputTensorNames().size() != 1)
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "DINO requires one primary output");
        g.output(output, c.outputTensorNames().front());
    }

private:
    nvinfer1::Weights weight(const std::string &key, int64_t count = -1) const
    {
        return requireWeight(w, key, count);
    }

    GraphTensor norm(const GraphTensor &x, const std::string &key)
    {
        auto d = x.dims.back();
        return g.norm(x, weight(key + ".weight", d), weight(key + ".bias", d), s.norm_epsilon);
    }

    GraphTensor linear(const GraphTensor &x, const std::string &key, int out)
    {
        return g.linear(x, weight(key + ".weight", x.dims.back() * out),
                        hasWeight(w, key + ".bias") ? weight(key + ".bias", out) : emptyWeights(), out);
    }

    GraphTensor residual(const GraphTensor &x, GraphTensor y, const std::string &key, int which)
    {
        const auto n = std::to_string(which);
        for (const auto &weightKey : {key + ".ls" + n + ".gamma", key + ".gamma_" + n})
            if (hasWeight(w, weightKey))
            {
                y = g.binary(Binary::Mul, y, g.constant({1, 1, s.embed_dim}, weight(weightKey, s.embed_dim)));
                break;
            }
        return g.binary(Binary::Add, x, y);
    }

    bool finishFeatures()
    {
        if (!c.featureOnly())
            return false;
        for (auto &key : c.featureTensorNames())
            if (!named.count(key))
                return false;
        for (size_t i = 0; i < c.featureTensorNames().size(); ++i)
            g.output(named.at(c.featureTensorNames()[i]), c.outputTensorNames().at(i));
        return true;
    }

    priv::GraphBuilder        &g;
    const WeightsMap          &w;
    const DINOTransformerSpec &s;
    DINOInputGeometry          geo;
    const IModelConfig        &c;
    priv::GraphNames           named;
};

DINOTransformerSpec makeDINOv2Spec(const char *display_name, int image_size, int embed_dim, int depth, int num_heads,
                                   DINOMlpKind mlp_kind, int extra_tokens)
{
    return {display_name, image_size,      14,       embed_dim, depth, num_heads, extra_tokens,
            4.0F,         DINOVersion::V2, mlp_kind, 8,         1e-6F};
}

/**
 * @brief 生成 DINOv3 标准结构参数。
 */
DINOTransformerSpec makeDINOv3Spec(const char *display_name, int image_size, int embed_dim, int depth, int num_heads,
                                   float mlp_ratio, DINOMlpKind mlp_kind, int swiglu_align)
{
    return {display_name, image_size,      16,       embed_dim,    depth, num_heads, 4,
            mlp_ratio,    DINOVersion::V3, mlp_kind, swiglu_align, 1e-5F};
}

class DINOv2ViTS14 : public DINOTransformer
{
public:
    DINOv2ViTS14()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv2Spec("DINOv2ViTS14", 518, 384, 12, 6, DINOMlpKind::Mlp, 0);
    }

    static const char *key() noexcept
    {
        return "dinov2_vits14";
    }
};

class DINOv2ViTB14 : public DINOTransformer
{
public:
    DINOv2ViTB14()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv2Spec("DINOv2ViTB14", 518, 768, 12, 12, DINOMlpKind::Mlp, 0);
    }

    static const char *key() noexcept
    {
        return "dinov2_vitb14";
    }
};

class DINOv2ViTL14 : public DINOTransformer
{
public:
    DINOv2ViTL14()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv2Spec("DINOv2ViTL14", 518, 1024, 24, 16, DINOMlpKind::Mlp, 0);
    }

    static const char *key() noexcept
    {
        return "dinov2_vitl14";
    }
};

class DINOv2ViTG14 : public DINOTransformer
{
public:
    DINOv2ViTG14()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv2Spec("DINOv2ViTG14", 518, 1536, 40, 24, DINOMlpKind::PackedSwiGLU, 0);
    }

    static const char *key() noexcept
    {
        return "dinov2_vitg14";
    }
};

class DINOv2ViTS14Reg : public DINOTransformer
{
public:
    DINOv2ViTS14Reg()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv2Spec("DINOv2ViTS14Reg4", 518, 384, 12, 6, DINOMlpKind::Mlp, 4);
    }

    static const char *key() noexcept
    {
        return "dinov2_vits14_reg";
    }
};

class DINOv2ViTB14Reg : public DINOTransformer
{
public:
    DINOv2ViTB14Reg()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv2Spec("DINOv2ViTB14Reg4", 518, 768, 12, 12, DINOMlpKind::Mlp, 4);
    }

    static const char *key() noexcept
    {
        return "dinov2_vitb14_reg";
    }
};

class DINOv2ViTL14Reg : public DINOTransformer
{
public:
    DINOv2ViTL14Reg()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv2Spec("DINOv2ViTL14Reg4", 518, 1024, 24, 16, DINOMlpKind::Mlp, 4);
    }

    static const char *key() noexcept
    {
        return "dinov2_vitl14_reg";
    }
};

class DINOv2ViTG14Reg : public DINOTransformer
{
public:
    DINOv2ViTG14Reg()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv2Spec("DINOv2ViTG14Reg4", 518, 1536, 40, 24, DINOMlpKind::PackedSwiGLU, 4);
    }

    static const char *key() noexcept
    {
        return "dinov2_vitg14_reg";
    }
};

class DINOv3ViTS16 : public DINOTransformer
{
public:
    DINOv3ViTS16()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv3Spec("DINOv3ViTS16", 224, 384, 12, 6, 4.0F, DINOMlpKind::Mlp, 1);
    }

    static const char *key() noexcept
    {
        return "dinov3_vits16";
    }
};

class DINOv3ViTS16Plus : public DINOTransformer
{
public:
    DINOv3ViTS16Plus()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv3Spec("DINOv3ViTS16Plus", 224, 384, 12, 6, 6.0F, DINOMlpKind::SplitSwiGLU, 8);
    }

    static const char *key() noexcept
    {
        return "dinov3_vits16plus";
    }
};

class DINOv3ViTB16 : public DINOTransformer
{
public:
    DINOv3ViTB16()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv3Spec("DINOv3ViTB16", 224, 768, 12, 12, 4.0F, DINOMlpKind::Mlp, 1);
    }

    static const char *key() noexcept
    {
        return "dinov3_vitb16";
    }
};

class DINOv3ViTL16 : public DINOTransformer
{
public:
    DINOv3ViTL16()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv3Spec("DINOv3ViTL16", 224, 1024, 24, 16, 4.0F, DINOMlpKind::Mlp, 1);
    }

    static const char *key() noexcept
    {
        return "dinov3_vitl16";
    }
};

class DINOv3ViTL16Plus : public DINOTransformer
{
public:
    DINOv3ViTL16Plus()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv3Spec("DINOv3ViTL16Plus", 224, 1024, 24, 16, 6.0F, DINOMlpKind::SplitSwiGLU, 8);
    }

    static const char *key() noexcept
    {
        return "dinov3_vitl16plus";
    }
};

class DINOv3ViTH16Plus : public DINOTransformer
{
public:
    DINOv3ViTH16Plus()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv3Spec("DINOv3ViTH16Plus", 224, 1280, 32, 20, 6.0F, DINOMlpKind::SplitSwiGLU, 8);
    }

    static const char *key() noexcept
    {
        return "dinov3_vith16plus";
    }
};

class DINOv3ViT7B16 : public DINOTransformer
{
public:
    DINOv3ViT7B16()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv3Spec("DINOv3ViT7B16", 224, 4096, 40, 32, 3.0F, DINOMlpKind::SplitSwiGLU, 64);
    }

    static const char *key() noexcept
    {
        return "dinov3_vit7b16";
    }
};

/**
 * @brief 轻量别名类：只复用结构参数并绑定额外注册 key。
 */
#define INFERRT_DINO_ALIAS_CLASS(CLASS_NAME, BASE_CLASS, KEY_LITERAL) \
    class CLASS_NAME : public BASE_CLASS                              \
    {                                                                 \
    public:                                                           \
        static const char *key() noexcept                             \
        {                                                             \
            return KEY_LITERAL;                                       \
        }                                                             \
    }

INFERRT_DINO_ALIAS_CLASS(DINOv2ViTS14Reg4Alias, DINOv2ViTS14Reg, "dinov2_vits14_reg4");
INFERRT_DINO_ALIAS_CLASS(DINOv2ViTB14Reg4Alias, DINOv2ViTB14Reg, "dinov2_vitb14_reg4");
INFERRT_DINO_ALIAS_CLASS(DINOv2ViTL14Reg4Alias, DINOv2ViTL14Reg, "dinov2_vitl14_reg4");
INFERRT_DINO_ALIAS_CLASS(DINOv2ViTG14Reg4Alias, DINOv2ViTG14Reg, "dinov2_vitg14_reg4");

INFERRT_DINO_ALIAS_CLASS(TimmDINOv2ViTS14, DINOv2ViTS14, "vit_small_patch14_dinov2");
INFERRT_DINO_ALIAS_CLASS(TimmDINOv2ViTB14, DINOv2ViTB14, "vit_base_patch14_dinov2");
INFERRT_DINO_ALIAS_CLASS(TimmDINOv2ViTL14, DINOv2ViTL14, "vit_large_patch14_dinov2");
INFERRT_DINO_ALIAS_CLASS(TimmDINOv2ViTG14, DINOv2ViTG14, "vit_giant_patch14_dinov2");
INFERRT_DINO_ALIAS_CLASS(TimmDINOv2ViTS14Reg, DINOv2ViTS14Reg, "vit_small_patch14_reg4_dinov2");
INFERRT_DINO_ALIAS_CLASS(TimmDINOv2ViTB14Reg, DINOv2ViTB14Reg, "vit_base_patch14_reg4_dinov2");
INFERRT_DINO_ALIAS_CLASS(TimmDINOv2ViTL14Reg, DINOv2ViTL14Reg, "vit_large_patch14_reg4_dinov2");
INFERRT_DINO_ALIAS_CLASS(TimmDINOv2ViTG14Reg, DINOv2ViTG14Reg, "vit_giant_patch14_reg4_dinov2");

class TimmDINOv3ViTS16 : public DINOTransformer
{
public:
    TimmDINOv3ViTS16()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv3Spec("DINOv3ViTS16", 256, 384, 12, 6, 4.0F, DINOMlpKind::Mlp, 1);
    }

    static const char *key() noexcept
    {
        return "vit_small_patch16_dinov3";
    }
};

INFERRT_DINO_ALIAS_CLASS(TimmDINOv3ViTS16Qkvb, TimmDINOv3ViTS16, "vit_small_patch16_dinov3_qkvb");

class TimmDINOv3ViTS16Plus : public DINOTransformer
{
public:
    TimmDINOv3ViTS16Plus()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv3Spec("DINOv3ViTS16Plus", 256, 384, 12, 6, 6.0F, DINOMlpKind::SplitSwiGLU, 8);
    }

    static const char *key() noexcept
    {
        return "vit_small_plus_patch16_dinov3";
    }
};

INFERRT_DINO_ALIAS_CLASS(TimmDINOv3ViTS16PlusQkvb, TimmDINOv3ViTS16Plus, "vit_small_plus_patch16_dinov3_qkvb");

class TimmDINOv3ViTB16 : public DINOTransformer
{
public:
    TimmDINOv3ViTB16()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv3Spec("DINOv3ViTB16", 256, 768, 12, 12, 4.0F, DINOMlpKind::Mlp, 1);
    }

    static const char *key() noexcept
    {
        return "vit_base_patch16_dinov3";
    }
};

INFERRT_DINO_ALIAS_CLASS(TimmDINOv3ViTB16Qkvb, TimmDINOv3ViTB16, "vit_base_patch16_dinov3_qkvb");

class TimmDINOv3ViTL16 : public DINOTransformer
{
public:
    TimmDINOv3ViTL16()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv3Spec("DINOv3ViTL16", 256, 1024, 24, 16, 4.0F, DINOMlpKind::Mlp, 1);
    }

    static const char *key() noexcept
    {
        return "vit_large_patch16_dinov3";
    }
};

INFERRT_DINO_ALIAS_CLASS(TimmDINOv3ViTL16Qkvb, TimmDINOv3ViTL16, "vit_large_patch16_dinov3_qkvb");

class TimmDINOv3ViTH16Plus : public DINOTransformer
{
public:
    TimmDINOv3ViTH16Plus()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv3Spec("DINOv3ViTH16Plus", 256, 1280, 32, 20, 6.0F, DINOMlpKind::SplitSwiGLU, 8);
    }

    static const char *key() noexcept
    {
        return "vit_huge_plus_patch16_dinov3";
    }
};

INFERRT_DINO_ALIAS_CLASS(TimmDINOv3ViTH16PlusQkvb, TimmDINOv3ViTH16Plus, "vit_huge_plus_patch16_dinov3_qkvb");

class TimmDINOv3ViT7B16 : public DINOTransformer
{
public:
    TimmDINOv3ViT7B16()
        : DINOTransformer(patchTokenSpec())
    {
    }

    static DINOTransformerSpec patchTokenSpec()
    {
        return makeDINOv3Spec("DINOv3ViT7B16", 256, 4096, 40, 32, 3.0F, DINOMlpKind::SplitSwiGLU, 64);
    }

    static const char *key() noexcept
    {
        return "vit_7b_patch16_dinov3";
    }
};

} // namespace

void DINOTransformer::normalizeModelConfig(IModelConfig &config) const
{
    constexpr int kDefaultImageSize = 224;
    if (spec_.image_size == kDefaultImageSize || config.inputShapes().size() != 1)
    {
        return;
    }

    const auto &shape                   = config.inputShape();
    const bool  is_default_image_config = shape.rank() == 4 && shape[0] == 1 && shape[1] == 3
                                      && shape[2] == kDefaultImageSize && shape[3] == kDefaultImageSize;
    if (is_default_image_config)
    {
        config.setInputShape(irt::Shape{1, 3, spec_.image_size, spec_.image_size});
    }
}

void DINOTransformer::buildGraph(priv::GraphBuilder &graph, const WeightsMap &weights)
{
    DinoGraph(graph, weights, spec_, modelConfig()).build();
}

} // namespace irt::model

INFERRT_REGISTER_MODEL(DINOv2ViTS14)
INFERRT_REGISTER_MODEL(DINOv2ViTB14)
INFERRT_REGISTER_MODEL(DINOv2ViTL14)
INFERRT_REGISTER_MODEL(DINOv2ViTG14)
INFERRT_REGISTER_MODEL(DINOv2ViTS14Reg)
INFERRT_REGISTER_MODEL(DINOv2ViTB14Reg)
INFERRT_REGISTER_MODEL(DINOv2ViTL14Reg)
INFERRT_REGISTER_MODEL(DINOv2ViTG14Reg)
INFERRT_REGISTER_MODEL(DINOv2ViTS14Reg4Alias)
INFERRT_REGISTER_MODEL(DINOv2ViTB14Reg4Alias)
INFERRT_REGISTER_MODEL(DINOv2ViTL14Reg4Alias)
INFERRT_REGISTER_MODEL(DINOv2ViTG14Reg4Alias)
INFERRT_REGISTER_MODEL(TimmDINOv2ViTS14)
INFERRT_REGISTER_MODEL(TimmDINOv2ViTB14)
INFERRT_REGISTER_MODEL(TimmDINOv2ViTL14)
INFERRT_REGISTER_MODEL(TimmDINOv2ViTG14)
INFERRT_REGISTER_MODEL(TimmDINOv2ViTS14Reg)
INFERRT_REGISTER_MODEL(TimmDINOv2ViTB14Reg)
INFERRT_REGISTER_MODEL(TimmDINOv2ViTL14Reg)
INFERRT_REGISTER_MODEL(TimmDINOv2ViTG14Reg)
INFERRT_REGISTER_MODEL(DINOv3ViTS16)
INFERRT_REGISTER_MODEL(DINOv3ViTS16Plus)
INFERRT_REGISTER_MODEL(DINOv3ViTB16)
INFERRT_REGISTER_MODEL(DINOv3ViTL16)
INFERRT_REGISTER_MODEL(DINOv3ViTL16Plus)
INFERRT_REGISTER_MODEL(DINOv3ViTH16Plus)
INFERRT_REGISTER_MODEL(DINOv3ViT7B16)
INFERRT_REGISTER_MODEL(TimmDINOv3ViTS16)
INFERRT_REGISTER_MODEL(TimmDINOv3ViTS16Qkvb)
INFERRT_REGISTER_MODEL(TimmDINOv3ViTS16Plus)
INFERRT_REGISTER_MODEL(TimmDINOv3ViTS16PlusQkvb)
INFERRT_REGISTER_MODEL(TimmDINOv3ViTB16)
INFERRT_REGISTER_MODEL(TimmDINOv3ViTB16Qkvb)
INFERRT_REGISTER_MODEL(TimmDINOv3ViTL16)
INFERRT_REGISTER_MODEL(TimmDINOv3ViTL16Qkvb)
INFERRT_REGISTER_MODEL(TimmDINOv3ViTH16Plus)
INFERRT_REGISTER_MODEL(TimmDINOv3ViTH16PlusQkvb)
INFERRT_REGISTER_MODEL(TimmDINOv3ViT7B16)
