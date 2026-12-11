#include "DINO.hpp"
#include "DinoWeightsAccess.hpp"
#include "WeightLoader.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/core/Tensor.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace irt::model
{
namespace {

constexpr float kPi = 3.14159265358979323846F;

struct DinoV3PatchLayout
{
    int embed_dim;
    int depth;
    int num_heads;
};

std::string normalizeKey(const std::string &name)
{
    const auto first = name.find_first_not_of(" \t\n\r");
    if (first == std::string::npos)
        return "";
    const auto  last    = name.find_last_not_of(" \t\n\r");
    std::string trimmed = name.substr(first, last - first + 1);
    std::transform(trimmed.begin(), trimmed.end(), trimmed.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return trimmed;
}

std::optional<DinoV3PatchLayout> findDinoV3PatchLayout(const std::string &model_name) noexcept
{
    const auto key = normalizeKey(model_name);
    if (key == "dinov3_vits16" || key == "vit_small_patch16_dinov3" || key == "vit_small_patch16_dinov3_qkvb")
        return DinoV3PatchLayout{384, 12, 6};
    if (key == "dinov3_vitb16" || key == "vit_base_patch16_dinov3" || key == "vit_base_patch16_dinov3_qkvb")
        return DinoV3PatchLayout{768, 12, 12};
    return std::nullopt;
}

void normalizeDinoWeightsMap(priv::LoadedWeights &weights, int embed_dim, int depth, DINOVersion version,
                             DINOMlpKind mlp_kind)
{
    const auto &names = weights.tensors();
    if (version != DINOVersion::V3 || !names.contains("embeddings.cls_token"))
        return;

    auto rename = [&](const std::string &from, const std::string &to) { weights.add(to, weights.take(from)); };
    rename("embeddings.cls_token", "cls_token");
    rename("embeddings.register_tokens", "storage_tokens");
    rename("embeddings.patch_embeddings.weight", "patch_embed.proj.weight");
    rename("embeddings.patch_embeddings.bias", "patch_embed.proj.bias");
    const std::string layers = names.contains("layer.0.norm1.weight") ? "layer." : "model.layer.";
    for (int i = 0; i < depth; ++i)
    {
        auto src = layers + std::to_string(i) + ".", dst = "blocks." + std::to_string(i) + ".";
        auto linear = [&](const char *from, const char *to) {
            for (auto suffix : {".weight", ".bias"})
                rename(src + from + suffix, dst + to + suffix);
        };
        linear("norm1", "norm1");
        linear("norm2", "norm2");
        linear("attention.o_proj", "attn.proj");
        rename(src + "layer_scale1.lambda1", dst + "ls1.gamma");
        rename(src + "layer_scale2.lambda1", dst + "ls2.gamma");
        if (mlp_kind == DINOMlpKind::SplitSwiGLU)
        {
            linear("mlp.gate_proj", "mlp.w1");
            linear("mlp.up_proj", "mlp.w2");
            linear("mlp.down_proj", "mlp.w3");
        }
        else
        {
            linear("mlp.up_proj", "mlp.fc1");
            linear("mlp.down_proj", "mlp.fc2");
        }
        const size_t width = static_cast<size_t>(embed_dim);
        for (bool bias : {false, true})
        {
            const size_t       part = bias ? width : width * width;
            std::vector<float> packed;
            packed.reserve(3 * part);
            bool present = false;
            for (auto proj : {"q_proj", "k_proj", "v_proj"})
            {
                auto key = src + "attention." + proj + (bias ? ".bias" : ".weight");
                if (bias && !names.contains(key))
                    packed.resize(packed.size() + part, 0.f);
                else
                {
                    auto values = weights.take(key);
                    if (values.size() != part)
                        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Unexpected DINO projection size: %s",
                                        key.c_str());
                    packed.insert(packed.end(), values.begin(), values.end());
                    present = true;
                }
            }
            if (present)
                weights.add(dst + (bias ? "attn.qkv.bias" : "attn.qkv.weight"), std::move(packed));
        }
    }
}

std::vector<float> takeExact(priv::LoadedWeights &weights, const std::string &key, size_t expected)
{
    auto v = weights.take(key);
    if (v.size() != expected)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Unexpected DINO weight size for %s: got %zu, expected %zu",
                        key.c_str(), v.size(), expected);
    return v;
}

std::vector<float> takeOptional(priv::LoadedWeights &weights, const std::string &key, size_t expected, float fill)
{
    if (!weights.tensors().contains(key))
        return std::vector<float>(expected, fill);
    return takeExact(weights, key, expected);
}

std::vector<float> takeAnyExact(priv::LoadedWeights &weights, const std::vector<std::string> &keys, size_t expected)
{
    for (const auto &k : keys)
    {
        if (weights.tensors().contains(k))
            return takeExact(weights, k, expected);
    }
    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Missing DINO weight: %s", keys.front().c_str());
}

} // namespace

void DINOTransformer::normalizeWeights(priv::LoadedWeights &weights) const
{
    normalizeDinoWeightsMap(weights, spec_.embed_dim, spec_.depth, spec_.version, spec_.mlp_kind);
}

namespace internal {

bool isDinoV3PatchBackbone(const std::string &model_name) noexcept
{
    return findDinoV3PatchLayout(model_name).has_value();
}

DinoV3Weights loadDinoV3Weights(const std::filesystem::path &weights_file, const std::string &model_name)
{
    const auto layout = findDinoV3PatchLayout(model_name);
    if (!layout)
        throw Exception(Status::ERROR_NOT_IMPLEMENTED,
                        "Fast DINOv3 patch path requires dinov3_vits16 or dinov3_vitb16, got: %s",
                        model_name.c_str());

    auto weights = priv::loadWeightStore(weights_file);
    normalizeDinoWeightsMap(weights, layout->embed_dim, layout->depth, DINOVersion::V3, DINOMlpKind::Mlp);

    const size_t  d = static_cast<size_t>(layout->embed_dim);
    DinoV3Weights out;
    out.embed_dim       = layout->embed_dim;
    out.depth           = layout->depth;
    out.num_heads       = layout->num_heads;
    out.patch_size      = 16;
    out.extra_tokens    = 4;
    out.norm_epsilon    = 1e-5f;
    out.patch_weight    = takeExact(weights, "patch_embed.proj.weight", d * 3 * 16 * 16);
    out.patch_bias      = takeExact(weights, "patch_embed.proj.bias", d);
    out.cls_token       = takeExact(weights, "cls_token", d);
    out.register_tokens = takeAnyExact(weights, {"register_tokens", "reg_token", "storage_tokens"}, 4 * d);
    out.norm_weight     = takeExact(weights, "norm.weight", d);
    out.norm_bias       = takeExact(weights, "norm.bias", d);

    const size_t head_dim     = d / static_cast<size_t>(out.num_heads);
    const size_t period_count = head_dim / 4;
    if (weights.tensors().contains("rope_embed.periods"))
    {
        out.rope_periods = takeExact(weights, "rope_embed.periods", period_count);
    }
    else
    {
        out.rope_periods.resize(period_count);
        for (size_t i = 0; i < period_count; ++i)
        {
            out.rope_periods[i] = std::pow(100.0F, 2.0F * static_cast<float>(i) / static_cast<float>(head_dim / 2));
        }
    }

    out.layers.resize(static_cast<size_t>(out.depth));
    for (int i = 0; i < out.depth; ++i)
    {
        const auto         prefix = "blocks." + std::to_string(i) + ".";
        DinoV3LayerWeights &layer = out.layers[static_cast<size_t>(i)];
        layer.norm1_weight        = takeExact(weights, prefix + "norm1.weight", d);
        layer.norm1_bias          = takeExact(weights, prefix + "norm1.bias", d);
        layer.qkv_weight          = takeExact(weights, prefix + "attn.qkv.weight", 3 * d * d);

        const auto qkv_bias_key = prefix + "attn.qkv.bias";
        if (weights.tensors().contains(qkv_bias_key))
        {
            layer.qkv_bias = takeExact(weights, qkv_bias_key, 3 * d);
            if (weights.tensors().contains(prefix + "attn.qkv.bias_mask"))
                std::fill(layer.qkv_bias.begin() + d, layer.qkv_bias.begin() + 2 * d, 0.0f);
        }
        else if (weights.tensors().contains(prefix + "attn.q_bias")
                 || weights.tensors().contains(prefix + "attn.v_bias"))
        {
            layer.qkv_bias.assign(3 * d, 0.0f);
            auto qb = takeOptional(weights, prefix + "attn.q_bias", d, 0.0f);
            auto vb = takeOptional(weights, prefix + "attn.v_bias", d, 0.0f);
            std::copy_n(qb.data(), d, layer.qkv_bias.data());
            std::copy_n(vb.data(), d, layer.qkv_bias.data() + 2 * d);
        }
        else
        {
            layer.qkv_bias.assign(3 * d, 0.0f);
        }

        layer.proj_weight = takeExact(weights, prefix + "attn.proj.weight", d * d);
        layer.proj_bias   = takeOptional(weights, prefix + "attn.proj.bias", d, 0.0f);
        layer.ls1_gamma   = weights.tensors().contains(prefix + "ls1.gamma")
                              ? takeExact(weights, prefix + "ls1.gamma", d)
                              : takeOptional(weights, prefix + "gamma_1", d, 1.0f);
        layer.norm2_weight = takeExact(weights, prefix + "norm2.weight", d);
        layer.norm2_bias   = takeExact(weights, prefix + "norm2.bias", d);
        layer.fc1_weight   = takeExact(weights, prefix + "mlp.fc1.weight", 4 * d * d);
        layer.fc1_bias     = takeOptional(weights, prefix + "mlp.fc1.bias", 4 * d, 0.0f);
        layer.fc2_weight   = takeExact(weights, prefix + "mlp.fc2.weight", d * 4 * d);
        layer.fc2_bias     = takeOptional(weights, prefix + "mlp.fc2.bias", d, 0.0f);
        layer.ls2_gamma    = weights.tensors().contains(prefix + "ls2.gamma")
                               ? takeExact(weights, prefix + "ls2.gamma", d)
                               : takeOptional(weights, prefix + "gamma_2", d, 1.0f);
    }

    return out;
}

std::vector<float> makeDinoV3RopeTable(int grid_h, int grid_w, int head_dim, const std::vector<float> &periods,
                                       bool make_sin)
{
    const size_t num_patches = irt::checkedSizeMul(static_cast<size_t>(grid_h), static_cast<size_t>(grid_w),
                                                   "DINO RoPE patches");
    const size_t table_size
        = irt::checkedSizeProduct({num_patches, static_cast<size_t>(head_dim)}, "DINO RoPE table");
    std::vector<float> table(table_size);
    size_t             offset = 0;

    for (int y = 0; y < grid_h; ++y)
    {
        const float coord_h = 2.0F * ((static_cast<float>(y) + 0.5F) / static_cast<float>(grid_h)) - 1.0F;
        for (int x = 0; x < grid_w; ++x)
        {
            const float        coord_w = 2.0F * ((static_cast<float>(x) + 0.5F) / static_cast<float>(grid_w)) - 1.0F;
            std::vector<float> half_angles;
            half_angles.reserve(static_cast<size_t>(head_dim / 2));
            for (const float period : periods) half_angles.push_back(2.0F * kPi * coord_h / period);
            for (const float period : periods) half_angles.push_back(2.0F * kPi * coord_w / period);
            for (int repeat = 0; repeat < 2; ++repeat)
            {
                (void)repeat;
                for (const float angle : half_angles)
                    table[offset++] = make_sin ? std::sin(angle) : std::cos(angle);
            }
        }
    }
    return table;
}

} // namespace internal
} // namespace irt::model
