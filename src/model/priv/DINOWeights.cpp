#include "DINO.hpp"
#include "WeightLoader.hpp"

namespace irt::model
{
void DINOTransformer::normalizeWeights(priv::LoadedWeights &weights) const
{
    const auto &names = weights.tensors();
    if (spec_.version != DINOVersion::V3 || !names.contains("embeddings.cls_token"))
        return;

    auto rename = [&](const std::string &from, const std::string &to) { weights.add(to, weights.take(from)); };
    rename("embeddings.cls_token", "cls_token");
    rename("embeddings.register_tokens", "storage_tokens");
    rename("embeddings.patch_embeddings.weight", "patch_embed.proj.weight");
    rename("embeddings.patch_embeddings.bias", "patch_embed.proj.bias");
    const std::string layers = names.contains("layer.0.norm1.weight") ? "layer." : "model.layer.";
    for (int i = 0; i < spec_.depth; ++i)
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
        if (spec_.mlp_kind == DINOMlpKind::SplitSwiGLU)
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
        const size_t width = static_cast<size_t>(spec_.embed_dim);
        for (bool bias : {false, true})
        {
            const size_t part = bias ? width : width * width;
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
} // namespace irt::model
