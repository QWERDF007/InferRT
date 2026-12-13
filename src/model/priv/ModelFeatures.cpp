#include "DINO.hpp"

namespace irt::model {

std::vector<std::string> DINOTransformer::commonFeatures(const DINOTransformerSpec &spec)
{
    std::vector<std::string> features{"x_norm_clstoken"};
    if (spec.extra_tokens > 0)
        features.emplace_back(spec.version == DINOVersion::V2 ? "x_norm_regtokens" : "x_storage_tokens");
    features.emplace_back("x_norm_patchtokens");
    features.emplace_back("x_prenorm");
    features.insert(features.end(), {"input", "patch_embed", "tokens", "norm", "cls", "pre_logits"});
    if (spec.extra_tokens > 0)
        features.emplace_back("extra_tokens");
    for (int i = 0; i < spec.depth; ++i)
    {
        features.emplace_back("block" + std::to_string(i));
        features.emplace_back("blocks." + std::to_string(i));
    }
    return features;
}

} // namespace irt::model
