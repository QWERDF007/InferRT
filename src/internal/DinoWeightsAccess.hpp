#pragma once

#include <inferrt/model/Export.h>

#include <filesystem>
#include <string>
#include <vector>

namespace irt::model::internal {

struct DinoV3LayerWeights
{
    std::vector<float> norm1_weight;
    std::vector<float> norm1_bias;
    std::vector<float> qkv_weight;
    std::vector<float> qkv_bias;
    std::vector<float> proj_weight;
    std::vector<float> proj_bias;
    std::vector<float> ls1_gamma;
    std::vector<float> norm2_weight;
    std::vector<float> norm2_bias;
    std::vector<float> fc1_weight;
    std::vector<float> fc1_bias;
    std::vector<float> fc2_weight;
    std::vector<float> fc2_bias;
    std::vector<float> ls2_gamma;
};

struct DinoV3Weights
{
    int                             embed_dim{0};
    int                             depth{0};
    int                             num_heads{0};
    int                             patch_size{16};
    int                             extra_tokens{4};
    float                           norm_epsilon{1e-5f};
    std::vector<float>              patch_weight;
    std::vector<float>              patch_bias;
    std::vector<float>              cls_token;
    std::vector<float>              register_tokens;
    std::vector<float>              norm_weight;
    std::vector<float>              norm_bias;
    std::vector<float>              rope_periods;
    std::vector<DinoV3LayerWeights> layers;
};

INFERRT_MODEL_API bool          isDinoV3PatchBackbone(const std::string &model_name) noexcept;
INFERRT_MODEL_API DinoV3Weights loadDinoV3Weights(const std::filesystem::path &weights_file,
                                                  const std::string           &model_name);
INFERRT_MODEL_API std::vector<float> makeDinoV3RopeTable(int grid_h, int grid_w, int head_dim,
                                                         const std::vector<float> &periods, bool make_sin);

} // namespace irt::model::internal
