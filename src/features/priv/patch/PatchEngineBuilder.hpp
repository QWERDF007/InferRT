#pragma once

#include "DinoWeightsAccess.hpp"
#include "Fp8Block.cuh"
#include "HalfEncoder.cuh"

#include <inferrt/features/RoiPatchLibrary.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace irt::features::patch {

struct Fp8CalibrationData
{
    std::array<float, 48> peaks{};
};

struct Fp8LocalWeights
{
    int                             dim{0};
    float                           patch_scale{0.0f};
    float                           norm_epsilon{1e-5f};
    std::vector<uint8_t>            patch_w;
    std::vector<uint16_t>           patch_b;
    std::vector<uint16_t>           special;
    std::vector<float>              norm;
    std::vector<uint16_t>           rope_cos;
    std::vector<uint16_t>           rope_sin;
    std::array<Fp8BlockParams, 12>  params{};
    std::array<std::vector<uint8_t>, 12> layer_w{};
    std::array<std::vector<float>, 12>   layer_v{};
};

HalfEncoderWeights packHalfEncoderWeights(const irt::model::internal::DinoV3Weights &w, int fixed_grid = 0);

Fp8LocalWeights packFp8LocalWeights(const irt::model::internal::DinoV3Weights &w, const Fp8CalibrationData &cal);

std::vector<char> buildFp16PackedEngine(const irt::model::internal::DinoV3Weights &w, int side, int max_batch,
                                        int device);

std::vector<char> buildFp8FusedEngine(const irt::model::internal::DinoV3Weights &w, const Fp8CalibrationData &cal,
                                      int side, int max_batch, int device);

std::vector<char> buildStandardEngine(const std::filesystem::path &weights_file, const RoiPatchConfig &config,
                                      int device);

} // namespace irt::features::patch
