#pragma once

#include <inferrt/model/IModel.hpp>

#include <filesystem>

namespace irt::model::internal {
enum class SAMStage
{
    Encoder,
    Decoder
};

INFERRT_MODEL_API std::unique_ptr<IModel> buildSAMStage(const std::filesystem::path &weights,
                                                        const std::string &model_name, ModelRuntime runtime,
                                                        ModelPrecision precision, SAMStage stage);
} // namespace irt::model::internal
