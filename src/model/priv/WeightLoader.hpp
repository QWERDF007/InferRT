#pragma once

#include "TRTUtils.hpp"

#include <filesystem>

namespace irt::model::priv {

// Owns the storage behind every TensorRT weight until engine compilation completes.
class INFERRT_MODEL_API LoadedWeights
{
public:
    void                     add(std::string name, std::vector<float> values);
    std::vector<float>       take(const std::string &name);
    [[nodiscard]] WeightsMap view() const &;
    WeightsMap               view() const               && = delete;

    [[nodiscard]] const auto &tensors() const
    {
        return tensors_;
    }

private:
    std::map<std::string, std::vector<float>> tensors_;
};

INFERRT_MODEL_API LoadedWeights loadWeightStore(const std::filesystem::path &path, const std::string &state_key = {});
INFERRT_MODEL_API void          writeWtsFile(const LoadedWeights &weights, const std::filesystem::path &path);

} // namespace irt::model::priv
