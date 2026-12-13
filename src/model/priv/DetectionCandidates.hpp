#pragma once

#include <inferrt/model/Detector.hpp>

namespace irt::model::priv {
// Keep the originating query or grid cell through clipping, ranking and suppression.
struct Candidate : Detection
{
    size_t index{};
    size_t branch{};
};

using Candidates = std::vector<Candidate>;

std::vector<Candidates> selectCandidates(std::span<const DetectionTensor> outputs, std::span<const cv::Size> sizes,
                                         const DetectionOptions &options, const DetectionTensor *masks);
} // namespace irt::model::priv
