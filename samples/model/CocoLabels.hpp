#pragma once

#include <SampleSupport.hpp>

#include <inferrt/model/Detector.hpp>

namespace irt::samples {
// COCO has 80 named categories but its official category IDs occupy 91 slots.
inline std::vector<std::string> readDetectionLabels(const std::filesystem::path &path, bool uses_coco_ids)
{
    return detectionLabels(readLabelNames(path), uses_coco_ids);
}
} // namespace irt::samples
