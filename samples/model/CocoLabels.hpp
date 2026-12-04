#pragma once

#include <SampleSupport.hpp>

#include <algorithm>
#include <array>
#include <utility>

namespace irt::samples {
// COCO has 80 named categories but its official category IDs occupy 91 slots.
inline std::vector<std::string> readDetectionLabels(const std::filesystem::path &path, bool uses_coco_ids)
{
    auto names = readLabelNames(path);
    if (!uses_coco_ids || names.size() != 80)
        return names;
    constexpr std::array<int, 11> unused{0, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83};
    std::vector<std::string>      by_id(91);
    auto                          next = names.begin();
    for (int id = 0; id < 91; ++id)
    {
        by_id[id]
            = std::binary_search(unused.begin(), unused.end(), id) ? "class_" + std::to_string(id) : std::move(*next++);
    }
    return by_id;
}
} // namespace irt::samples
