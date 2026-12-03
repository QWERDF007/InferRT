#pragma once

#include "JsonHelpers.hpp"
#include <inferrt/features/RoiFeature.hpp>

#include <algorithm>
#include <filesystem>
#include <utility>
#include <string>
#include <vector>

namespace irt::samples {

struct LabelMeRoi
{
    features::RoiFeatureItem item;
    std::string label;
};

inline std::vector<LabelMeRoi> loadLabelMeRois(const std::filesystem::path &images_dir,
                                               const std::filesystem::path &annotations_dir, size_t limit)
{
    namespace fs = std::filesystem;
    std::vector<fs::path> annotations;
    for (const auto &file : fs::directory_iterator(annotations_dir))
        if (file.is_regular_file() && file.path().extension() == ".json") annotations.push_back(file.path());
    std::sort(annotations.begin(), annotations.end());

    std::vector<LabelMeRoi> result;
    for (const auto &annotation : annotations)
    {
        const auto doc = internal::json::parseJsonFile(annotation);
        if (!doc.IsObject() || !doc.HasMember("imagePath") || !doc["imagePath"].IsString()
            || !doc.HasMember("shapes") || !doc["shapes"].IsArray())
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected LabelMe imagePath and shapes in %s",
                            annotation.string().c_str());
        const auto image = fs::absolute(images_dir / fs::u8path(doc["imagePath"].GetString()).filename());
        for (const auto &shape : doc["shapes"].GetArray())
        {
            if (!shape.IsObject() || !shape.HasMember("points") || !shape["points"].IsArray()) continue;
            features::RoiFeatureItem item;
            item.roi_id = static_cast<int64_t>(result.size());
            item.image_path = image;
            for (const auto &point : shape["points"].GetArray())
            {
                if (!point.IsArray() || point.Size() < 2 || !point[0].IsNumber() || !point[1].IsNumber()) continue;
                const auto x = point[0].GetFloat();
                const auto y = point[1].GetFloat();
                if (item.polygon.empty()) item.roi = {x, y, x, y};
                else
                {
                    item.roi.x1 = std::min(item.roi.x1, x);
                    item.roi.y1 = std::min(item.roi.y1, y);
                    item.roi.x2 = std::max(item.roi.x2, x);
                    item.roi.y2 = std::max(item.roi.y2, y);
                }
                item.polygon.push_back({x, y});
            }
            if (item.roi.x1 >= item.roi.x2 || item.roi.y1 >= item.roi.y2) continue;
            if (item.polygon.size() == 2) item.polygon.clear(); // LabelMe rectangle: opposite corners.
            const auto label = shape.FindMember("label");
            result.push_back({std::move(item), label != shape.MemberEnd() && label->value.IsString()
                                                     ? label->value.GetString() : ""});
            if (limit && result.size() == limit) return result;
        }
    }
    if (result.empty()) throw Exception(Status::ERROR_INVALID_ARGUMENT, "No LabelMe ROIs in %s", annotations_dir.string().c_str());
    return result;
}

} // namespace irt::samples
