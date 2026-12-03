#pragma once

#include "ShapeTemplateMatcherEngine.hpp"

#include <filesystem>
#include <vector>

namespace irt::vision::detail {

void validateShapeTemplateConfig(const ShapeTemplateMatcherConfig &config, const ShapeTemplateMatcherKernel &kernel);

void saveShapeTemplateJson(const std::filesystem::path &template_file,
                            const ShapeTemplateMatcherConfig &config,
                            const std::vector<ShapeTemplateInfo> &templates);

void loadShapeTemplateJson(const std::filesystem::path &template_file,
                            ShapeTemplateMatcherConfig &config,
                            std::vector<ShapeTemplateInfo> &templates,
                            const ShapeTemplateMatcherKernel &kernel);

} // namespace irt::vision::detail
