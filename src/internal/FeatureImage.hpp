#pragma once

#include "Fnv1a.hpp"
#include <inferrt/core/PreprocessSpec.hpp>
#include <inferrt/core/Exception.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <fstream>
#include <vector>

namespace irt::internal {
// Hash the exact encoded bytes passed to OpenCV, even if a writer restores the path before publication.
inline cv::Mat decodeFile(const std::filesystem::path &path, int flags, std::string_view expected = {})
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size <= 0 || size > INT_MAX)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid encoded image size");
    std::vector<unsigned char> bytes(static_cast<size_t>(size));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char *>(bytes.data()), bytes.size()))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot read encoded image");
    if (!expected.empty())
    {
        Fnv1a64 digest;
        digest.update({reinterpret_cast<const char *>(bytes.data()), bytes.size()});
        if (std::to_string(digest.value()) != expected)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Image content changed during extraction");
    }
    return cv::imdecode(bytes, flags);
}

inline cv::Mat loadImageForPreprocess(const std::filesystem::path &path, const PreprocessSpec &spec, std::string_view expected = {})
{
    int flags = cv::IMREAD_COLOR;
    switch (spec.src_color)
    {
    case irt::ColorFormat::GRAY:
        flags = cv::IMREAD_GRAYSCALE;
        break;
    case irt::ColorFormat::BGRA:
    case irt::ColorFormat::RGBA:
        flags = cv::IMREAD_UNCHANGED;
        break;
    case irt::ColorFormat::BGR:
    case irt::ColorFormat::RGB:
        flags = cv::IMREAD_COLOR;
        break;
    }

    cv::Mat image = decodeFile(path, flags, expected);
    if (image.empty())
    {
        return image;
    }

    // OpenCV decodes colour images as BGR/BGRA.  Convert the decoded storage
    // to the declared source order before the shared preprocessing routine.
    if (spec.src_color == irt::ColorFormat::RGB && image.channels() == 3)
    {
        cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
    }
    else if (spec.src_color == irt::ColorFormat::RGBA && image.channels() == 4)
    {
        cv::cvtColor(image, image, cv::COLOR_BGRA2RGBA);
    }
    return image;
}
} // namespace irt::internal
