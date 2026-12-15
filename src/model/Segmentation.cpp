#include "priv/DetectionCandidates.hpp"

#include <inferrt/model/InstanceSegmenter.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <climits>
#include <cmath>

namespace irt {
namespace {
using model::priv::Candidate;

cv::Mat rfMask(const DetectionTensor &masks, size_t b, const Candidate &box, cv::Size size, float threshold)
{
    const int   h = int(masks.shape[2]), w = int(masks.shape[3]);
    const auto *data = masks.values.data() + (b * masks.shape[1] + box.index) * h * w;
    cv::Mat     logits;
    cv::resize(cv::Mat(h, w, CV_32F, const_cast<float *>(data)), logits, size);
    return logits > threshold;
}

cv::Mat yoloMask(const DetectionTensor &proto, const DetectionTensor &head, size_t b, const Candidate &box,
                 cv::Size size, const PreprocessGeometry &g, cv::Size network, float threshold)
{
    const int channels = int(proto.shape[1]), h = int(proto.shape[2]), w = int(proto.shape[3]);
    if (h > INT_MAX / w)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Prototype grid is too large");
    const auto   *planes = proto.values.data() + b * channels * h * w;
    const cv::Mat basis(channels, h * w, CV_32F, const_cast<float *>(planes));
    const size_t  rows = head.shape[1], grid = head.shape[2];
    cv::Mat       weights(1, channels, CV_32F);
    for (int c = 0; c < channels; ++c)
        weights.at<float>(0, c) = head.values[((b + 1) * rows - channels + c) * grid + box.index];

    cv::Mat low = weights * basis;
    if (!cv::checkRange(low))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Nonfinite mask logits");
    cv::Mat padded, logits;
    cv::resize(low.reshape(1, h), padded, network);
    cv::resize(padded(cv::Rect(g.pad_left, g.pad_top, g.resized_width, g.resized_height)), logits, size);

    // Crop after thresholding so negative thresholds never turn the background on.
    const auto end = box.box.br();
    const int  x0  = std::clamp(cvFloor(box.box.x), 0, size.width);
    const int  y0  = std::clamp(cvFloor(box.box.y), 0, size.height);
    const int  x1  = std::clamp(cvCeil(end.x), x0, size.width);
    const int  y1  = std::clamp(cvCeil(end.y), y0, size.height);
    const cv::Rect roi(cv::Point(x0, y0), cv::Point(x1, y1));
    cv::Mat        mask = cv::Mat::zeros(size, CV_8U);
    if (!roi.empty())
        cv::compare(logits(roi), threshold, mask(roi), cv::CMP_GT);
    return mask;
}
} // namespace

std::vector<Instances> decodeInstances(std::span<const DetectionTensor> outputs, std::span<const cv::Size> sizes,
                                       const DetectionOptions &options, float mask_threshold)
{
    if (!std::isfinite(mask_threshold))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid mask threshold");
    if (outputs.size() < 2 || outputs.size() > 4)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected segmentation outputs");
    const bool  rf   = outputs.size() == 3;
    const char *name = rf ? "masks" : outputs.size() == 2 ? "output1" : "proto";
    const auto  mask = std::find_if(outputs.begin(), outputs.end(), [&](const auto &t) { return t.name == name; });
    if (mask == outputs.end())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Missing segmentation output: %s", name);

    std::vector<DetectionTensor> heads;
    for (const auto &t : outputs)
        if (&t != &*mask)
            heads.push_back(t);
    if (!rf)
        std::sort(heads.begin(), heads.end(), [](const auto &a, const auto &b) { return a.name < b.name; });
    auto                   selected = model::priv::selectCandidates(heads, sizes, options, &*mask);
    std::vector<Instances> result(sizes.size());
    for (size_t b = 0; b < sizes.size(); ++b)
    {
        PreprocessGeometry geometry;
        if (!rf)
            geometry = resolvePreprocessGeometry(detectionPreprocess(options.input_size, false), sizes[b].width,
                                                 sizes[b].height);
        for (auto &box : selected[b])
        {
            auto pixels = rf ? rfMask(*mask, b, box, sizes[b], mask_threshold)
                             : yoloMask(*mask, heads[box.branch], b, box, sizes[b], geometry, options.input_size,
                                        mask_threshold);
            result[b].push_back({std::move(box), std::move(pixels)});
        }
    }
    return result;
}
} // namespace irt
