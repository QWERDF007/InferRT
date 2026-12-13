#include "priv/DetectionCandidates.hpp"

#include <inferrt/core/Exception.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace irt {
namespace {
using model::priv::Candidates;

void require(bool valid, const char *message)
{
    if (!valid)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, message);
}

float sigmoid(float value)
{
    const float z = std::exp(-std::abs(value));
    return value >= 0 ? 1 / (1 + z) : z / (1 + z);
}

bool overlaps(const Detection &a, const Detection &b, float threshold)
{
    const float w    = std::max(0.f, std::min(a.x2, b.x2) - std::max(a.x1, b.x1));
    const float h    = std::max(0.f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));
    const float area = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - w * h;
    return area > 0 && w * h / area > threshold;
}

Candidates suppress(Candidates candidates, const DetectionOptions &o)
{
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const auto &a, const auto &b) { return a.score > b.score; });
    Candidates kept;
    for (auto &box : candidates)
    {
        if (std::any_of(kept.begin(), kept.end(), [&](const auto &other)
                        { return box.class_id == other.class_id && overlaps(box, other, o.nms_threshold); }))
            continue;
        box.label = size_t(box.class_id) < o.labels.size() && !o.labels[box.class_id].empty()
                      ? o.labels[box.class_id]
                      : "class_" + std::to_string(box.class_id);
        kept.push_back(std::move(box));
        if (kept.size() == size_t(o.max_detections))
            break;
    }
    return kept;
}

void append(Candidates &out, cv::Size size, float x1, float y1, float x2, float y2, float score, int cls,
            size_t index = 0, size_t branch = 0)
{
    require(std::isfinite(x1) && std::isfinite(x2) && std::isfinite(y1) && std::isfinite(y2),
            "Nonfinite detection coordinates");
    const float right = float(size.width - 1), bottom = float(size.height - 1);
    x1 = std::clamp(x1, 0.f, right);
    x2 = std::clamp(x2, 0.f, right);
    y1 = std::clamp(y1, 0.f, bottom);
    y2 = std::clamp(y2, 0.f, bottom);
    if (x2 > x1 && y2 > y1)
        out.push_back({
            {x1, y1, x2, y2, score, cls},
            index,
            branch
        });
}

const DetectionTensor &named(std::span<const DetectionTensor> outputs, const std::string &name)
{
    auto it = std::find_if(outputs.begin(), outputs.end(), [&](const auto &t) { return t.name == name; });
    if (it == outputs.end())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Missing detector output: %s", name.c_str());
    return *it;
}

void decodeRF(std::span<const DetectionTensor> outputs, std::span<const cv::Size> sizes, const DetectionOptions &o,
              std::vector<Candidates> &result, const DetectionTensor *masks)
{
    const auto &boxes = named(outputs, "dets"), &logits = named(outputs, "labels");
    require(
        boxes.shape.rank() == 3 && logits.shape.rank() == 3 && boxes.shape[2] == 4 && boxes.shape[1] == logits.shape[1],
        "Expected RF-DETR dets [B,Q,4] and labels [B,Q,C]");
    const size_t queries = boxes.shape[1], classes = logits.shape[2];
    if (masks)
        require(masks->shape[1] == boxes.shape[1], "Expected masks [B,Q,H,W]");
    for (size_t b = 0; b < sizes.size(); ++b)
        for (size_t q = b * queries; q < (b + 1) * queries; ++q)
        {
            const float  cx = boxes.values[4 * q] * sizes[b].width, cy = boxes.values[4 * q + 1] * sizes[b].height;
            const float  w = boxes.values[4 * q + 2] * sizes[b].width, h = boxes.values[4 * q + 3] * sizes[b].height;
            const auto   row   = logits.values.subspan(q * classes, classes);
            const size_t first = masks ? size_t(std::max_element(row.begin(), row.end()) - row.begin()) : 0;
            const size_t end   = masks ? first + 1 : classes;
            for (size_t c = first; c < end; ++c)
            {
                const float score = sigmoid(row[c]);
                if (score >= o.min_score)
                    append(result[b], sizes[b], cx - .5f * w, cy - .5f * h, cx + .5f * w, cy + .5f * h, score, int(c),
                           q % queries);
            }
        }
}

void decodeYolo(std::span<const DetectionTensor> outputs, std::span<const cv::Size> sizes, const DetectionOptions &o,
                std::vector<Candidates> &result, int mask_channels)
{
    const auto spec   = detectionPreprocess(o.input_size, false);
    const bool flat   = outputs.size() == 1;
    const bool legacy = outputs.front().shape.rank() == 4;
    require(!legacy || !mask_channels, "Expected YOLO segmentation heads [B,4+C+M,N]");
    require(!flat || !legacy, "Expected YOLO output0 [B,4+C,N]");
    require(flat || (o.input_size.width % 32 == 0 && o.input_size.height % 32 == 0),
            "Native YOLO input dimensions must be multiples of 32");
    int classes = o.classes;
    if (flat && !classes)
        classes = o.labels.empty() ? 80 : int(o.labels.size());
    for (size_t branch = 0; branch < outputs.size(); ++branch)
    {
        const auto &t = named(outputs, "output" + std::to_string(branch));
        const auto &s = t.shape;
        require(s.rank() == (legacy ? 4 : 3), "Mixed YOLO output layouts");
        const int channels = int(s[1]);
        require(channels > 4LL + mask_channels, "Missing YOLO class channels");
        if (!classes)
            classes = legacy ? channels / 3 - 5 : channels - 4 - mask_channels;
        require(classes > 0 && channels == (legacy ? 3LL * (classes + 5LL) : classes + 4LL + mask_channels),
                "Unexpected YOLO class channels");
        const int    stride = 8 << branch;
        const int    w = o.input_size.width / stride, h = o.input_size.height / stride;
        const size_t grid = flat ? size_t(s[2]) : size_t(w) * h;
        require(flat || (legacy ? s[2] == h && s[3] == w : size_t(s[2]) == grid), "Unexpected YOLO output grid");
        if (legacy)
            for (float v : o.anchors[branch]) require(v > 0 && std::isfinite(v), "Invalid YOLO anchor");
        for (size_t b = 0; b < sizes.size(); ++b)
        {
            const auto g = resolvePreprocessGeometry(spec, sizes[b].width, sizes[b].height);
            auto       x = [&](float v)
            {
                return (v - g.pad_left) / g.scale;
            };
            auto y = [&](float v)
            {
                return (v - g.pad_top) / g.scale;
            };
            for (int a = 0; a < (legacy ? 3 : 1); ++a)
            {
                const auto *base = t.values.data() + (b * channels + size_t(a) * (size_t(classes) + 5)) * grid;
                for (size_t i = 0; i < grid; ++i)
                {
                    auto at = [&](int channel)
                    {
                        return base[channel * grid + i];
                    };
                    const float objectness = legacy ? sigmoid(at(4)) : 1.f;
                    if (objectness < o.min_score)
                        continue;
                    float best = -std::numeric_limits<float>::infinity();
                    int   cls  = 0;
                    for (int c = 0; c < classes; ++c)
                    {
                        const float raw = at((legacy ? 5 : 4) + c);
                        if (flat)
                            require(raw >= 0 && raw <= 1, "Expected YOLO class probabilities");
                        if (raw > best)
                        {
                            best = raw;
                            cls  = c;
                        }
                    }
                    const float score = objectness * (flat ? best : sigmoid(best));
                    if (score < o.min_score)
                        continue;
                    if (!flat && !legacy)
                    {
                        const float ax = float(i % w) + .5f, ay = float(i / w) + .5f;
                        append(result[b], sizes[b], x((ax - at(0)) * stride), y((ay - at(1)) * stride),
                               x((ax + at(2)) * stride), y((ay + at(3)) * stride), score, cls, i, branch);
                        continue;
                    }
                    float cx = at(0), cy = at(1), bw = at(2), bh = at(3);
                    if (legacy)
                    {
                        cx = (float(i % w) - .5f + 2 * sigmoid(cx)) * stride;
                        cy = (float(i / w) - .5f + 2 * sigmoid(cy)) * stride;
                        bw = std::pow(2 * sigmoid(bw), 2.f) * o.anchors[branch][2 * a];
                        bh = std::pow(2 * sigmoid(bh), 2.f) * o.anchors[branch][2 * a + 1];
                    }
                    append(result[b], sizes[b], x(cx - .5f * bw), y(cy - .5f * bh), x(cx + .5f * bw), y(cy + .5f * bh),
                           score, cls, i, branch);
                }
            }
        }
    }
}
} // namespace

std::vector<std::string> detectionLabels(std::vector<std::string> names, bool uses_coco_ids)
{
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

PreprocessSpec detectionPreprocess(cv::Size size, bool rf_detr)
{
    require(!size.empty(), "Expected positive detector input dimensions");
    PreprocessSpec spec;
    spec.input_width  = size.width;
    spec.input_height = size.height;
    if (!rf_detr)
    {
        spec.padding_mode = PaddingMode::Letterbox;
        spec.mean         = {0, 0, 0};
        spec.stddev       = {1, 1, 1};
        spec.pad_value    = 114;
    }
    spec.validate();
    return spec;
}

std::vector<model::priv::Candidates> model::priv::selectCandidates(std::span<const DetectionTensor> outputs,
                                                                   std::span<const cv::Size>        sizes,
                                                                   const DetectionOptions          &o,
                                                                   const DetectionTensor           *masks)
{
    require(
        o.min_score >= 0 && o.min_score <= 1 && o.nms_threshold >= 0 && o.nms_threshold <= 1 && o.max_detections > 0,
        "Invalid detection limits");
    require(!sizes.empty(), "Expected image sizes");
    for (auto size : sizes) require(!size.empty(), "Invalid image size");
    auto validateTensor = [&](const DetectionTensor &tensor)
    {
        const auto &s = tensor.shape;
        require(s.rank() >= 1 && s[0] == int64_t(sizes.size()), "Detection batch size mismatch");
        for (size_t i = 0; i < s.rank(); ++i)
            require(s[i] > 0 && s[i] <= std::numeric_limits<int>::max(), "Invalid detection dimension");
        require(s.elementCount() == tensor.values.size(), "Detection payload length mismatch");
        require(std::all_of(tensor.values.begin(), tensor.values.end(), [](float x) { return std::isfinite(x); }),
                "Nonfinite detector output");
    };
    for (const auto &tensor : outputs) validateTensor(tensor);
    if (masks)
    {
        validateTensor(*masks);
        require(masks->shape.rank() == 4, "Expected masks or prototypes [B,M,H,W]");
    }
    std::vector<Candidates> result(sizes.size());
    require(outputs.size() >= 1 && outputs.size() <= 3 && o.classes >= 0, "Invalid detector output contract");
    if (outputs.size() == 2)
        decodeRF(outputs, sizes, o, result, masks);
    else
        decodeYolo(outputs, sizes, o, result, masks ? int(masks->shape[1]) : 0);
    if (outputs.size() == 2 && named(outputs, "labels").shape[2] == 91 && o.labels.size() == 80)
    {
        auto expanded   = o;
        expanded.labels = detectionLabels(o.labels, true);
        for (auto &row : result) row = suppress(std::move(row), expanded);
    }
    else
        for (auto &row : result) row = suppress(std::move(row), o);
    return result;
}

std::vector<Detections> decodeDetections(std::span<const DetectionTensor> outputs, std::span<const cv::Size> sizes,
                                         const DetectionOptions &o)
{
    auto                    candidates = model::priv::selectCandidates(outputs, sizes, o, nullptr);
    std::vector<Detections> result(sizes.size());
    for (size_t i = 0; i < sizes.size(); ++i)
    {
        result[i].reserve(candidates[i].size());
        for (auto &box : candidates[i]) result[i].push_back(std::move(box));
    }
    return result;
}
} // namespace irt
