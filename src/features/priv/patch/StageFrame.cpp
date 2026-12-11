#include "StageFrame.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/features/RoiFeature.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>

namespace irt::features::patch {
namespace {

// The last source column has no right neighbor; replicate it without a two-byte overread.
void packRow(uint8_t *dst, const uint8_t *a, const uint8_t *b, const int *xs, int begin, int interior, int end,
             int last)
{
    static const bool avx2 = cv::checkHardwareSupport(CV_CPU_AVX2);
    if (avx2)
        begin = gatherPairsAvx2(dst, a, b, xs, begin, interior, last);
    for (int x = begin; x < interior; ++x)
    {
        std::memcpy(dst + 4 * x, a + xs[x], 2);
        std::memcpy(dst + 4 * x + 2, b + xs[x], 2);
    }
    if (interior < end)
    {
        const uint32_t v = unsigned(a[last]) * 257u + unsigned(b[last]) * 0x01010000u;
        for (int x = interior; x < end; ++x) std::memcpy(dst + 4 * x, &v, 4);
    }
}

uint8_t *stageSquareMono(const cv::Mat &im, std::vector<Meta> &ms, int dw, int dh, PatchPinnedBuffer &upload,
                         PatchDeviceBuffer &src, cudaStream_t stream)
{
    const size_t head  = ms.size() * sizeof(Meta);
    size_t       bytes = 0;
    for (auto &m : ms)
    {
        m.srcX          = std::clamp(int(std::ceil(m.padX - 0.5f)), 0, dw);
        m.srcY          = std::clamp(int(std::ceil(m.padY - 0.5f)), 0, dh);
        const int right = std::clamp(int(std::ceil(dw - m.padX - 0.5f)), m.srcX, dw);
        const int end   = std::clamp(int(std::ceil(dh - m.padY - 0.5f)), m.srcY, dh);
        m.srcOffset     = bytes;
        m.srcPitch      = -(right - m.srcX + 1);
        bytes += 4 * size_t(right - m.srcX) * (end - m.srcY);
    }
    auto *host = upload.reserve(head + bytes);
    cv::parallel_for_(
        cv::Range(0, int(ms.size())),
        [&](const cv::Range &r)
        {
            std::vector<int> xs(dw);
            for (int k = r.start; k < r.end; ++k)
            {
                auto     &m     = ms[k];
                const int left  = m.srcX;
                const int right = left - m.srcPitch - 1;
                if (left == right)
                    continue;
                for (int x = left; x < right; ++x)
                {
                    float sx = std::fma(m.m[0], x + 0.5f, m.m[2]);
                    xs[x]    = int(std::clamp(sx, 0.0f, float(im.cols - 1)));
                }
                int interior = right;
                while (interior > left && xs[interior - 1] == im.cols - 1) --interior;
                const int end = std::clamp(int(std::ceil(dh - m.padY - 0.5f)), m.srcY, dh);
                for (int y = m.srcY; y < end; ++y)
                {
                    float sy = std::fma(m.m[4], y + 0.5f, m.m[5]);
                    if (sy < 0.0f || sy >= im.rows)
                        continue;
                    int         iy  = int(sy);
                    const auto *a   = im.ptr(iy);
                    const auto *b   = im.ptr(std::min(iy + 1, im.rows - 1));
                    auto       *dst = host + head + m.srcOffset + size_t(y - m.srcY) * (right - left) * 4;
                    packRow(dst, a, b, xs.data() + left, 0, interior - left, right - left, im.cols - 1);
                }
            }
        },
        std::min<int>(8, int(ms.size())));
    std::memcpy(host, ms.data(), head);
    auto *device = src.as<uint8_t>(head + bytes);
    checkGpu(cudaMemcpyAsync(device, host, head + bytes, cudaMemcpyHostToDevice, stream));
    return device;
}

uint8_t *stageLocalMono(const cv::Mat &im, std::vector<Meta> &ms, PatchPinnedBuffer &upload, PatchDeviceBuffer &src,
                        cudaStream_t stream)
{
    const size_t            head = ms.size() * sizeof(Meta);
    std::vector<TileLayout> layouts;
    layouts.reserve(ms.size());
    size_t pixels = 0;
    for (const auto &m : ms)
    {
        auto layout = computeTileLayout(m);
        layouts.push_back(layout);
        pixels += size_t(layout.parts) * layout.width * 48;
    }
    if (pixels * 8 >= im.total())
        return nullptr;
    auto  *host = upload.reserve(head + 4 * pixels);
    size_t pos  = 0;
    for (size_t k = 0; k < ms.size(); ++k)
    {
        ms[k].srcOffset = pos;
        ms[k].srcPitch  = -1;
        pos += size_t(layouts[k].parts) * layouts[k].width * 48 * 4;
    }
    cv::parallel_for_(
        cv::Range(0, int(ms.size())),
        [&](const cv::Range &r)
        {
            int xs[384], ys[384];
            for (int k = r.start; k < r.end; ++k)
            {
                const Meta &m      = ms[k];
                const auto  layout = layouts[k];
                const int   width  = layout.width;
                const float rw = m.m[0], rh = m.m[4];
                const bool  vert  = rh > rw;
                const float minor = std::min(rw, rh), len = std::max(rw, rh) / layout.parts;
                const float scale = std::min(width / len, 48.0f / minor), top = (minor - 48.0f / scale) * 0.5f;
                for (int part = 0; part < layout.parts; ++part)
                {
                    const float left = std::fma(len - width / scale, 0.5f, part * len);
                    const int   nx = vert ? 48 : width, ny = vert ? width : 48;
                    auto       *dst = host + head + m.srcOffset + size_t(part) * width * 48 * 4;
                    for (int x = 0; x < nx; ++x)
                    {
                        const float u = (vert ? top : left) + (x + 0.5f) / scale;
                        xs[x]         = int(std::clamp(((u / rw) * rw + m.m[2]), 0.0f, float(im.cols - 1)));
                    }
                    int interior = nx;
                    while (interior && xs[interior - 1] == im.cols - 1) --interior;
                    for (int y = 0; y < ny; ++y)
                    {
                        const float v = (vert ? left : top) + (y + 0.5f) / scale;
                        ys[y]         = int(std::clamp(((v / rh) * rh + m.m[5]), 0.0f, float(im.rows - 1)));
                    }
                    for (int y = 0; y < ny; ++y)
                    {
                        const auto *a   = im.ptr(ys[y]);
                        const auto *b   = im.ptr(std::min(im.rows - 1, ys[y] + 1));
                        auto       *row = dst + size_t(y) * nx * 4;
                        packRow(row, a, b, xs, 0, interior, nx, im.cols - 1);
                    }
                }
            }
        },
        std::min<int>(8, int(ms.size())));
    std::memcpy(host, ms.data(), head);
    auto *device = src.as<uint8_t>(head + 4 * pixels);
    checkGpu(cudaMemcpyAsync(device, host, head + 4 * pixels, cudaMemcpyHostToDevice, stream));
    return device;
}

} // namespace

bool buildGeometry(const RoiFeatureItem &roi, cv::Size img, cv::Size dst, Meta &m, std::vector<uint8_t> &masks)
{
    auto require_geom = [](bool ok, const char *message)
    {
        if (!ok)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "%s", message);
    };
    m = Meta{};
    float       w, h;
    cv::Point2f center;
    const auto  coord = [](float x) { return std::isfinite(x) && std::abs(x) < 1e8f; };
    if (roi.polygon.empty())
    {
        auto b = roi.roi;
        require_geom(coord(b.x1) && coord(b.x2) && coord(b.y1) && coord(b.y2) && b.x2 > b.x1 && b.y2 > b.y1
                         && b.x2 > 0 && b.y2 > 0 && b.x1 < img.width && b.y1 < img.height,
                     "Invalid ROI rectangle");
        w      = b.x2 - b.x1;
        h      = b.y2 - b.y1;
        center = {b.x1 + w * 0.5f, b.y1 + h * 0.5f};
    }
    else
    {
        require_geom(roi.polygon.size() >= 3, "ROI polygon needs three vertices");
        std::vector<cv::Point> poly;
        poly.reserve(roi.polygon.size());
        for (auto point : roi.polygon)
        {
            require_geom(coord(point.x) && coord(point.y), "Invalid polygon coordinate");
            poly.emplace_back(cvRound(point.x), cvRound(point.y));
        }
        auto rect = cv::boundingRect(poly) & cv::Rect(0, 0, img.width, img.height);
        require_geom(!rect.empty() && cv::contourArea(poly) > 0, "Empty ROI polygon");
        cv::Mat mask(rect.size(), CV_8U, cv::Scalar(0));
        for (auto &p : poly) p -= rect.tl();
        cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{poly}, 255);
        require_geom(cv::countNonZero(mask) > 0 && masks.size() + mask.total() <= INT_MAX, "Invalid ROI mask");
        m.offset = int(masks.size());
        m.left   = rect.x;
        m.top    = rect.y;
        m.maskW  = rect.width;
        m.maskH  = rect.height;
        masks.insert(masks.end(), mask.data, mask.data + mask.total());
        w      = float(rect.width);
        h      = float(rect.height);
        center = {rect.x + w * 0.5f, rect.y + h * 0.5f};
    }
    const float sx = dst.width / w, sy = dst.height / h;
    m.m[0] = 1.0f / sx;
    m.m[4] = 1.0f / sy;
    m.m[2] = center.x - 0.5f - 0.5f * dst.width * m.m[0];
    m.m[5] = center.y - 0.5f - 0.5f * dst.height * m.m[4];
    return true;
}

uint8_t *stageFrame(const cv::Mat &im, std::vector<Meta> &ms, const std::vector<uint8_t> &masks, int dw, int dh,
                    PatchPinnedBuffer &upload, PatchDeviceBuffer &src, cudaStream_t stream)
{
    const size_t headers = ms.size() * sizeof(Meta);
    const size_t offset  = headers + masks.size();
    const size_t ch      = size_t(im.channels());
    const size_t full    = im.total() * ch;

    if (ch == 1 && masks.empty() && ms.size() >= 8 && dw <= 256 && dh <= 256 && ms.size() * size_t(dw) * dh * 8 < full
        && std::all_of(ms.begin(), ms.end(), [](const Meta &m)
                       { return m.offset < 0 && m.m[1] == 0.0f && m.m[3] == 0.0f && m.m[0] > 0.0f && m.m[4] > 0.0f; }))
    {
        if (dw > 1)
            return stageSquareMono(im, ms, dw, dh, upload, src, stream);
        if (auto *res = stageLocalMono(im, ms, upload, src, stream))
            return res;
    }

    std::vector<cv::Rect> regions;
    std::vector<int>      region(ms.size(), -1);
    if (full >= 1024 * 1024 && ms.size() <= 256)
    {
        for (size_t i = 0; i < ms.size(); ++i)
        {
            const auto &m = ms[i];
            float       x0 = float(im.cols), y0 = float(im.rows), x1 = 0.0f, y1 = 0.0f;
            for (float u : {m.padX, dw - m.padX})
                for (float v : {m.padY, dh - m.padY})
                {
                    float x = m.m[0] * u + m.m[1] * v + m.m[2];
                    float y = m.m[3] * u + m.m[4] * v + m.m[5];
                    x0      = std::min(x0, x);
                    x1      = std::max(x1, x);
                    y0      = std::min(y0, y);
                    y1      = std::max(y1, y);
                }
            int l = int(std::clamp(x0 - 2.0f, 0.0f, float(im.cols)));
            int t = int(std::clamp(y0 - 2.0f, 0.0f, float(im.rows)));
            int r = int(std::clamp(x1 + 3.0f, 0.0f, float(im.cols)));
            int b = int(std::clamp(y1 + 3.0f, 0.0f, float(im.rows)));
            cv::Rect box(l, t, std::max(0, r - l), std::max(0, b - t));
            if (box.empty())
                continue;
            int    best  = -1;
            double extra = box.area();
            for (int j = 0; j < int(regions.size()); ++j)
            {
                auto   merged = regions[j] | box;
                double more   = double(merged.area()) - regions[j].area();
                if (more <= extra)
                {
                    extra = more;
                    best  = j;
                }
            }
            if (best < 0)
            {
                region[i] = int(regions.size());
                regions.push_back(box);
            }
            else
            {
                region[i] = best;
                regions[best] |= box;
            }
        }
    }

    size_t              bytes = 0;
    std::vector<size_t> offsets;
    offsets.reserve(regions.size());
    for (const auto &r : regions)
    {
        offsets.push_back(bytes);
        bytes += size_t(r.width) * r.height * ch;
    }

    const bool sparse = !regions.empty() && bytes < full / 2;
    if (!sparse)
        bytes = full;
    auto *host = upload.reserve(offset + bytes);
    if (sparse)
    {
        for (size_t i = 0; i < ms.size(); ++i)
            if (region[i] >= 0)
            {
                auto       &m = ms[i];
                const auto &r = regions[region[i]];
                m.srcX        = r.x;
                m.srcY        = r.y;
                m.srcPitch    = int(r.width * ch);
                m.srcOffset   = offsets[region[i]];
            }
        for (size_t j = 0; j < regions.size(); ++j)
        {
            const auto  &r     = regions[j];
            const size_t pitch = size_t(r.width) * ch;
            auto        *dst   = host + offset + offsets[j];
            for (int y = 0; y < r.height; ++y) std::memcpy(dst + y * pitch, im.ptr(r.y + y) + r.x * ch, pitch);
        }
    }
    else if (im.isContinuous())
        std::memcpy(host + offset, im.data, bytes);
    else
        for (int y = 0; y < im.rows; ++y)
            std::memcpy(host + offset + size_t(y) * im.cols * ch, im.ptr(y), size_t(im.cols) * ch);

    std::memcpy(host, ms.data(), headers);
    if (!masks.empty())
        std::memcpy(host + headers, masks.data(), masks.size());
    auto *device = src.as<uint8_t>(offset + bytes);
    checkGpu(cudaMemcpyAsync(device, host, offset + bytes, cudaMemcpyHostToDevice, stream));
    return device;
}

} // namespace irt::features::patch
