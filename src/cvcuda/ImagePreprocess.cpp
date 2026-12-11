#include "priv/ImageCanvas.hpp"
#include "priv/ImageStride.hpp"
#include "priv/OpResizeImpl.hpp"

#include <inferrt/cvcuda/ImagePreprocess.hpp>
#include <inferrt/cvcuda/OpCvtColor.h>
#include <inferrt/cvcuda/OpLetterBox.h>
#include <inferrt/cvcuda/OpNormalize.h>
#include <opencv2/imgproc.hpp>

#include <climits>

namespace irt::cvcuda {
namespace {
size_t extent(int w, int h, int ch)
{
    if (w <= 0 || h <= 0 || ch <= 0 || int64_t(w) * h > INT_MAX / ch)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Image extent exceeds resize kernel capacity");
    return size_t(w) * h * ch;
}

bool blueFirst(ColorFormat c)
{
    return c == ColorFormat::BGR || c == ColorFormat::BGRA;
}

int cvMode(Interpolation mode)
{
    switch (mode)
    {
    case Interpolation::Nearest:
        return cv::INTER_NEAREST;
    case Interpolation::Linear:
        return cv::INTER_LINEAR;
    case Interpolation::Cubic:
        return cv::INTER_CUBIC;
    case Interpolation::Area:
        return cv::INTER_AREA;
    }
    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Unsupported resize interpolation");
}

void render(DeviceImageView src, const PreprocessSpec &s, PreprocessGeometry g, bool custom, const float *mask,
            float keep, float *dst, size_t elements, void *scratch, size_t bytes, cudaStream_t stream)
{
    const int    sc = colorChannels(s.src_color), dc = s.input_channels;
    const auto   output = extent(s.input_width, s.input_height, dc);
    src.step_bytes = priv::imageStride<uint8_t>(src.width, src.height, sc, src.step_bytes);
    if (!src.data || !dst || elements < output)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid preprocessing image stride, destination or extent");
    const auto convert = sc != dc ? extent(src.width, src.height, dc) : 0;
    const bool fused
        = !custom && s.padding_mode == PaddingMode::Letterbox && s.interpolation == Interpolation::Linear && !convert;
    const bool crop = !custom && s.padding_mode == PaddingMode::CenterCrop;
    const int  cw = crop ? s.input_width : g.resized_width, ch = crop ? s.input_height : g.resized_height;
    const auto required = checkedSizeAdd(convert, fused ? 0 : extent(cw, ch, dc), "Image preprocessing scratch");
    if (required > bytes || (required && !scratch))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Insufficient preprocessing workspace");
    if (fused)
    {
        const auto status = letterBox(src.data, dst, {src.width, src.height}, {s.input_width, s.input_height}, sc, s,
                                      src.step_bytes, stream);
        if (status != IRT_SUCCESS)
            throw Exception(static_cast<Status>(status), "CUDA letterbox failed");
        return;
    }
    auto *work = static_cast<uint8_t *>(scratch);
    if (convert)
    {
        priv::convertImage(src.data, src.step_bytes, work, size_t(src.width) * dc, src.width, src.height, sc, dc,
                           blueFirst(s.src_color), blueFirst(s.dst_color), stream);
        src.data       = work;
        src.step_bytes = size_t(src.width) * dc;
        work += convert;
    }
    priv::ResizeImpl<uint8_t>::RunResize(src.data, work, {src.width, src.height}, static_cast<int>(src.step_bytes),
                                         {cw, ch, g.crop_left, g.crop_top, g.resized_width, g.resized_height}, cw * dc,
                                         dc, cvMode(s.interpolation), stream);
    priv::CanvasParams p{};
    p.scale     = s.scale;
    p.channels  = dc;
    p.left      = g.pad_left;
    p.top       = g.pad_top;
    p.width     = s.input_width;
    p.height    = s.input_height;
    p.pitch     = size_t(cw) * dc;
    p.content_w = cw;
    p.content_h = ch;
    p.swap_rb   = !convert && dc >= 3 && s.src_color != s.dst_color;
    p.zero_pad  = custom || s.pad_after_normalize;
    p.pad       = cv::saturate_cast<uint8_t>(s.pad_value);
    for (int c = 0; c < dc; ++c)
    {
        p.mean[c]   = s.mean[c];
        p.stddev[c] = s.stddev[c];
    }
    priv::writeCanvas(work, dst, p, mask, keep, stream);
}
} // namespace

IRTStatus cvtColor(DeviceImageView src, ColorFormat source_color, uint8_t *dst, size_t dst_pitch,
                   ColorFormat destination_color, cudaStream_t stream)
{
    return ProtectCall(
        [&]
        {
            const int sc = colorChannels(source_color), dc = colorChannels(destination_color);
            if (!src.data || !dst || src.data == dst)
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected distinct color conversion buffers");
            const auto in  = priv::imageStride<uint8_t>(src.width, src.height, sc, src.step_bytes);
            const auto out = priv::imageStride<uint8_t>(src.width, src.height, dc, dst_pitch);
            priv::convertImage(src.data, in, dst, out, src.width, src.height, sc, dc, blueFirst(source_color),
                               blueFirst(destination_color), stream);
        });
}

IRTStatus normalize(DeviceImageView src, int channels, float *dst, const float *mean, const float *stddev, float scale,
                    bool swap_rb, cudaStream_t stream)
{
    return ProtectCall(
        [&]
        {
            if (!src.data || !dst || !mean || !stddev || (channels != 1 && channels != 3 && channels != 4)
                || !std::isfinite(scale))
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid normalization arguments");
            priv::CanvasParams p{};
            p.pitch     = priv::imageStride<uint8_t>(src.width, src.height, channels, src.step_bytes);
            p.content_w = p.width = src.width;
            p.content_h = p.height = src.height;
            p.channels             = channels;
            p.swap_rb              = swap_rb && channels >= 3;
            p.scale                = scale;
            for (int c = 0; c < channels; ++c)
            {
                if (!std::isfinite(mean[c]) || !std::isfinite(stddev[c]) || stddev[c] == 0)
                    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid normalization coefficients");
                p.mean[c]   = mean[c];
                p.stddev[c] = stddev[c];
            }
            priv::writeCanvas(src.data, dst, p, nullptr, 1.f, stream);
        });
}

size_t imagePreprocessWorkspaceBytes(const PreprocessSpec &s, int w, int h, bool placed_view)
{
    s.validate();
    extent(w, h, colorChannels(s.src_color));
    const size_t convert = colorChannels(s.src_color) != s.input_channels ? extent(w, h, s.input_channels) : 0;
    if (!placed_view && !convert && s.padding_mode == PaddingMode::Letterbox
        && s.interpolation == Interpolation::Linear)
        return 0;
    return checkedSizeAdd(convert, extent(s.input_width, s.input_height, s.input_channels),
                          "Image preprocessing workspace");
}

void preprocessImage(DeviceImageView src, const PreprocessSpec &s, float *dst, size_t elements, void *scratch,
                     size_t bytes, cudaStream_t stream)
{
    s.validate();
    extent(src.width, src.height, colorChannels(s.src_color));
    const auto g = resolvePreprocessGeometry(s, src.width, src.height);
    render(src, s, g, false, nullptr, 1.f, dst, elements, scratch, bytes, stream);
}

void preprocessView(DeviceImageView src, const PreprocessSpec &s, int left, int top, int cw, int ch, const float *mask,
                    float keep, float *dst, size_t elements, void *scratch, size_t bytes, cudaStream_t stream)
{
    s.validate();
    extent(src.width, src.height, colorChannels(s.src_color));
    if (left < 0 || top < 0 || cw <= 0 || ch <= 0 || left > s.input_width - cw || top > s.input_height - ch
        || !(keep >= 0.f && keep <= 1.f))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid feature view placement or mask weight");
    PreprocessGeometry g{};
    g.resized_width  = cw;
    g.resized_height = ch;
    g.pad_left       = left;
    g.pad_top        = top;
    render(src, s, g, true, mask, keep, dst, elements, scratch, bytes, stream);
}
} // namespace irt::cvcuda
