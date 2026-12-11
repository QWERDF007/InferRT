#include <inferrt/vision/CpuImagePreprocessor.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <utility>

namespace irt::vision {
int preprocessInterpolation(const irt::Interpolation interpolation)
{
    switch (interpolation)
    {
    case irt::Interpolation::Nearest:
        return cv::INTER_NEAREST;
    case irt::Interpolation::Linear:
        return cv::INTER_LINEAR;
    case irt::Interpolation::Cubic:
        return cv::INTER_CUBIC;
    case irt::Interpolation::Area:
        return cv::INTER_AREA;
    }
    throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported preprocessing interpolation");
}

int preprocessColorConversion(const irt::ColorFormat source, const irt::ColorFormat destination)
{
    if (source == destination)
    {
        return -1;
    }
    using irt::ColorFormat;
    switch (source)
    {
    case ColorFormat::BGR:
        switch (destination)
        {
        case ColorFormat::RGB:
            return cv::COLOR_BGR2RGB;
        case ColorFormat::GRAY:
            return cv::COLOR_BGR2GRAY;
        case ColorFormat::BGRA:
            return cv::COLOR_BGR2BGRA;
        case ColorFormat::RGBA:
            return cv::COLOR_BGR2RGBA;
        default:
            break;
        }
        break;
    case ColorFormat::RGB:
        switch (destination)
        {
        case ColorFormat::BGR:
            return cv::COLOR_RGB2BGR;
        case ColorFormat::GRAY:
            return cv::COLOR_RGB2GRAY;
        case ColorFormat::BGRA:
            return cv::COLOR_RGB2BGRA;
        case ColorFormat::RGBA:
            return cv::COLOR_RGB2RGBA;
        default:
            break;
        }
        break;
    case ColorFormat::GRAY:
        switch (destination)
        {
        case ColorFormat::BGR:
            return cv::COLOR_GRAY2BGR;
        case ColorFormat::RGB:
            return cv::COLOR_GRAY2RGB;
        case ColorFormat::BGRA:
            return cv::COLOR_GRAY2BGRA;
        case ColorFormat::RGBA:
            return cv::COLOR_GRAY2RGBA;
        default:
            break;
        }
        break;
    case ColorFormat::BGRA:
        switch (destination)
        {
        case ColorFormat::BGR:
            return cv::COLOR_BGRA2BGR;
        case ColorFormat::RGB:
            return cv::COLOR_BGRA2RGB;
        case ColorFormat::GRAY:
            return cv::COLOR_BGRA2GRAY;
        case ColorFormat::RGBA:
            return cv::COLOR_BGRA2RGBA;
        default:
            break;
        }
        break;
    case ColorFormat::RGBA:
        switch (destination)
        {
        case ColorFormat::BGR:
            return cv::COLOR_RGBA2BGR;
        case ColorFormat::RGB:
            return cv::COLOR_RGBA2RGB;
        case ColorFormat::GRAY:
            return cv::COLOR_RGBA2GRAY;
        case ColorFormat::BGRA:
            return cv::COLOR_RGBA2BGRA;
        default:
            break;
        }
        break;
    }
    throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported preprocessing color conversion");
}

CpuImagePreprocessor::CpuImagePreprocessor(PreprocessSpec spec)
    : spec_(std::move(spec))
{
    spec_.validate();
    expected_source_channels_ = irt::colorChannels(spec_.src_color);
    dst_channels_             = spec_.input_channels;
    interpolation_            = preprocessInterpolation(spec_.interpolation);

    const auto src_color = spec_.src_color;
    const auto dst_color = spec_.dst_color;
    if (src_color == dst_color)
    {
        needs_cvt_color_ = false;
        channel_map_     = {0, 1, 2, 3};
    }
    else if ((src_color == irt::ColorFormat::BGR && dst_color == irt::ColorFormat::RGB)
             || (src_color == irt::ColorFormat::RGB && dst_color == irt::ColorFormat::BGR)
             || (src_color == irt::ColorFormat::BGRA && dst_color == irt::ColorFormat::RGBA)
             || (src_color == irt::ColorFormat::RGBA && dst_color == irt::ColorFormat::BGRA))
    {
        needs_cvt_color_ = false;
        channel_map_     = {2, 1, 0, 3};
    }
    else
    {
        needs_cvt_color_ = true;
        cvt_code_        = preprocessColorConversion(src_color, dst_color);
        channel_map_     = {0, 1, 2, 3};
    }

    const auto pad_u8 = cv::saturate_cast<uint8_t>(spec_.pad_value);
    for (int c = 0; c < dst_channels_; ++c)
    {
        const float mean   = spec_.mean[static_cast<size_t>(c)];
        const float stddev = spec_.stddev[static_cast<size_t>(c)];
        for (int v = 0; v < 256; ++v)
        {
            lut_[static_cast<size_t>(c)][static_cast<size_t>(v)]
                = (static_cast<float>(v) * spec_.scale - mean) / stddev;
        }
        pad_fill_[static_cast<size_t>(c)] = spec_.pad_after_normalize ? 0.0F : lut_[static_cast<size_t>(c)][pad_u8];
    }
}

void CpuImagePreprocessor::write(const cv::Mat &image, float *destination_data, size_t expected_elements)
{
    if (image.empty() || image.depth() != CV_8U || image.channels() != expected_source_channels_)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Image type or channel count does not match PreprocessSpec");
    const int    dst_w          = spec_.input_width;
    const int    dst_h          = spec_.input_height;
    const size_t plane_elements = irt::checkedSizeMul(static_cast<size_t>(dst_h), static_cast<size_t>(dst_w),
                                                      "cpu.image_to_tensor plane elements");
    const size_t produced_elements
        = irt::checkedSizeMul(static_cast<size_t>(dst_channels_), plane_elements, "cpu.image_to_tensor elements");

    if (produced_elements != expected_elements)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "PreprocessSpec produced %zu elements, destination expects %zu", produced_elements,
                             expected_elements);
    }
    if (destination_data == nullptr && produced_elements != 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "cpu.image_to_tensor destination buffer is unavailable");
    }

    const auto geometry = irt::resolvePreprocessGeometry(spec_, image.cols, image.rows);

    const cv::Mat *stage_img = &image;
    if (needs_cvt_color_)
    {
        cv::cvtColor(*stage_img, cvt_buf_, cvt_code_);
        stage_img = &cvt_buf_;
    }

    const cv::Size resize_target(geometry.resized_width, geometry.resized_height);
    if (stage_img->cols != resize_target.width || stage_img->rows != resize_target.height)
    {
        cv::resize(*stage_img, resize_buf_, resize_target, 0.0, 0.0, interpolation_);
        stage_img = &resize_buf_;
    }

    cv::Mat roi_view;
    if (spec_.padding_mode == irt::PaddingMode::CenterCrop)
    {
        roi_view  = (*stage_img)(cv::Rect(geometry.crop_left, geometry.crop_top, dst_w, dst_h));
        stage_img = &roi_view;
    }

    const int pad_l  = spec_.padding_mode == irt::PaddingMode::Letterbox ? geometry.pad_left : 0;
    const int pad_t  = spec_.padding_mode == irt::PaddingMode::Letterbox ? geometry.pad_top : 0;
    const int copy_w = stage_img->cols;
    const int copy_h = stage_img->rows;
    const int pad_r  = dst_w - pad_l - copy_w;
    const int pad_b  = dst_h - pad_t - copy_h;

    std::array<float *, 4> planes{};
    for (int c = 0; c < dst_channels_; ++c)
    {
        const size_t offset
            = irt::checkedSizeMul(static_cast<size_t>(c), plane_elements, "cpu.image_to_tensor channel offset");
        planes[static_cast<size_t>(c)] = destination_data + offset;
    }

    // Fill top and bottom letterbox borders once per channel plane.
    if (pad_t > 0)
    {
        const size_t top_count = static_cast<size_t>(pad_t) * static_cast<size_t>(dst_w);
        for (int c = 0; c < dst_channels_; ++c)
        {
            std::fill_n(planes[static_cast<size_t>(c)], top_count, pad_fill_[static_cast<size_t>(c)]);
        }
    }
    if (pad_b > 0)
    {
        const size_t bottom_offset = static_cast<size_t>(pad_t + copy_h) * static_cast<size_t>(dst_w);
        const size_t bottom_count  = static_cast<size_t>(pad_b) * static_cast<size_t>(dst_w);
        for (int c = 0; c < dst_channels_; ++c)
        {
            std::fill_n(planes[static_cast<size_t>(c)] + bottom_offset, bottom_count,
                        pad_fill_[static_cast<size_t>(c)]);
        }
    }

    // Single-pass fused channel-swap + LUT normalize + HWC->CHW write.
    if (dst_channels_ == 3)
    {
        const float *lut0 = lut_[0].data();
        const float *lut1 = lut_[1].data();
        const float *lut2 = lut_[2].data();
        const int    m0   = channel_map_[0];
        const int    m1   = channel_map_[1];
        const int    m2   = channel_map_[2];
        for (int y = 0; y < copy_h; ++y)
        {
            const size_t row_base = static_cast<size_t>(pad_t + y) * static_cast<size_t>(dst_w);
            float       *dst0     = planes[0] + row_base;
            float       *dst1     = planes[1] + row_base;
            float       *dst2     = planes[2] + row_base;
            if (pad_l > 0)
            {
                std::fill_n(dst0, static_cast<size_t>(pad_l), pad_fill_[0]);
                std::fill_n(dst1, static_cast<size_t>(pad_l), pad_fill_[1]);
                std::fill_n(dst2, static_cast<size_t>(pad_l), pad_fill_[2]);
            }
            const uint8_t *src = stage_img->ptr<uint8_t>(y);
            float         *o0  = dst0 + pad_l;
            float         *o1  = dst1 + pad_l;
            float         *o2  = dst2 + pad_l;
            for (int x = 0; x < copy_w; ++x)
            {
                const uint8_t *px = src + x * 3;
                o0[x]             = lut0[px[m0]];
                o1[x]             = lut1[px[m1]];
                o2[x]             = lut2[px[m2]];
            }
            if (pad_r > 0)
            {
                std::fill_n(o0 + copy_w, static_cast<size_t>(pad_r), pad_fill_[0]);
                std::fill_n(o1 + copy_w, static_cast<size_t>(pad_r), pad_fill_[1]);
                std::fill_n(o2 + copy_w, static_cast<size_t>(pad_r), pad_fill_[2]);
            }
        }
    }
    else if (dst_channels_ == 1)
    {
        const float *lut0 = lut_[0].data();
        for (int y = 0; y < copy_h; ++y)
        {
            const size_t row_base = static_cast<size_t>(pad_t + y) * static_cast<size_t>(dst_w);
            float       *dst0     = planes[0] + row_base;
            if (pad_l > 0)
            {
                std::fill_n(dst0, static_cast<size_t>(pad_l), pad_fill_[0]);
            }
            const uint8_t *src = stage_img->ptr<uint8_t>(y);
            float         *o0  = dst0 + pad_l;
            for (int x = 0; x < copy_w; ++x)
            {
                o0[x] = lut0[src[x]];
            }
            if (pad_r > 0)
            {
                std::fill_n(o0 + copy_w, static_cast<size_t>(pad_r), pad_fill_[0]);
            }
        }
    }
    else
    {
        const float *lut0 = lut_[0].data();
        const float *lut1 = lut_[1].data();
        const float *lut2 = lut_[2].data();
        const float *lut3 = lut_[3].data();
        const int    m0   = channel_map_[0];
        const int    m1   = channel_map_[1];
        const int    m2   = channel_map_[2];
        const int    m3   = channel_map_[3];
        for (int y = 0; y < copy_h; ++y)
        {
            const size_t row_base = static_cast<size_t>(pad_t + y) * static_cast<size_t>(dst_w);
            float       *dst0     = planes[0] + row_base;
            float       *dst1     = planes[1] + row_base;
            float       *dst2     = planes[2] + row_base;
            float       *dst3     = planes[3] + row_base;
            if (pad_l > 0)
            {
                std::fill_n(dst0, static_cast<size_t>(pad_l), pad_fill_[0]);
                std::fill_n(dst1, static_cast<size_t>(pad_l), pad_fill_[1]);
                std::fill_n(dst2, static_cast<size_t>(pad_l), pad_fill_[2]);
                std::fill_n(dst3, static_cast<size_t>(pad_l), pad_fill_[3]);
            }
            const uint8_t *src = stage_img->ptr<uint8_t>(y);
            float         *o0  = dst0 + pad_l;
            float         *o1  = dst1 + pad_l;
            float         *o2  = dst2 + pad_l;
            float         *o3  = dst3 + pad_l;
            for (int x = 0; x < copy_w; ++x)
            {
                const uint8_t *px = src + x * 4;
                o0[x]             = lut0[px[m0]];
                o1[x]             = lut1[px[m1]];
                o2[x]             = lut2[px[m2]];
                o3[x]             = lut3[px[m3]];
            }
            if (pad_r > 0)
            {
                std::fill_n(o0 + copy_w, static_cast<size_t>(pad_r), pad_fill_[0]);
                std::fill_n(o1 + copy_w, static_cast<size_t>(pad_r), pad_fill_[1]);
                std::fill_n(o2 + copy_w, static_cast<size_t>(pad_r), pad_fill_[2]);
                std::fill_n(o3 + copy_w, static_cast<size_t>(pad_r), pad_fill_[3]);
            }
        }
    }
}
} // namespace irt::vision
