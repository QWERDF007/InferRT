#include <inferrt/core/Exception.hpp>
#include <inferrt/cvcuda/OpCvtColor.h>
#include <inferrt/cvcuda/OpLetterBox.h>
#include <inferrt/cvcuda/OpNormalize.h>
#include <inferrt/cvcuda/OpResize.h>
#include <inferrt/engine/BuiltinOperators.hpp>
#include <inferrt/model/Utils.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <utility>

namespace irt::engine {
namespace {

const TensorView &input(const OperatorContext &context, const std::string &name)
{
    const auto found = context.tensors.find(name);
    if (found == context.tensors.end())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline input tensor is unavailable: %s",
                             name.c_str());
    }
    return found->second;
}

TensorView &output(OperatorContext &context, const std::string &name)
{
    const auto found = context.tensors.find(name);
    if (found == context.tensors.end())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Pipeline output tensor is unavailable: %s",
                             name.c_str());
    }
    return found->second;
}

void requireStatus(const IRTStatus status, const char *name)
{
    if (status != IRT_SUCCESS)
    {
        throw irt::Exception(static_cast<irt::Status>(status), "%s failed", name);
    }
}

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
        case ColorFormat::RGB:  return cv::COLOR_BGR2RGB;
        case ColorFormat::GRAY: return cv::COLOR_BGR2GRAY;
        case ColorFormat::BGRA: return cv::COLOR_BGR2BGRA;
        case ColorFormat::RGBA: return cv::COLOR_BGR2RGBA;
        default:                break;
        }
        break;
    case ColorFormat::RGB:
        switch (destination)
        {
        case ColorFormat::BGR:  return cv::COLOR_RGB2BGR;
        case ColorFormat::GRAY: return cv::COLOR_RGB2GRAY;
        case ColorFormat::BGRA: return cv::COLOR_RGB2BGRA;
        case ColorFormat::RGBA: return cv::COLOR_RGB2RGBA;
        default:                break;
        }
        break;
    case ColorFormat::GRAY:
        switch (destination)
        {
        case ColorFormat::BGR:  return cv::COLOR_GRAY2BGR;
        case ColorFormat::RGB:  return cv::COLOR_GRAY2RGB;
        case ColorFormat::BGRA: return cv::COLOR_GRAY2BGRA;
        case ColorFormat::RGBA: return cv::COLOR_GRAY2RGBA;
        default:                break;
        }
        break;
    case ColorFormat::BGRA:
        switch (destination)
        {
        case ColorFormat::BGR:  return cv::COLOR_BGRA2BGR;
        case ColorFormat::RGB:  return cv::COLOR_BGRA2RGB;
        case ColorFormat::GRAY: return cv::COLOR_BGRA2GRAY;
        case ColorFormat::RGBA: return cv::COLOR_BGRA2RGBA;
        default:                break;
        }
        break;
    case ColorFormat::RGBA:
        switch (destination)
        {
        case ColorFormat::BGR:  return cv::COLOR_RGBA2BGR;
        case ColorFormat::RGB:  return cv::COLOR_RGBA2RGB;
        case ColorFormat::GRAY: return cv::COLOR_RGBA2GRAY;
        case ColorFormat::BGRA: return cv::COLOR_RGBA2BGRA;
        default:                break;
        }
        break;
    }
    throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported preprocessing color conversion");
}

template<typename T>
const T &parameters(const NodeConfig &config, const char *operator_type)
{
    try
    {
        return std::any_cast<const T &>(config.parameters);
    }
    catch (const std::bad_any_cast &)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "%s received invalid C++ parameters", operator_type);
    }
}

class CpuImageCopyOperator final : public IOperator
{
public:
    explicit CpuImageCopyOperator(const NodeConfig &config)
    {
        if (!config.inputs.empty() || config.outputs.size() != 1)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.copy_image requires 0 inputs and exactly 1 output");
        }
        output_ = config.outputs.front();
    }

    OperatorContract contract() const override
    {
        return {ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 0, 1, false, false, 0};
    }

    void execute(OperatorContext &context) override
    {
        if (context.image == nullptr || context.image->empty() || context.image->depth() != CV_8U)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.copy_image requires an 8-bit input image");
        }
        auto &destination = output(context, output_);
        if (destination.desc.memory_kind != MemoryKind::HOST || destination.desc.data_type != TensorDataType::U8
            || destination.desc.layout != TensorLayout::HWC || context.image->channels() != destination.desc.channels())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.copy_image input does not match its declared host HWC tensor");
        }
        const bool exact_size = context.image->cols == destination.desc.width()
                             && context.image->rows == destination.desc.height();
        if (context.image->cols <= 0 || context.image->rows <= 0
            || context.image->cols > destination.desc.width() || context.image->rows > destination.desc.height()
            || (context.runtime_shapes == nullptr && !exact_size))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.copy_image input %dx%d does not fit declared host HWC tensor %dx%d",
                                 context.image->cols, context.image->rows, destination.desc.width(),
                                 destination.desc.height());
        }
        const size_t row_bytes = irt::checkedSizeMul(static_cast<size_t>(context.image->cols),
                                                     static_cast<size_t>(context.image->channels()),
                                                     "cpu.copy_image row bytes");
        const size_t actual_bytes = irt::checkedSizeMul(row_bytes, static_cast<size_t>(context.image->rows),
                                                        "cpu.copy_image bytes");
        if (actual_bytes > destination.bytes_per_request
            || (context.runtime_shapes == nullptr && destination.bytes_per_request != actual_bytes))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.copy_image destination capacity %zu bytes is insufficient for %zu bytes",
                                 destination.bytes_per_request, actual_bytes);
        }
        auto *destination_data = destination.dataForRequest(context.request_index);
        if (destination_data == nullptr && actual_bytes != 0)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.copy_image destination buffer is unavailable");
        }
        if (context.image->isContinuous())
        {
            std::memcpy(destination_data, context.image->data, actual_bytes);
        }
        else
        {
            for (int row = 0; row < context.image->rows; ++row)
            {
                std::memcpy(static_cast<uint8_t *>(destination_data) + static_cast<size_t>(row) * row_bytes,
                            context.image->ptr(row), row_bytes);
            }
        }
        if (!exact_size)
        {
            context.setRuntimeShape(output_,
                                    Shape{context.image->rows, context.image->cols, context.image->channels()});
        }
    }

private:
    std::string output_;
};

class CpuCopyTensorOperator final : public IOperator
{
public:
    explicit CpuCopyTensorOperator(const NodeConfig &config)
        : options_(parameters<CpuCopyTensorOptions>(config, "cpu.copy_tensor"))
    {
        if (!config.inputs.empty() || config.outputs.size() != 1)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.copy_tensor requires 0 inputs and exactly 1 output");
        }
        if (options_.input_name.empty())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.copy_tensor requires a non-empty input_name");
        }
        output_ = config.outputs.front();
    }

    OperatorContract contract() const override
    {
        return {ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 0, 1, false, false, 0};
    }

    void execute(OperatorContext &context) override
    {
        if (context.inputs == nullptr)
        {
            throw irt::Exception(irt::Status::INVALID_OPERATION, "cpu.copy_tensor requires named submit inputs");
        }
        const auto source = context.inputs->find(options_.input_name);
        if (source == context.inputs->end())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Named TensorRT input is missing: %s",
                                 options_.input_name.c_str());
        }
        auto &destination = output(context, output_);
        if (destination.desc.memory_kind != MemoryKind::HOST || destination.desc.data_type != TensorDataType::F32)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.copy_tensor requires a host float32 destination tensor");
        }
        const size_t element_count = destination.bytes_per_request / sizeof(float);
        if (source->second.size() != element_count)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Named input %s has %zu elements, expected %zu",
                                 options_.input_name.c_str(), source->second.size(), element_count);
        }
        std::memcpy(destination.dataForRequest(context.request_index), source->second.data(),
                    destination.bytes_per_request);
    }

private:
    std::string          output_;
    CpuCopyTensorOptions options_;
};

class CpuCopyTypedTensorOperator final : public IOperator
{
public:
    explicit CpuCopyTypedTensorOperator(const NodeConfig &config)
        : options_(parameters<CpuCopyTypedTensorOptions>(config, "cpu.copy_typed_tensor"))
    {
        if (!config.inputs.empty() || config.outputs.size() != 1)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.copy_typed_tensor requires 0 inputs and exactly 1 output");
        }
        if (options_.input_name.empty())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.copy_typed_tensor requires a non-empty input_name");
        }
        output_ = config.outputs.front();
    }

    OperatorContract contract() const override
    {
        return {ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 0, 1, false, false, 0};
    }

    void execute(OperatorContext &context) override
    {
        if (context.typed_inputs == nullptr)
        {
            throw irt::Exception(irt::Status::INVALID_OPERATION,
                                 "cpu.copy_typed_tensor requires named typed submit inputs");
        }
        const auto found = context.typed_inputs->find(options_.input_name);
        if (found == context.typed_inputs->end())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Named typed input is missing: %s",
                                 options_.input_name.c_str());
        }
        auto       &destination = output(context, output_);
        const auto &source      = found->second;
        if (destination.desc.memory_kind != MemoryKind::HOST)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.copy_typed_tensor requires a host destination tensor");
        }
        if (source.dataType() != destination.desc.data_type)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Named typed input %s data type does not match destination tensor",
                                 options_.input_name.c_str());
        }
        if (source.shape() != destination.desc.shape || source.byteSize() != destination.bytes_per_request)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Named typed input %s shape/size (%zu bytes) does not match destination (%zu bytes)",
                                 options_.input_name.c_str(), source.byteSize(), destination.bytes_per_request);
        }
        auto *destination_data = destination.dataForRequest(context.request_index);
        if (destination_data == nullptr && source.byteSize() != 0)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.copy_typed_tensor destination buffer is unavailable");
        }
        if (source.byteSize() > 0)
        {
            std::memcpy(destination_data, source.data(), source.byteSize());
        }
    }

private:
    std::string               output_;
    CpuCopyTypedTensorOptions options_;
};

class CpuImageToTensorOperator final : public IOperator
{
public:
    explicit CpuImageToTensorOperator(const NodeConfig &config)
        : options_(parameters<CpuImageToTensorOptions>(config, "cpu.image_to_tensor"))
    {
        if (!config.inputs.empty() || config.outputs.size() != 1)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.image_to_tensor requires 0 inputs and exactly 1 output");
        }
        options_.preprocess.validate();
        if (options_.preprocess.output_layout != TensorLayout::NCHW
            || options_.preprocess.output_dtype != TensorDataType::F32)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.image_to_tensor requires float32 NCHW output");
        }
        output_                  = config.outputs.front();
        expected_source_channels_ = irt::colorChannels(options_.preprocess.src_color);
        dst_channels_            = options_.preprocess.input_channels;
        interpolation_           = preprocessInterpolation(options_.preprocess.interpolation);

        const auto src_color = options_.preprocess.src_color;
        const auto dst_color = options_.preprocess.dst_color;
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

        const auto pad_u8 = cv::saturate_cast<uint8_t>(options_.preprocess.pad_value);
        for (int c = 0; c < dst_channels_; ++c)
        {
            const float mean   = options_.preprocess.mean[static_cast<size_t>(c)];
            const float stddev = options_.preprocess.stddev[static_cast<size_t>(c)];
            for (int v = 0; v < 256; ++v)
            {
                lut_[static_cast<size_t>(c)][static_cast<size_t>(v)]
                    = (static_cast<float>(v) * options_.preprocess.scale - mean) / stddev;
            }
            pad_fill_[static_cast<size_t>(c)]
                = options_.preprocess.pad_after_normalize ? 0.0F : lut_[static_cast<size_t>(c)][pad_u8];
        }
    }

    OperatorContract contract() const override
    {
        return {ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 0, 1, false, false, 0};
    }

    void execute(OperatorContext &context) override
    {
        if (context.image == nullptr || context.image->empty())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Input image is empty");
        }
        if (context.image->depth() != CV_8U)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Preprocessing expects an 8-bit image, got depth=%d", context.image->depth());
        }
        if (context.image->channels() != expected_source_channels_
            || (options_.preprocess.source_channels != 0
                && context.image->channels() != options_.preprocess.source_channels))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Preprocessing source expects %d channels, got %d", expected_source_channels_,
                                 context.image->channels());
        }
        auto &destination = output(context, output_);
        if (destination.desc.memory_kind != MemoryKind::HOST || destination.desc.data_type != TensorDataType::F32
            || destination.desc.layout != options_.preprocess.output_layout
            || destination.desc.width() != options_.preprocess.input_width
            || destination.desc.height() != options_.preprocess.input_height
            || destination.desc.channels() != dst_channels_)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.image_to_tensor output does not match PreprocessSpec");
        }
        if (destination.bytes_per_request % sizeof(float) != 0)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.image_to_tensor destination size is not float-aligned");
        }

        const int    dst_w = options_.preprocess.input_width;
        const int    dst_h = options_.preprocess.input_height;
        const size_t plane_elements = irt::checkedSizeMul(
            static_cast<size_t>(dst_h), static_cast<size_t>(dst_w), "cpu.image_to_tensor plane elements");
        const size_t produced_elements = irt::checkedSizeMul(
            static_cast<size_t>(dst_channels_), plane_elements, "cpu.image_to_tensor elements");
        const size_t expected_elements = destination.bytes_per_request / sizeof(float);
        if (produced_elements != expected_elements)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "PreprocessSpec produced %zu elements, destination expects %zu", produced_elements,
                                 expected_elements);
        }
        auto *destination_data = static_cast<float *>(destination.dataForRequest(context.request_index));
        if (destination_data == nullptr && produced_elements != 0)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cpu.image_to_tensor destination buffer is unavailable");
        }
        if (produced_elements == 0)
        {
            return;
        }

        const auto geometry
            = irt::resolvePreprocessGeometry(options_.preprocess, context.image->cols, context.image->rows);

        const cv::Mat *stage_img = context.image;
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
        if (options_.preprocess.padding_mode == irt::PaddingMode::CenterCrop)
        {
            roi_view  = (*stage_img)(cv::Rect(geometry.crop_left, geometry.crop_top, dst_w, dst_h));
            stage_img = &roi_view;
        }

        const int pad_l  = options_.preprocess.padding_mode == irt::PaddingMode::Letterbox ? geometry.pad_left : 0;
        const int pad_t  = options_.preprocess.padding_mode == irt::PaddingMode::Letterbox ? geometry.pad_top : 0;
        const int copy_w = stage_img->cols;
        const int copy_h = stage_img->rows;
        const int pad_r  = dst_w - pad_l - copy_w;
        const int pad_b  = dst_h - pad_t - copy_h;

        std::array<float *, 4> planes{};
        for (int c = 0; c < dst_channels_; ++c)
        {
            const size_t offset = irt::checkedSizeMul(static_cast<size_t>(c), plane_elements,
                                                      "cpu.image_to_tensor channel offset");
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
                const size_t   row_base = static_cast<size_t>(pad_t + y) * static_cast<size_t>(dst_w);
                float         *dst0     = planes[0] + row_base;
                float         *dst1     = planes[1] + row_base;
                float         *dst2     = planes[2] + row_base;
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
                const size_t   row_base = static_cast<size_t>(pad_t + y) * static_cast<size_t>(dst_w);
                float         *dst0     = planes[0] + row_base;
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
                const size_t   row_base = static_cast<size_t>(pad_t + y) * static_cast<size_t>(dst_w);
                float         *dst0     = planes[0] + row_base;
                float         *dst1     = planes[1] + row_base;
                float         *dst2     = planes[2] + row_base;
                float         *dst3     = planes[3] + row_base;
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

private:
    std::string                          output_;
    CpuImageToTensorOptions              options_;
    int                                  expected_source_channels_{3};
    int                                  dst_channels_{3};
    int                                  interpolation_{cv::INTER_LINEAR};
    bool                                 needs_cvt_color_{false};
    int                                  cvt_code_{-1};
    std::array<int, 4>                   channel_map_{0, 1, 2, 3};
    std::array<std::array<float, 256>, 4> lut_{};
    std::array<float, 4>                 pad_fill_{};
    cv::Mat                              cvt_buf_;
    cv::Mat                              resize_buf_;
};

class UploadOperator final : public IOperator
{
public:
    explicit UploadOperator(const NodeConfig &config)
    {
        if (config.inputs.size() != 1 || config.outputs.size() != 1)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cuda.upload requires exactly 1 input and 1 output");
        }
        input_  = config.inputs.front();
        output_ = config.outputs.front();
    }

    OperatorContract contract() const override
    {
        return {ExecutionKind::CUDA, PipelineStage::H2D, 1, 1, false, false, 0};
    }

    void execute(OperatorContext &context) override
    {
        const auto &source      = input(context, input_);
        auto       &destination = output(context, output_);
        if (source.desc.memory_kind != MemoryKind::HOST || destination.desc.memory_kind != MemoryKind::DEVICE
            || source.bytes_per_request != destination.bytes_per_request)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cuda.upload requires equally sized host and device tensors");
        }
        const auto   src_desc   = context.effectiveDesc(input_, source);
        const size_t copy_bytes = src_desc.byteSize();
        if (copy_bytes > source.bytes_per_request || copy_bytes > destination.bytes_per_request)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cuda.upload runtime tensor size (%zu) exceeds capacity (%zu)", copy_bytes,
                                 source.bytes_per_request);
        }
        irt::model::checkCuda(cudaMemcpyAsync(destination.dataForRequest(context.request_index),
                                              source.dataForRequest(context.request_index), copy_bytes,
                                              cudaMemcpyHostToDevice, context.stream),
                              "cudaMemcpyAsync(pipeline H2D)");
        if (src_desc.shape != destination.desc.shape)
        {
            context.setRuntimeShape(output_, src_desc.shape);
        }
    }

private:
    std::string input_;
    std::string output_;
};

class CenterCropOperator final : public IOperator
{
public:
    explicit CenterCropOperator(const NodeConfig &config)
        : options_(parameters<CenterCropOptions>(config, "cuda.center_crop"))
    {
        if (config.inputs.size() != 1 || config.outputs.size() != 1)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cuda.center_crop requires exactly 1 input and 1 output");
        }
        options_.preprocess.validate();
        if (options_.preprocess.padding_mode != irt::PaddingMode::CenterCrop)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cuda.center_crop requires CenterCrop padding mode");
        }
        input_  = config.inputs.front();
        output_ = config.outputs.front();
    }

    OperatorContract contract() const override
    {
        return {ExecutionKind::CUDA, PipelineStage::CUDA_PREPROCESS, 1, 1, false, false, 0};
    }

    void execute(OperatorContext &context) override
    {
        const auto &source      = input(context, input_);
        auto       &destination = output(context, output_);
        const auto  src_desc    = context.effectiveDesc(input_, source);
        if (src_desc.memory_kind != MemoryKind::DEVICE || destination.desc.memory_kind != MemoryKind::DEVICE
            || src_desc.data_type != TensorDataType::U8 || destination.desc.data_type != TensorDataType::U8
            || src_desc.layout != TensorLayout::HWC || destination.desc.layout != TensorLayout::HWC
            || src_desc.channels() != destination.desc.channels() || src_desc.width() < destination.desc.width()
            || src_desc.height() < destination.desc.height())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cuda.center_crop requires a device uint8 HWC source not smaller than the output");
        }
        if (destination.desc.width() != options_.preprocess.input_width
            || destination.desc.height() != options_.preprocess.input_height)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cuda.center_crop output tensor does not match PreprocessSpec input dimensions");
        }

        const auto channels = static_cast<size_t>(src_desc.channels());
        const auto source_row_bytes
            = irt::checkedSizeMul(static_cast<size_t>(src_desc.width()), channels, "center crop source row");
        const auto destination_row_bytes
            = irt::checkedSizeMul(static_cast<size_t>(destination.desc.width()), channels,
                                  "center crop destination row");
        const auto source_bytes = irt::checkedSizeMul(source_row_bytes, static_cast<size_t>(src_desc.height()),
                                                      "center crop source bytes");
        const auto destination_bytes
            = irt::checkedSizeMul(destination_row_bytes, static_cast<size_t>(destination.desc.height()),
                                  "center crop destination bytes");
        if (source_bytes > source.bytes_per_request || destination.bytes_per_request != destination_bytes)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cuda.center_crop tensor capacity does not match its descriptor");
        }

        int crop_left = (src_desc.width() - destination.desc.width()) / 2;
        int crop_top  = (src_desc.height() - destination.desc.height()) / 2;
        if (context.image != nullptr && !context.image->empty())
        {
            const auto geometry
                = irt::resolvePreprocessGeometry(options_.preprocess, context.image->cols, context.image->rows);
            if (geometry.resized_width != src_desc.width() || geometry.resized_height != src_desc.height()
                || geometry.crop_left + destination.desc.width() > src_desc.width()
                || geometry.crop_top + destination.desc.height() > src_desc.height())
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "cuda.center_crop tensors do not match resolved PreprocessSpec geometry");
            }
            crop_left = geometry.crop_left;
            crop_top  = geometry.crop_top;
        }

        const auto *source_data = static_cast<const uint8_t *>(source.dataForRequest(context.request_index));
        auto       *destination_data = static_cast<uint8_t *>(destination.dataForRequest(context.request_index));
        if (source_data == nullptr || destination_data == nullptr)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cuda.center_crop tensor buffer is unavailable");
        }

        const auto left = static_cast<size_t>(crop_left);
        const auto top  = static_cast<size_t>(crop_top);
        const auto source_offset = irt::checkedSizeAdd(
            irt::checkedSizeMul(top, source_row_bytes, "center crop source row offset"),
            irt::checkedSizeMul(left, channels, "center crop source column offset"), "center crop source offset");
        irt::model::checkCuda(cudaMemcpy2DAsync(destination_data, destination_row_bytes, source_data + source_offset,
                                                source_row_bytes, destination_row_bytes,
                                                static_cast<size_t>(destination.desc.height()),
                                                cudaMemcpyDeviceToDevice, context.stream),
                              "cudaMemcpy2DAsync(center crop)");
    }

private:
    std::string        input_;
    std::string        output_;
    CenterCropOptions options_;
};

const ResizeOptions &resizeOptions(const NodeConfig &config)
{
    const auto &options = parameters<ResizeOptions>(config, "cvcuda.resize");
    options.preprocess.validate();
    if (options.crop_to_input && options.preprocess.padding_mode != irt::PaddingMode::CenterCrop)
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "cvcuda.resize crop_to_input requires CenterCrop");
    return options;
}

class ResizeOperator final : public IOperator
{
public:
    explicit ResizeOperator(const NodeConfig &config)
        : options_(resizeOptions(config))
    {
        if (config.inputs.size() != 1 || config.outputs.size() != 1)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.resize requires exactly 1 input and 1 output");
        }
        input_  = config.inputs.front();
        output_ = config.outputs.front();
    }

    OperatorContract contract() const override
    {
        return {ExecutionKind::CUDA, PipelineStage::CUDA_PREPROCESS, 1, 1, false, false, 0};
    }

    void execute(OperatorContext &context) override
    {
        const auto &source      = input(context, input_);
        auto       &destination = output(context, output_);
        const auto  src_desc    = context.effectiveDesc(input_, source);
        if (src_desc.memory_kind != MemoryKind::DEVICE || destination.desc.memory_kind != MemoryKind::DEVICE
            || src_desc.data_type != TensorDataType::U8 || destination.desc.data_type != TensorDataType::U8
            || src_desc.layout != TensorLayout::HWC || destination.desc.layout != TensorLayout::HWC
            || src_desc.channels() != destination.desc.channels())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.resize requires device uint8 HWC tensors with matching channels");
        }
        if (src_desc.byteSize() > source.bytes_per_request)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.resize runtime source size exceeds buffer capacity");
        }

        const auto geometry = irt::resolvePreprocessGeometry(options_.preprocess, src_desc.width(), src_desc.height());
        if (options_.crop_to_input)
        {
            const auto *src = static_cast<const uint8_t *>(source.dataForRequest(context.request_index));
            auto *dst = static_cast<uint8_t *>(destination.dataForRequest(context.request_index));
            if (destination.desc.width() != options_.preprocess.input_width || destination.desc.height() != options_.preprocess.input_height
                || destination.desc.byteSize() > destination.bytes_per_request || !src || !dst)
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "cvcuda.resize crop_to_input requires matching output geometry and sufficient storage");
            requireStatus(irt::cvcuda::resizeRegion(src, dst, {src_desc.width(), src_desc.height()},
                {geometry.resized_width, geometry.resized_height}, {geometry.crop_left, geometry.crop_top, destination.desc.width(), destination.desc.height()},
                src_desc.channels(), preprocessInterpolation(options_.preprocess.interpolation), context.stream), "cvcuda.resizeRegion");
            return;
        }
        int        target_w = destination.desc.width();
        int        target_h = destination.desc.height();
        if (options_.preprocess.padding_mode == irt::PaddingMode::CenterCrop)
        {
            target_w = geometry.resized_width;
            target_h = geometry.resized_height;
        }
        const Shape      dst_shape{target_h, target_w, destination.desc.channels()};
        const TensorDesc dst_desc{TensorDataType::U8, TensorLayout::HWC, MemoryKind::DEVICE, dst_shape};
        if (dst_desc.byteSize() > destination.bytes_per_request)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.resize output %dx%d exceeds preallocated buffer capacity (%zu bytes)",
                                 target_w, target_h, destination.bytes_per_request);
        }

        requireStatus(
            irt::cvcuda::resize<uint8_t>(static_cast<const uint8_t *>(source.dataForRequest(context.request_index)),
                                         static_cast<uint8_t *>(destination.dataForRequest(context.request_index)),
                                         cv::Size(src_desc.width(), src_desc.height()),
                                         cv::Size(target_w, target_h), src_desc.channels(),
                                         preprocessInterpolation(options_.preprocess.interpolation), context.stream),
            "cvcuda.resize");
        if (dst_shape != destination.desc.shape)
        {
            context.setRuntimeShape(output_, dst_shape);
        }
    }

private:
    std::string   input_;
    std::string   output_;
    ResizeOptions options_;
};

class CvtColorOperator final : public IOperator
{
public:
    explicit CvtColorOperator(const NodeConfig &config)
        : options_(parameters<CvtColorOptions>(config, "cvcuda.cvt_color"))
    {
        if (config.inputs.size() != 1 || config.outputs.size() != 1)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.cvt_color requires exactly 1 input and 1 output");
        }
        options_.preprocess.validate();
        input_  = config.inputs.front();
        output_ = config.outputs.front();
    }

    OperatorContract contract() const override
    {
        return {ExecutionKind::CUDA, PipelineStage::CUDA_PREPROCESS, 1, 1, false, false, 0};
    }

    void execute(OperatorContext &context) override
    {
        const auto &source      = input(context, input_);
        auto       &destination = output(context, output_);
        const auto  src_desc    = context.effectiveDesc(input_, source);
        if (src_desc.memory_kind != MemoryKind::DEVICE || destination.desc.memory_kind != MemoryKind::DEVICE
            || src_desc.data_type != TensorDataType::U8 || destination.desc.data_type != TensorDataType::U8
            || src_desc.layout != TensorLayout::HWC || destination.desc.layout != TensorLayout::HWC
            || src_desc.channels() != irt::colorChannels(options_.preprocess.src_color)
            || destination.desc.channels() != irt::colorChannels(options_.preprocess.dst_color))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.cvt_color requires matching device uint8 HWC tensors and PreprocessSpec channels");
        }
        const bool exact_size
            = src_desc.width() == destination.desc.width() && src_desc.height() == destination.desc.height();
        if (src_desc.width() > destination.desc.width() || src_desc.height() > destination.desc.height()
            || (context.runtime_shapes == nullptr && !exact_size))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.cvt_color source %dx%d does not fit destination %dx%d", src_desc.width(),
                                 src_desc.height(), destination.desc.width(), destination.desc.height());
        }
        const Shape      dst_shape{src_desc.height(), src_desc.width(), destination.desc.channels()};
        const TensorDesc dst_desc{TensorDataType::U8, TensorLayout::HWC, MemoryKind::DEVICE, dst_shape};
        if (src_desc.byteSize() > source.bytes_per_request || dst_desc.byteSize() > destination.bytes_per_request)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.cvt_color runtime tensor size exceeds buffer capacity");
        }
        const int conversion = preprocessColorConversion(options_.preprocess.src_color, options_.preprocess.dst_color);
        if (conversion < 0)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.cvt_color requires distinct source and destination color formats");
        }
        requireStatus(irt::cvcuda::cvtColor<uint8_t>(
                          static_cast<const uint8_t *>(source.dataForRequest(context.request_index)),
                          static_cast<uint8_t *>(destination.dataForRequest(context.request_index)),
                          cv::Size(src_desc.width(), src_desc.height()), conversion, context.stream),
                      "cvcuda.cvtColor");
        if (!exact_size)
        {
            context.setRuntimeShape(output_, dst_shape);
        }
    }

private:
    std::string     input_;
    std::string     output_;
    CvtColorOptions options_;
};

class NormalizeOperator final : public IOperator
{
public:
    explicit NormalizeOperator(const NodeConfig &config)
        : options_(parameters<NormalizeOptions>(config, "cvcuda.normalize"))
    {
        if (config.inputs.size() != 1 || config.outputs.size() != 1)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.normalize requires exactly 1 input and 1 output");
        }
        options_.preprocess.validate();
        input_  = config.inputs.front();
        output_ = config.outputs.front();
    }

    OperatorContract contract() const override
    {
        return {ExecutionKind::CUDA, PipelineStage::CUDA_PREPROCESS, 1, 1, false, false, 0};
    }

    void execute(OperatorContext &context) override
    {
        const auto &source      = input(context, input_);
        auto       &destination = output(context, output_);
        const auto  src_desc    = context.effectiveDesc(input_, source);
        if (src_desc.memory_kind != MemoryKind::DEVICE || destination.desc.memory_kind != MemoryKind::DEVICE
            || src_desc.data_type != TensorDataType::U8 || destination.desc.data_type != TensorDataType::F32
            || src_desc.layout != TensorLayout::HWC || destination.desc.layout != TensorLayout::NCHW
            || src_desc.width() != destination.desc.width() || src_desc.height() != destination.desc.height()
            || src_desc.width() != options_.preprocess.input_width
            || src_desc.height() != options_.preprocess.input_height
            || src_desc.channels() != destination.desc.channels()
            || src_desc.channels() != options_.preprocess.input_channels
            || src_desc.channels() != irt::colorChannels(options_.preprocess.dst_color))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.normalize requires matching device uint8 HWC and float32 NCHW tensors");
        }
        if (src_desc.byteSize() > source.bytes_per_request)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.normalize runtime source size exceeds buffer capacity");
        }
        requireStatus(irt::cvcuda::normalize(static_cast<const uint8_t *>(source.dataForRequest(context.request_index)),
                                             static_cast<float *>(destination.dataForRequest(context.request_index)),
                                             cv::Size(src_desc.width(), src_desc.height()), src_desc.channels(),
                                             options_.preprocess.mean.data(), options_.preprocess.stddev.data(),
                                             options_.preprocess.scale, context.stream),
                      "cvcuda.normalize");
    }

private:
    std::string      input_;
    std::string      output_;
    NormalizeOptions options_;
};

class LetterBoxOperator final : public IOperator
{
public:
    explicit LetterBoxOperator(const NodeConfig &config)
    {
        if (config.inputs.size() != 1 || config.outputs.size() != 1)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.letterbox requires exactly 1 input and 1 output");
        }
        if (config.parameters.has_value())
        {
            options_ = parameters<LetterBoxOptions>(config, "cvcuda.letterbox");
        }
        input_  = config.inputs.front();
        output_ = config.outputs.front();
    }

    OperatorContract contract() const override
    {
        return {ExecutionKind::CUDA, PipelineStage::CUDA_PREPROCESS, 1, 1, false, false, 0};
    }

    void execute(OperatorContext &context) override
    {
        const auto &source      = input(context, input_);
        auto       &destination = output(context, output_);
        const auto  src_desc    = context.effectiveDesc(input_, source);
        if (src_desc.memory_kind != MemoryKind::DEVICE || destination.desc.memory_kind != MemoryKind::DEVICE
            || src_desc.data_type != TensorDataType::U8 || destination.desc.data_type != TensorDataType::F32
            || src_desc.layout != TensorLayout::HWC || destination.desc.layout != TensorLayout::NCHW
            || src_desc.channels() != destination.desc.channels())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.letterbox requires device uint8 HWC and float32 NCHW tensors");
        }
        if (src_desc.channels() != irt::colorChannels(options_.preprocess.src_color)
            || destination.desc.channels() != irt::colorChannels(options_.preprocess.dst_color))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.letterbox tensor channels do not match PreprocessSpec");
        }
        if (src_desc.byteSize() > source.bytes_per_request)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "cvcuda.letterbox runtime source size exceeds buffer capacity");
        }
        requireStatus(irt::cvcuda::letterBox(
                          static_cast<const uint8_t *>(source.dataForRequest(context.request_index)),
                          static_cast<float *>(destination.dataForRequest(context.request_index)),
                          cv::Size(src_desc.width(), src_desc.height()),
                          cv::Size(destination.desc.width(), destination.desc.height()), src_desc.channels(),
                          options_.preprocess, context.stream),
                      "cvcuda.letterBox");
    }

private:
    std::string input_;
    std::string output_;
    LetterBoxOptions options_{};
};

void registerOrThrow(OperatorRegistry &registry, const char *type, OperatorContract contract,
                     OperatorCreator creator, OperatorValidator validator = nullptr)
{
    if (!registry.registerCreator(type, contract, std::move(creator), std::move(validator)))
    {
        throw irt::Exception(irt::Status::INVALID_OPERATION, "Failed to register pipeline operator: %s", type);
    }
}

} // namespace

void registerBuiltinOperators(OperatorRegistry &registry)
{
    registerOrThrow(
        registry, "cpu.copy_image",
        OperatorContract{ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 0, 1, false, false, 0},
        [](const NodeConfig &config) { return std::make_unique<CpuImageCopyOperator>(config); },
        [](const NodeConfig &config)
        {
        if (!config.inputs.empty() || config.outputs.size() != 1)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "cpu.copy_image requires 0 inputs and exactly 1 output");
            }
        });

    registerOrThrow(
        registry, "cpu.image_to_tensor",
        OperatorContract{ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 0, 1, false, false, 0},
        [](const NodeConfig &config) { return std::make_unique<CpuImageToTensorOperator>(config); },
        [](const NodeConfig &config)
        {
            if (!config.inputs.empty() || config.outputs.size() != 1)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "cpu.image_to_tensor requires 0 inputs and exactly 1 output");
            }
            if (config.parameters.has_value())
            {
                parameters<CpuImageToTensorOptions>(config, "cpu.image_to_tensor");
            }
        });

    registerOrThrow(
        registry, "cpu.copy_tensor",
        OperatorContract{ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 0, 1, false, false, 0},
        [](const NodeConfig &config) { return std::make_unique<CpuCopyTensorOperator>(config); },
        [](const NodeConfig &config)
        {
            if (!config.inputs.empty() || config.outputs.size() != 1)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "cpu.copy_tensor requires 0 inputs and exactly 1 output");
            }
            const auto &options = parameters<CpuCopyTensorOptions>(config, "cpu.copy_tensor");
            if (options.input_name.empty())
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "cpu.copy_tensor requires a non-empty input_name");
            }
        });

    registerOrThrow(
        registry, "cpu.copy_typed_tensor",
        OperatorContract{ExecutionKind::CPU, PipelineStage::CPU_PREPROCESS, 0, 1, false, false, 0},
        [](const NodeConfig &config) { return std::make_unique<CpuCopyTypedTensorOperator>(config); },
        [](const NodeConfig &config)
        {
            if (!config.inputs.empty() || config.outputs.size() != 1)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "cpu.copy_typed_tensor requires 0 inputs and exactly 1 output");
            }
            const auto &options = parameters<CpuCopyTypedTensorOptions>(config, "cpu.copy_typed_tensor");
            if (options.input_name.empty())
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "cpu.copy_typed_tensor requires a non-empty input_name");
            }
        });

    registerOrThrow(
        registry, "cuda.upload",
        OperatorContract{ExecutionKind::CUDA, PipelineStage::H2D, 1, 1, false, false, 0},
        [](const NodeConfig &config) { return std::make_unique<UploadOperator>(config); },
        [](const NodeConfig &config)
        {
            if (config.inputs.size() != 1 || config.outputs.size() != 1)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "cuda.upload requires exactly 1 input and 1 output");
            }
        });

    registerOrThrow(
        registry, "cuda.center_crop",
        OperatorContract{ExecutionKind::CUDA, PipelineStage::CUDA_PREPROCESS, 1, 1, false, false, 0},
        [](const NodeConfig &config) { return std::make_unique<CenterCropOperator>(config); },
        [](const NodeConfig &config)
        {
            if (config.inputs.size() != 1 || config.outputs.size() != 1)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "cuda.center_crop requires exactly 1 input and 1 output");
            }
            const auto &options = parameters<CenterCropOptions>(config, "cuda.center_crop");
            options.preprocess.validate();
            if (options.preprocess.padding_mode != irt::PaddingMode::CenterCrop)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "cuda.center_crop requires CenterCrop padding mode");
            }
        });

    registerOrThrow(
        registry, "cvcuda.resize",
        OperatorContract{ExecutionKind::CUDA, PipelineStage::CUDA_PREPROCESS, 1, 1, false, false, 0},
        [](const NodeConfig &config) { return std::make_unique<ResizeOperator>(config); },
        [](const NodeConfig &config)
        {
            if (config.inputs.size() != 1 || config.outputs.size() != 1)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "cvcuda.resize requires exactly 1 input and 1 output");
            }
            if (config.parameters.has_value())
            {
                resizeOptions(config);
            }
        });

    registerOrThrow(
        registry, "cvcuda.cvt_color",
        OperatorContract{ExecutionKind::CUDA, PipelineStage::CUDA_PREPROCESS, 1, 1, false, false, 0},
        [](const NodeConfig &config) { return std::make_unique<CvtColorOperator>(config); },
        [](const NodeConfig &config)
        {
            if (config.inputs.size() != 1 || config.outputs.size() != 1)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "cvcuda.cvt_color requires exactly 1 input and 1 output");
            }
            if (config.parameters.has_value())
            {
                parameters<CvtColorOptions>(config, "cvcuda.cvt_color");
            }
        });

    registerOrThrow(
        registry, "cvcuda.normalize",
        OperatorContract{ExecutionKind::CUDA, PipelineStage::CUDA_PREPROCESS, 1, 1, false, false, 0},
        [](const NodeConfig &config) { return std::make_unique<NormalizeOperator>(config); },
        [](const NodeConfig &config)
        {
            if (config.inputs.size() != 1 || config.outputs.size() != 1)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "cvcuda.normalize requires exactly 1 input and 1 output");
            }
            parameters<NormalizeOptions>(config, "cvcuda.normalize");
        });

    registerOrThrow(
        registry, "cvcuda.letterbox",
        OperatorContract{ExecutionKind::CUDA, PipelineStage::CUDA_PREPROCESS, 1, 1, false, false, 0},
        [](const NodeConfig &config) { return std::make_unique<LetterBoxOperator>(config); },
         [](const NodeConfig &config)
         {
             if (config.inputs.size() != 1 || config.outputs.size() != 1)
             {
                 throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                      "cvcuda.letterbox requires exactly 1 input and 1 output");
             }
             const auto &options = parameters<LetterBoxOptions>(config, "cvcuda.letterbox");
             options.preprocess.validate();
         });
}

} // namespace irt::engine
