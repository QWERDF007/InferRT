#include <inferrt/cvcuda/ImagePreprocess.hpp>
#include <inferrt/model/ImagePreprocessor.hpp>
#include <inferrt/model/SAMPreprocess.hpp>
#include <inferrt/model/Utils.hpp>
#include <inferrt/vision/CpuImagePreprocessor.hpp>

#include <cstring>

namespace irt::model {
PreprocessSpec samImagePreprocessSpec(int input_width, int input_height, SAMImageResizeMode mode)
{
    irt::PreprocessSpec spec;
    spec.input_width       = input_width;
    spec.input_height      = input_height;
    spec.input_channels    = 3;
    spec.source_channels   = 3;
    spec.src_color         = irt::ColorFormat::BGR;
    spec.dst_color         = irt::ColorFormat::RGB;
    spec.interpolation     = irt::Interpolation::Linear;
    spec.output_layout     = irt::TensorLayout::CHW;
    spec.output_dtype      = irt::TensorDataType::F32;
    spec.padding_alignment = irt::PaddingAlignment::TopLeft;

    if (mode == SAMImageResizeMode::StretchSquare)
    {
        spec.padding_mode = irt::PaddingMode::DirectResize;
        spec.mean         = {0.485F, 0.456F, 0.406F};
        spec.stddev       = {0.229F, 0.224F, 0.225F};
        spec.scale        = 1.0F / 255.0F;
    }
    else if (mode == SAMImageResizeMode::ResizeLongestSide)
    {
        spec.padding_mode        = irt::PaddingMode::Letterbox;
        spec.pad_after_normalize = true;
        spec.mean                = {123.675F, 116.28F, 103.53F};
        spec.stddev              = {58.395F, 57.12F, 57.375F};
        spec.scale               = 1.0F;
    }
    else
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported SAMImagePredictor resize mode");
    }
    return spec;
}

ImagePreprocessor::ImagePreprocessor() = default;

ImagePreprocessor::~ImagePreprocessor()
{
    reset();
}

void ImagePreprocessor::reset() noexcept
{
    if (uploaded_)
    {
        int previous = -1;
        cudaGetDevice(&previous);
        cudaSetDevice(device_);
        cudaStreamSynchronize(stream_);
        if (mask_uploaded_)
            cudaEventDestroy(mask_uploaded_);
        mask_uploaded_ = nullptr;
        cudaEventDestroy(uploaded_);
        uploaded_ = nullptr;
        mask_.reset();
        mask_staging_.reset();
        staging_.reset();
        width_ = height_ = channels_ = 0;
        source_.reset();
        work_.reset();
        result_.reset();
        if (previous >= 0 && previous != device_)
            cudaSetDevice(previous);
    }
}

void ImagePreprocessor::upload(const cv::Mat &im, cudaStream_t stream)
{
    uploadImage(im, stream, false);
}

void ImagePreprocessor::uploadPinned(const cv::Mat &im, cudaStream_t stream)
{
    uploadImage(im, stream, true);
}

void ImagePreprocessor::uploadImage(const cv::Mat &im, cudaStream_t stream, bool pinned)
{
    if (im.empty() || im.depth() != CV_8U || (im.channels() != 1 && im.channels() != 3 && im.channels() != 4))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected U8 image with 1, 3 or 4 channels");
    int device;
    checkCuda(cudaGetDevice(&device), "Resolve preprocessing device");
    if (uploaded_ && (device != device_ || stream != stream_))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Image staging belongs to a different device or stream");
    const int    w = im.cols, h = im.rows, ch = im.channels();
    const size_t row = size_t(w) * ch, bytes = checkedSizeMul(row, size_t(h), "Source bytes");
    try
    {
        if (!uploaded_)
        {
            checkCuda(cudaEventCreateWithFlags(&uploaded_, cudaEventDisableTiming | cudaEventBlockingSync),
                      "Create image upload fence");
            device_ = device;
            stream_ = stream;
        }
        else if (!pinned)
            checkCuda(cudaEventSynchronize(uploaded_), "Reuse pinned upload storage");
        reserve(source_, bytes, TensorDataType::U8);
        if (pinned)
        {
            checkCuda(cudaMemcpy2DAsync(source_.data(), row, im.data, im.step, row, h, cudaMemcpyHostToDevice, stream_),
                      "Upload pinned image");
        }
        else
        {
            reserve(staging_, bytes, TensorDataType::U8);
            if (im.isContinuous())
                std::memcpy(staging_.data(), im.data, bytes);
            else
                for (int y = 0; y < h; ++y)
                    std::memcpy(static_cast<uint8_t *>(staging_.data()) + y * row, im.ptr(y), row);
            checkCuda(cudaMemcpyAsync(source_.data(), staging_.data(), bytes, cudaMemcpyHostToDevice, stream_),
                      "Upload image");
            checkCuda(cudaEventRecord(uploaded_, stream_), "Fence image upload");
        }
        width_    = w;
        height_   = h;
        channels_ = ch;
    }
    catch (...)
    {
        reset();
        throw;
    }
}

const float *ImagePreprocessor::uploadMask(std::span<const float> mask)
{
    if (!uploaded_ || mask.empty())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "A mask requires an uploaded source image");
    if (!mask_uploaded_)
        checkCuda(cudaEventCreateWithFlags(&mask_uploaded_, cudaEventDisableTiming | cudaEventBlockingSync),
                  "Create mask upload fence");
    else
        checkCuda(cudaEventSynchronize(mask_uploaded_), "Reuse mask staging");
    reserve(mask_staging_, mask.size(), TensorDataType::F32);
    reserve(mask_, mask.size(), TensorDataType::F32);
    std::memcpy(mask_staging_.data(), mask.data(), mask.size_bytes());
    checkCuda(cudaMemcpyAsync(mask_.data(), mask_staging_.data(), mask.size_bytes(), cudaMemcpyHostToDevice, stream_),
              "Upload mask");
    checkCuda(cudaEventRecord(mask_uploaded_, stream_), "Fence mask upload");
    return static_cast<const float *>(mask_.data());
}

void ImagePreprocessor::render(const PreprocessSpec &spec, float *dst, size_t elements)
{
    if (channels_ != colorChannels(spec.src_color))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Source color channels mismatch");
    reserve(work_, cvcuda::imagePreprocessWorkspaceBytes(spec, width_, height_), TensorDataType::U8);
    cvcuda::preprocessImage({static_cast<const uint8_t *>(source_.data()), width_, height_, size_t(width_) * channels_},
                            spec, dst, elements, work_.data(), work_.sizeBytes(), stream_);
}

void ImagePreprocessor::renderView(cv::Rect roi, cv::Rect content, const PreprocessSpec &spec, const float *mask,
                                   float keep, float *dst, size_t elements)
{
    if (channels_ != colorChannels(spec.src_color) || roi.empty() || (roi & cv::Rect(0, 0, width_, height_)) != roi)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid source region or color format");
    const size_t pitch  = size_t(width_) * channels_;
    const auto  *origin = static_cast<const uint8_t *>(source_.data()) + roi.y * pitch + size_t(roi.x) * channels_;
    reserve(work_, cvcuda::imagePreprocessWorkspaceBytes(spec, roi.width, roi.height, true), TensorDataType::U8);
    cvcuda::preprocessView({origin, roi.width, roi.height, pitch}, spec, content.x, content.y, content.width,
                           content.height, mask, keep, dst, elements, work_.data(), work_.sizeBytes(), stream_);
}

std::vector<float> ImagePreprocessor::toHost(const cv::Mat &image, const PreprocessSpec &spec, int device)
{
    if (spec.backend == PreprocessBackend::CPU)
    {
        if (!cpu_ || cpu_->spec() != spec)
            cpu_ = std::make_unique<vision::CpuImagePreprocessor>(spec);
        std::vector<float> tensor(
            checkedSizeMul(checkedSizeMul(size_t(spec.input_width), size_t(spec.input_height), "Output pixels"),
                           size_t(spec.input_channels), "Output elements"));
        cpu_->write(image, tensor.data(), tensor.size());
        return tensor;
    }
    setCudaDevice(device);
    upload(image, nullptr);
    spec.validate();
    const auto count
        = checkedSizeMul(checkedSizeMul(size_t(spec.input_width), size_t(spec.input_height), "Output pixels"),
                         size_t(spec.input_channels), "Output elements");
    reserve(result_, count, TensorDataType::F32);
    render(spec, static_cast<float *>(result_.data()), count);
    std::vector<float> out(count);
    checkCuda(cudaMemcpyAsync(out.data(), result_.data(), result_.sizeBytes(), cudaMemcpyDeviceToHost, nullptr),
              "Download prepared image");
    checkCuda(cudaStreamSynchronize(nullptr), "Wait for prepared host image");
    return out;
}
} // namespace irt::model
