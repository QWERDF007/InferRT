/**
 * @file SAMImagePredictor.cpp
 * @brief SAMImagePredictor implementation.
 */

#include <CudaDeviceScope.hpp>
#include <SAMStages.hpp>
#include <cuda_runtime_api.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/core/Tensor.hpp>
#include <inferrt/features/SAMImagePredictor.hpp>
#include <inferrt/model/Buffers.hpp>
#include <inferrt/model/IModel.h>
#include <inferrt/model/ImagePreprocessor.hpp>
#include <inferrt/model/ModelFactory.h>
#include <inferrt/model/Utils.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <utility>

namespace fs = std::filesystem;

namespace irt::features {
namespace {

using irt::model::checkCuda;
using irt::model::DeviceBuffer;

constexpr std::array<const char *, 5> kSamInputNames{
    "image", "point_coords", "point_labels", "mask_input", "has_mask_input",
};

struct PreprocessedSAMImage
{
    std::vector<float> tensor;             ///< 预处理后的 1x3xHxW 输入张量。
    int                original_width{0};  ///< 原图宽度。
    int                original_height{0}; ///< 原图高度。
    int                resized_width{0};   ///< padding 前或拉伸后的图像宽度。
    int                resized_height{0};  ///< padding 前或拉伸后的图像高度。
};

/**
 * @brief 判断模型后端是否为 TensorRT。
 * @param backend 模型后端。
 * @return 使用 TensorRT 时返回 true。
 */
bool usesTensorRt(const irt::model::ModelRuntime &runtime) noexcept
{
    return runtime.backend() == irt::model::ModelRuntime::Backend::TensorRT;
}

/**
 * @brief 校验 SAMImagePredictor 配置。
 * @param config 待校验配置。
 */
void validateConfig(const SAMImagePredictorConfig &config)
{
    if (config.model_name.empty())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "SAMImagePredictor model_name must not be empty");
    }

    config.model_runtime.validate();

    switch (config.model_precision)
    {
    case irt::model::ModelPrecision::FP32:
    case irt::model::ModelPrecision::FP16:
        break;
    default:
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported SAMImagePredictor model precision");
    }

    switch (config.resize_mode)
    {
    case SAMImageResizeMode::ResizeLongestSide:
    case SAMImageResizeMode::StretchSquare:
        break;
    default:
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported SAMImagePredictor resize mode");
    }
}

/**
 * @brief 校验 SAM mask 后处理选项。
 * @param options 待校验后处理选项。
 */
void validateOptions(const SAMImagePredictOptions &options)
{
    if (options.max_hole_area < 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "SAM max_hole_area must be >= 0");
    }
    if (options.max_sprinkle_area < 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "SAM max_sprinkle_area must be >= 0");
    }
    switch (options.mask_output_mode)
    {
    case SAMMaskOutputMode::Single:
    case SAMMaskOutputMode::Multimask:
    case SAMMaskOutputMode::All:
        break;
    default:
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported SAM mask output mode");
    }
}

std::string shapeToCsv(const irt::Shape &shape)
{
    std::string result;
    for (size_t i = 0; i < shape.rank(); ++i)
    {
        if (i > 0)
            result += ',';
        result += std::to_string(shape[i]);
    }
    return result;
}

/**
 * @brief 校验 SAM 图像输入张量形状。
 * @param shape 图像输入张量形状。
 */
void validateImageInputShape(const irt::Shape &shape)
{
    if (shape.rank() != 4 || shape[0] != 1 || shape[1] != 3 || shape[2] <= 0 || shape[3] <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "SAMImagePredictor expects image input shape 1x3xHxW, got %s",
                             shapeToCsv(shape).c_str());
    }
    if (shape[2] != shape[3])
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "SAMImagePredictor expects square image input, got %s",
                             shapeToCsv(shape).c_str());
    }
}

/**
 * @brief 校验 SAM prompt 输入张量形状。
 * @param shape prompt 输入张量形状。
 * @param name 输入张量名称。
 */
void validatePromptInputShape(const irt::Shape &shape, const char *name)
{
    if (shape.rank() != 4 || shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0 || shape[3] <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "SAM input %s has unsupported shape %s", name,
                             shapeToCsv(shape).c_str());
    }
}

/**
 * @brief 使用 SAM/SAM2 对应规则预处理图像。
 * @param image OpenCV BGR 输入图像。
 * @param input_height 模型输入高度。
 * @param input_width 模型输入宽度。
 * @param mode 图像缩放模式。
 * @return 预处理后的输入张量和几何信息。
 */
PreprocessedSAMImage preprocessImage(const cv::Mat &image, int input_height, int input_width, SAMImageResizeMode mode,
                                     irt::PreprocessBackend backend, irt::model::ImagePreprocessor &preparer,
                                     DeviceBuffer &device_input, bool device_model, int device, cudaStream_t stream)
{
    PreprocessedSAMImage output;
    output.original_width  = image.cols;
    output.original_height = image.rows;

    auto spec             = irt::model::samImagePreprocessSpec(input_width, input_height, mode);
    spec.backend          = backend;
    const auto geometry   = irt::resolvePreprocessGeometry(spec, image.cols, image.rows);
    output.resized_width  = geometry.resized_width;
    output.resized_height = geometry.resized_height;
    if (device_model && backend == irt::PreprocessBackend::CUDA)
    {
        preparer.upload(image, stream);
        device_input.resize(size_t(input_height) * input_width * 3, irt::TensorDataType::F32);
        preparer.render(spec, static_cast<float *>(device_input.data()), device_input.size());
    }
    else
        output.tensor = preparer.toHost(image, spec, device);
    return output;
}

/**
 * @brief 将 prompt 坐标映射到预处理后图像坐标系。
 * @param value 原始 prompt 坐标值。
 * @param original_size 原图对应方向尺寸。
 * @param resized_size 预处理后对应方向尺寸。
 * @param mode prompt 坐标解释方式。
 * @return 预处理后图像坐标。
 */
float scaleCoordinate(float value, int original_size, int resized_size, SAMPromptCoordinateMode mode)
{
    if (mode == SAMPromptCoordinateMode::NormalizedImage)
    {
        return value * static_cast<float>(resized_size);
    }
    return value * static_cast<float>(resized_size) / static_cast<float>(std::max(1, original_size));
}

/**
 * @brief 构造 SAM point_coords 输入。
 * @param prompt 用户 prompt。
 * @param image 预处理图像几何信息。
 * @param max_points 模型支持的最大点数量。
 * @return 扁平化 point_coords 数组，逻辑形状为 1xmax_pointsx2x1。
 */
std::vector<float> makePointCoords(const SAMImagePrompt &prompt, const PreprocessedSAMImage &image, int max_points)
{
    if (max_points <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "SAM max point count must be positive");
    }
    std::vector<float> coords(irt::checkedSizeMul(static_cast<size_t>(max_points), 2U, "SAM point coordinates"), 0.0F);
    int                index = 0;

    auto add_point = [&](float x, float y)
    {
        if (index >= max_points)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "SAM prompt has more than %d points", max_points);
        }
        coords[static_cast<size_t>(index) * 2]
            = scaleCoordinate(x, image.original_width, image.resized_width, prompt.coordinate_mode);
        coords[static_cast<size_t>(index) * 2 + 1]
            = scaleCoordinate(y, image.original_height, image.resized_height, prompt.coordinate_mode);
        ++index;
    };

    if (prompt.box)
    {
        add_point(prompt.box->x1, prompt.box->y1);
        add_point(prompt.box->x2, prompt.box->y2);
    }

    for (const auto &point : prompt.points)
    {
        add_point(point.x, point.y);
    }

    return coords;
}

/**
 * @brief 构造 SAM point_labels 输入。
 * @param prompt 用户 prompt。
 * @param max_points 模型支持的最大点数量。
 * @return 扁平化 point_labels 数组，逻辑形状为 1xmax_pointsx1x1。
 */
std::vector<float> makePointLabels(const SAMImagePrompt &prompt, int max_points)
{
    std::vector<float> labels(static_cast<size_t>(max_points), -1.0F);
    int                index = 0;

    auto add_label = [&](int label)
    {
        if (index >= max_points)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "SAM prompt has more than %d points", max_points);
        }
        labels[static_cast<size_t>(index)] = static_cast<float>(label);
        ++index;
    };

    if (prompt.box)
    {
        add_label(2);
        add_label(3);
    }

    for (const auto &point : prompt.points)
    {
        add_label(point.label);
    }

    return labels;
}

/**
 * @brief mask 输出模式对应的通道切片。
 */
struct MaskChannelSlice
{
    int offset{0}; ///< 起始 mask 通道。
    int count{0};  ///< 输出 mask 通道数。
};

/**
 * @brief 根据输出模式解析 mask 通道切片。
 *        Single: 取第 0 个通道; Multimask: 取第 1-3 个通道; All: 取所有通道
 *
 * @param mask_count 模型实际输出的 mask 通道数。
 * @param mode 已解析的输出模式。
 * @return 需要保留的通道切片。
 */
MaskChannelSlice resolveMaskChannelSlice(int mask_count, SAMMaskOutputMode mode)
{
    if (mask_count <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "SAM mask_count must be positive");
    }

    switch (mode)
    {
    case SAMMaskOutputMode::Single:
        if (mask_count == 1 || mask_count >= 4)
        {
            return {0, 1};
        }
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "SAM single-mask output requires a 4-mask raw model output; rebuild the SAM engine");
    case SAMMaskOutputMode::Multimask:
        if (mask_count >= 4)
        {
            return {1, 3};
        }
        if (mask_count == 3)
        {
            return {0, 3};
        }
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "SAM multimask output requires at least 3 masks, got %d", mask_count);
    case SAMMaskOutputMode::All:
        return {0, mask_count};
    default:
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported SAM mask output mode");
    }
}

/**
 * @brief 复制指定 mask 通道范围。
 *        Single: 取第 0 个通道; Multimask: 取第 1-3 个通道; All: 取所有通道
 */
std::vector<float> selectMaskChannels(const std::vector<float> &values, int source_count, int height, int width,
                                      MaskChannelSlice slice)
{
    if (slice.offset < 0 || slice.count <= 0 || slice.offset > source_count - slice.count)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Invalid SAM mask channel slice offset=%d count=%d",
                             slice.offset, slice.count);
    }
    if (height <= 0 || width <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "SAM mask plane dimensions must be positive");
    }
    const size_t plane_size
        = irt::checkedSizeMul(static_cast<size_t>(height), static_cast<size_t>(width), "SAM mask plane");
    const size_t expected = irt::checkedSizeMul(static_cast<size_t>(source_count), plane_size, "SAM mask tensor");
    if (values.size() != expected)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "SAM low_res_masks has %zu values, expected %zu",
                             values.size(), expected);
    }

    const size_t selected_size
        = irt::checkedSizeMul(static_cast<size_t>(slice.count), plane_size, "SAM selected mask tensor");
    std::vector<float> selected(selected_size);
    const auto         first = values.begin()
                     + static_cast<std::ptrdiff_t>(
                           irt::checkedSizeMul(static_cast<size_t>(slice.offset), plane_size, "SAM mask offset"));
    const auto last = first + static_cast<std::ptrdiff_t>(selected_size);
    std::copy(first, last, selected.begin());
    return selected;
}

/**
 * @brief 复制指定 mask 通道对应的 IoU 预测。
 */
std::vector<float> selectIouChannels(const std::vector<float> &values, int source_count, MaskChannelSlice slice)
{
    if (values.empty())
    {
        return {};
    }
    if (slice.offset < 0 || slice.count <= 0 || slice.offset + slice.count > source_count)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Invalid SAM IoU channel slice offset=%d count=%d",
                             slice.offset, slice.count);
    }
    if (static_cast<int>(values.size()) < source_count)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "SAM iou_predictions has %zu values, expected >= %d",
                             values.size(), source_count);
    }

    std::vector<float> selected(static_cast<size_t>(slice.count));
    const auto         first = values.begin() + slice.offset;
    const auto         last  = first + slice.count;
    std::copy(first, last, selected.begin());
    return selected;
}

/**
 * @brief 校验 SAM mask 输出张量形状。
 * @param dims 输出张量形状。
 * @param name 输出张量名称。
 */
void validateOutputMaskShape(const irt::Shape &shape, const char *name)
{
    if (shape.rank() != 4 || shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0 || shape[3] <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "SAM output %s must be 1xCxHxW, got %s", name,
                             shapeToCsv(shape).c_str());
    }
}

/**
 * @brief 将指定连通域对应的像素写成替换值。
 * @param values 待修改的 logits 图。
 * @param labels 连通域标签图。
 * @param component 连通域编号。
 * @param replacement 替换后的 logits 值。
 */
void setComponentPixels(cv::Mat &values, const cv::Mat &labels, int component, float replacement)
{
    for (int y = 0; y < values.rows; ++y)
    {
        auto       *value_row = values.ptr<float>(y);
        const auto *label_row = labels.ptr<int>(y);
        for (int x = 0; x < values.cols; ++x)
        {
            if (label_row[x] == component)
            {
                value_row[x] = replacement;
            }
        }
    }
}

/**
 * @brief 按面积阈值修改低分辨率 mask 中的小连通域。
 * @param values 待修改的 logits 图。
 * @param source 用于计算连通域的原始 logits 图。
 * @param foreground 为 true 时处理前景噪点，为 false 时处理背景洞。
 * @param max_area 最大连通域面积，0 表示不处理。
 * @param threshold 前景/背景划分阈值。
 * @param replacement 替换后的 logits 值。
 */
void applyComponentEdit(cv::Mat &values, const cv::Mat &source, bool foreground, int max_area, float threshold,
                        float replacement)
{
    if (max_area <= 0)
    {
        return;
    }

    cv::Mat mask(source.rows, source.cols, CV_8UC1);
    for (int y = 0; y < source.rows; ++y)
    {
        const auto *src_row  = source.ptr<float>(y);
        auto       *mask_row = mask.ptr<std::uint8_t>(y);
        for (int x = 0; x < source.cols; ++x)
        {
            const bool selected = foreground ? (src_row[x] > threshold) : (src_row[x] <= threshold);
            mask_row[x]         = selected ? 255U : 0U;
        }
    }

    cv::Mat   labels;
    cv::Mat   stats;
    cv::Mat   centroids;
    const int components = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
    for (int component = 1; component < components; ++component)
    {
        const int area = stats.at<int>(component, cv::CC_STAT_AREA);
        if (area <= max_area)
        {
            setComponentPixels(values, labels, component, replacement);
        }
    }
}

/**
 * @brief 对低分辨率 mask logits 执行小洞填充和小噪点移除。
 * @param masks 待原地修改的低分辨率 logits，按 CxHxW 排列。
 * @param mask_count mask 数量。
 * @param height 低分辨率 logits 高度。
 * @param width 低分辨率 logits 宽度。
 * @param options mask 后处理选项。
 */
void applyLowResMaskCleanup(std::vector<float> &masks, int mask_count, int height, int width,
                            const SAMImagePredictOptions &options)
{
    if (options.max_hole_area <= 0 && options.max_sprinkle_area <= 0)
    {
        return;
    }

    const size_t plane_size
        = irt::checkedSizeMul(static_cast<size_t>(height), static_cast<size_t>(width), "SAM cleanup mask plane");
    for (int mask_index = 0; mask_index < mask_count; ++mask_index)
    {
        auto   *data = masks.data() + static_cast<size_t>(mask_index) * plane_size;
        cv::Mat values(height, width, CV_32FC1, data);
        cv::Mat original = values.clone();

        applyComponentEdit(values, original, false, options.max_hole_area, options.mask_threshold,
                           options.mask_threshold + 10.0F);
        applyComponentEdit(values, original, true, options.max_sprinkle_area, options.mask_threshold,
                           options.mask_threshold - 10.0F);
    }
}

/**
 * @brief 将低分辨率 logits 双线性 resize 到原图尺寸。
 * @param low_res_masks 低分辨率 logits，按 CxHxW 排列。
 * @param mask_count mask 数量。
 * @param low_res_height 低分辨率 logits 高度。
 * @param low_res_width 低分辨率 logits 宽度。
 * @param geometry 后处理几何信息。
 * @return 原图尺寸 logits，按 CxHxW 排列。
 */
std::vector<float> resizeMasks(const std::vector<float> &low_res_masks, int mask_count, int low_res_height,
                               int low_res_width, const SAMMaskPostprocessGeometry &geometry)
{
    const size_t output_plane
        = irt::checkedSizeMul(static_cast<size_t>(geometry.original_height),
                              static_cast<size_t>(geometry.original_width), "SAM output mask plane");
    const size_t output_size = irt::checkedSizeMul(static_cast<size_t>(mask_count), output_plane, "SAM output masks");
    std::vector<float> output(output_size);
    const size_t       low_res_plane = irt::checkedSizeMul(static_cast<size_t>(low_res_height),
                                                           static_cast<size_t>(low_res_width), "SAM low-res mask plane");

    for (int mask_index = 0; mask_index < mask_count; ++mask_index)
    {
        const auto *mask_data = low_res_masks.data() + static_cast<size_t>(mask_index) * low_res_plane;
        cv::Mat     low_res(low_res_height, low_res_width, CV_32FC1, const_cast<float *>(mask_data));
        cv::Mat     resized;

        if (geometry.resize_mode == SAMImageResizeMode::StretchSquare)
        {
            cv::resize(low_res, resized, cv::Size(geometry.original_width, geometry.original_height), 0, 0,
                       cv::INTER_LINEAR);
        }
        else if (geometry.resize_mode == SAMImageResizeMode::ResizeLongestSide)
        {
            cv::Mat padded;
            cv::resize(low_res, padded, cv::Size(geometry.model_width, geometry.model_height), 0, 0, cv::INTER_LINEAR);
            const int crop_width  = std::min(geometry.resized_width, geometry.model_width);
            const int crop_height = std::min(geometry.resized_height, geometry.model_height);
            cv::Mat   cropped     = padded(cv::Rect(0, 0, crop_width, crop_height));
            cv::resize(cropped, resized, cv::Size(geometry.original_width, geometry.original_height), 0, 0,
                       cv::INTER_LINEAR);
        }
        else
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "SAM postprocess geometry must resolve resize mode");
        }

        const auto *resized_data = resized.ptr<float>(0);
        std::copy(resized_data, resized_data + output_plane,
                  output.begin() + static_cast<std::ptrdiff_t>(mask_index) * static_cast<std::ptrdiff_t>(output_plane));
    }
    return output;
}

} // namespace

namespace {
using irt::model::IModel;
using irt::model::internal::CudaDeviceScope;

void require(bool condition, const char *message)
{
    if (!condition)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "%s", message);
}

void validatePrompt(const SAMImagePrompt &prompt, const SAMImagePredictOptions &options)
{
    validateOptions(options);
    require(std::isfinite(options.mask_threshold), "Non-finite SAM mask threshold");
    auto validate = [&](float x, float y)
    {
        require(std::isfinite(x) && std::isfinite(y), "Expected finite SAM prompt coordinates");
        if (prompt.coordinate_mode == SAMPromptCoordinateMode::NormalizedImage)
            require(x >= 0 && x <= 1 && y >= 0 && y <= 1, "Expected normalized SAM coordinates in [0,1]");
    };
    if (prompt.box)
    {
        const auto &b = *prompt.box;
        validate(b.x1, b.y1);
        validate(b.x2, b.y2);
        require(b.x1 < b.x2 && b.y1 < b.y2, "Expected a non-empty SAM box");
    }
    for (const auto &p : prompt.points)
    {
        validate(p.x, p.y);
        require(p.label == 0 || p.label == 1, "Expected SAM point label 0 or 1");
    }
    for (float value : prompt.mask_input) require(std::isfinite(value), "Non-finite SAM mask input");
}

struct Port
{
    std::vector<float> host;
    DeviceBuffer       device;

    void allocate(size_t count, bool gpu)
    {
        host.resize(count);
        if (gpu)
            device.resize(count, TensorDataType::F32);
    }

    BufferView view(const std::string &name)
    {
        if (device.size())
            return BufferView::fromBytes(device.data(), device.sizeBytes(), MemoryKind::DEVICE, name);
        return BufferView::fromBytes(host.data(), host.size() * sizeof(float), MemoryKind::HOST, name);
    }
};

struct EncodedFrame
{
    explicit EncodedFrame(int device)
        : device(device)
    {
    }

    ~EncodedFrame()
    {
        CudaDeviceScope scope(device, CudaDeviceScope::Cleanup{});
        features.clear();
    }

    int                                 device;
    PreprocessedSAMImage                geometry;
    std::map<std::string, DeviceBuffer> features;
    std::vector<BufferView>             feature_views;
};

class SamPlan
{
public:
    explicit SamPlan(const SAMImagePredictorConfig &config)
        : config_(config)
        , device_(config.model_runtime.device() == model::ModelRuntime::Device::GPU
                          || config.preprocess_backend == PreprocessBackend::CUDA
                      ? config.model_runtime.deviceId()
                      : -1)
        , trt_(usesTensorRt(config.model_runtime))
    {
    }

    ~SamPlan()
    {
        CudaDeviceScope scope(device_, CudaDeviceScope::Cleanup{});
        preparer_.reset();
        ports_.clear();
        encoder_.reset();
        model_.reset();
    }

    void load(const fs::path &path)
    {
        CudaDeviceScope scope(device_);
        require(fs::is_regular_file(path), "SAM model file not found");
        const auto ext = path.extension();
        if (model::isModelWeightsFile(path))
        {
            require(trt_, "Native SAM stages require TensorRT");
            using model::internal::SAMStage;
            auto build = [&](SAMStage stage)
            {
                return model::internal::buildSAMStage(path, config_.model_name, config_.model_runtime,
                                                      config_.model_precision, stage);
            };
            encoder_ = build(SAMStage::Encoder);
            model_   = build(SAMStage::Decoder);
        }
        else
        {
            auto config = std::make_unique<model::IModelConfig>();
            config->setRuntime(config_.model_runtime);
            config->setPrecision(config_.model_precision);
            model_ = model::CreateModel("onnx", std::move(config));
            if (ext == ".onnx" && trt_)
                model_->buildOrLoad(path.string());
            else if (!trt_ || ext == ".engine")
                model_->load(path.string());
            else
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected a SAM engine or ONNX graph");
        }
        const auto inputs   = model_->inputs();
        const auto features = encoder_ ? encoder_->outputs() : std::vector<TensorInfo>{};
        require(inputs.size() == (encoder_ ? 4 + features.size() : 5), "Wrong SAM input count");
        auto input = [&](const std::string &name) -> const TensorInfo &
        {
            auto it = std::find_if(inputs.begin(), inputs.end(), [&](const auto &in) { return in.name == name; });
            if (it == inputs.end())
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Missing SAM input %s", name.c_str());
            return *it;
        };
        for (size_t i = encoder_ ? 1 : 0; i < kSamInputNames.size(); ++i) input(kSamInputNames[i]);
        for (const auto &feature : features)
        {
            const auto &port = input(feature.name);
            require(port.desc.shape == feature.desc.shape && feature.desc.data_type == TensorDataType::F32
                        && feature.desc.memory_kind == MemoryKind::DEVICE,
                    "Incompatible SAM decoder feature");
        }
        auto shape = [&](const char *name)
        {
            return model_->tensorShape(name);
        };
        const auto image = (encoder_ ? encoder_ : model_)->tensorShape("image");
        validateImageInputShape(image);
        side_ = int(image[2]);
        for (size_t i = 1; i < kSamInputNames.size(); ++i)
            validatePromptInputShape(shape(kSamInputNames[i]), kSamInputNames[i]);
        const auto coords = shape("point_coords"), labels = shape("point_labels"), mask = shape("mask_input");
        require(
            coords[2] == 2 && coords[3] == 1 && labels[1] == coords[1] && labels[2] == 1 && labels[3] == 1,
            "Invalid SAM point tensor dimensions");
        require(mask[1] == 1 && shape("has_mask_input").elementCount() == 1,
                "Invalid SAM mask input dimensions");
        mask_elements_     = mask.elementCount();
        max_points_        = int(coords[1]);
        const auto outputs = model_->outputs();
        auto       has     = [&](const std::string &name)
        {
            return std::any_of(outputs.begin(), outputs.end(), [&](const auto &t) { return t.name == name; });
        };
        require(has("iou_predictions") && (has("masks") || has("low_res_masks")), "Missing SAM outputs");
        mask_name_       = has("low_res_masks") ? "low_res_masks" : "masks";
        const auto masks = shape(mask_name_.c_str());
        validateOutputMaskShape(masks, mask_name_.c_str());
        require(shape("iou_predictions").elementCount() == size_t(masks[1]),
                "SAM mask and IoU counts differ");
        (void)resolveMaskChannelSlice(int(masks[1]), SAMMaskOutputMode::Single);
        count_  = int(masks[1]);
        height_ = int(masks[2]);
        width_  = int(masks[3]);
        for (const auto &list : {inputs, outputs})
            for (const auto &info : list)
            {
                require(info.desc.data_type == TensorDataType::F32
                            && info.desc.memory_kind == (trt_ ? MemoryKind::DEVICE : MemoryKind::HOST),
                        "Expected matching SAM float32 ports");
                if (std::none_of(features.begin(), features.end(), [&](const auto &f) { return f.name == info.name; }))
                    ports_[info.name].allocate(model_->tensorShape(info.name).elementCount(), trt_);
            }
        if (encoder_)
            ports_["image"].device.resize(encoder_->tensorShape("image").elementCount(), TensorDataType::F32);
    }

    bool canEncode() const noexcept
    {
        return bool(encoder_);
    }

    uint64_t encodingCount() const noexcept
    {
        return encodings_.load();
    }

    std::shared_ptr<EncodedFrame> encode(const cv::Mat &image)
    {
        if (!encoder_)
            throw Exception(Status::INVALID_OPERATION, "This five-input SAM graph cannot encode independently");
        std::lock_guard lock(mutex_);
        CudaDeviceScope scope(device_);
        return prepareLocked(image);
    }

    SAMImagePrediction predict(const cv::Mat &image, const SAMImagePrompt &prompt,
                               const SAMImagePredictOptions &options)
    {
        checkPrompt(prompt, options);
        std::lock_guard lock(mutex_);
        CudaDeviceScope scope(device_);
        auto            frame = prepareLocked(image);
        return decodeLocked(*frame, prompt, options);
    }

    SAMImagePrediction decode(const EncodedFrame &frame, const SAMImagePrompt &prompt,
                              const SAMImagePredictOptions &options)
    {
        checkPrompt(prompt, options);
        std::lock_guard lock(mutex_);
        CudaDeviceScope scope(device_);
        return decodeLocked(frame, prompt, options);
    }

private:
    void checkPrompt(const SAMImagePrompt &prompt, const SAMImagePredictOptions &options) const
    {
        validatePrompt(prompt, options);
        require(prompt.points.size() + (prompt.box ? 2 : 0) <= size_t(max_points_), "Too many SAM prompt points");
        require(prompt.mask_input.empty() || prompt.mask_input.size() == mask_elements_, "Invalid SAM mask input size");
    }

    std::shared_ptr<EncodedFrame> prepareLocked(const cv::Mat &image)
    {
        require(!image.empty() && image.dims == 2 && image.type() == CV_8UC3, "Expected a BGR uint8 image");
        auto &source = encoder_ ? encoder_ : model_;
        auto  stream = trt_ ? reinterpret_cast<cudaStream_t>(source->resolveExecutionStream()) : nullptr;
        auto &pixels = ports_.at("image");
        auto  result = std::make_shared<EncodedFrame>(device_);
        std::vector<BufferView> bindings;
        if (encoder_)
        {
            for (const auto &output : encoder_->outputs())
            {
                auto &buffer = result->features[output.name];
                buffer.resize(output.desc.shape.elementCount(), TensorDataType::F32);
                bindings.push_back(
                    BufferView::fromBytes(buffer.data(), buffer.sizeBytes(), MemoryKind::DEVICE, output.name));
            }
        }
        try
        {
            result->feature_views = bindings;
            result->geometry
                = preprocessImage(image, side_, side_, config_.resize_mode, config_.preprocess_backend, preparer_,
                                  pixels.device, trt_, config_.model_runtime.deviceId(), stream);
            if (!result->geometry.tensor.empty())
            {
                pixels.host = std::move(result->geometry.tensor);
                if (encoder_)
                    checkCuda(cudaMemcpyAsync(pixels.device.data(), pixels.host.data(), pixels.device.sizeBytes(),
                                              cudaMemcpyHostToDevice, stream),
                              "Upload SAM image");
            }
            if (encoder_)
            {
                bindings.push_back(pixels.view("image"));
                encoder_->infer(bindings);
                ++encodings_;
            }
        }
        catch (...)
        {
            if (stream)
                (void)cudaStreamSynchronize(stream);
            throw;
        }
        return result;
    }

    SAMImagePrediction decodeLocked(const EncodedFrame &encoded, const SAMImagePrompt &prompt,
                                    const SAMImagePredictOptions &options)
    {
        const auto &frame              = encoded.geometry;
        ports_.at("point_coords").host = makePointCoords(prompt, frame, max_points_);
        ports_.at("point_labels").host = makePointLabels(prompt, max_points_);
        auto &mask                     = ports_.at("mask_input").host;
        if (prompt.mask_input.empty())
            std::fill(mask.begin(), mask.end(), 0.f);
        else
        {
            mask = prompt.mask_input;
        }
        ports_.at("has_mask_input").host.front() = prompt.mask_input.empty() ? 0.f : 1.f;
        std::vector<BufferView> bindings;
        for (auto &[name, port] : ports_)
            if (!encoder_ || name != "image")
                bindings.push_back(port.view(name));
        bindings.insert(bindings.end(), encoded.feature_views.begin(), encoded.feature_views.end());
        auto stream = trt_ ? reinterpret_cast<cudaStream_t>(model_->resolveExecutionStream()) : nullptr;
        try
        {
            if (trt_)
                for (const auto *name : kSamInputNames)
                {
                    if ((encoder_ || config_.preprocess_backend == PreprocessBackend::CUDA)
                        && std::string_view(name) == "image")
                        continue;
                    auto &p = ports_.at(name);
                    checkCuda(cudaMemcpyAsync(p.device.data(), p.host.data(), p.device.sizeBytes(),
                                              cudaMemcpyHostToDevice, stream),
                              "Upload SAM input");
                }
            model_->infer(bindings);
            if (trt_)
                for (const auto &name : {mask_name_, std::string("iou_predictions")})
                {
                    auto &p = ports_.at(name);
                    checkCuda(cudaMemcpy(p.host.data(), p.device.data(), p.device.sizeBytes(), cudaMemcpyDeviceToHost),
                              "Read SAM output");
                }
        }
        catch (...)
        {
            if (stream)
                (void)cudaStreamSynchronize(stream);
            throw;
        }
        SAMMaskPostprocessGeometry geometry{
            frame.original_width, frame.original_height, side_, side_, frame.resized_width,
            frame.resized_height, config_.resize_mode};
        return SAMImagePredictor::postprocessMasks(ports_.at(mask_name_).host, count_, height_, width_,
                                                   ports_.at("iou_predictions").host, geometry, options);
    }

    SAMImagePredictorConfig     config_;
    int                         device_;
    bool                        trt_;
    size_t                      mask_elements_{};
    std::mutex                  mutex_;
    std::unique_ptr<IModel>     model_, encoder_;
    std::atomic<uint64_t>       encodings_{0};
    model::ImagePreprocessor    preparer_;
    std::map<std::string, Port> ports_;
    int                         side_{}, max_points_{}, count_{}, height_{}, width_{};
    std::string                 mask_name_;
};
} // namespace

class SAMImagePredictor::Impl
{
public:
    explicit Impl(SAMImagePredictorConfig config)
        : config_(std::move(config))
    {
        validateConfig(config_);
    }

    void load(const fs::path &path)
    {
        auto next = std::make_shared<SamPlan>(config_);
        next->load(path);
        current_.store(std::move(next));
    }

    std::shared_ptr<SamPlan> current() const
    {
        auto plan = current_.load();
        if (!plan)
            throw Exception(Status::INVALID_OPERATION, "Load SAM before prediction");
        return plan;
    }

    bool isReady() const noexcept
    {
        return bool(current_.load());
    }

    bool canEncode() const noexcept
    {
        auto plan = current_.load();
        return plan && plan->canEncode();
    }

    uint64_t encodingCount() const noexcept
    {
        auto plan = current_.load();
        return plan ? plan->encodingCount() : 0;
    }

    const SAMImagePredictorConfig &config() const noexcept
    {
        return config_;
    }

private:
    SAMImagePredictorConfig               config_;
    std::atomic<std::shared_ptr<SamPlan>> current_;
};

/**
 * @brief 构造 SAM 单图预测器。
 * @param config 预测器配置。
 */
SAMImagePredictor::SAMImagePredictor(SAMImagePredictorConfig config)
    : impl_(std::make_unique<Impl>(std::move(config)))
{
}

/**
 * @brief 析构预测器。
 */
SAMImagePredictor::~SAMImagePredictor() = default;

/**
 * @brief 移动构造预测器。
 * @param other 被移动的预测器。
 */
SAMImagePredictor::SAMImagePredictor(SAMImagePredictor &&other) noexcept = default;

/**
 * @brief 移动赋值预测器。
 * @param other 被移动的预测器。
 * @return 当前预测器引用。
 */
SAMImagePredictor &SAMImagePredictor::operator=(SAMImagePredictor &&other) noexcept = default;

/**
 * @brief 构建或加载 SAM 模型。
 * @param weights_file 权重、engine 或图模型文件路径。
 */
void SAMImagePredictor::load(const fs::path &weights_file)
{
    impl_->load(weights_file);
}

struct SAMImageSession::Impl
{
    std::shared_ptr<SamPlan>      plan;
    std::shared_ptr<EncodedFrame> frame;
};

SAMImagePrediction SAMImageSession::predict(const SAMImagePrompt &prompt, const SAMImagePredictOptions &options) const
{
    return impl_->plan->decode(*impl_->frame, prompt, options);
}

bool SAMImagePredictor::canEncode() const noexcept
{
    return impl_ && impl_->canEncode();
}

uint64_t SAMImagePredictor::encodingCount() const noexcept
{
    return impl_ ? impl_->encodingCount() : 0;
}

SAMImageSession SAMImagePredictor::encode(const cv::Mat &image)
{
    auto session   = std::make_shared<SAMImageSession::Impl>();
    session->plan  = impl_->current();
    session->frame = session->plan->encode(image);
    return SAMImageSession(std::move(session));
}

/**
 * @brief 对单张图像执行 prompt 分割预测。
 * @param image_path 输入图像路径。
 * @param prompt 用户 prompt。
 * @param options mask 后处理选项。
 * @return SAM 单图预测结果。
 */
SAMImagePrediction SAMImagePredictor::predict(const fs::path &image_path, const SAMImagePrompt &prompt,
                                              const SAMImagePredictOptions &options)
{
    std::ifstream input(image_path, std::ios::binary);
    if (!input)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed to open SAM image");
    std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(input), {}};
    if (bytes.empty())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Empty SAM image");
    return predict(cv::imdecode(bytes, cv::IMREAD_COLOR), prompt, options);
}

SAMImagePrediction SAMImagePredictor::predict(const cv::Mat &image, const SAMImagePrompt &prompt,
                                              const SAMImagePredictOptions &options)
{
    return impl_->current()->predict(image, prompt, options);
}

/**
 * @brief 查询预测器是否已经加载模型。
 * @return 已加载可预测时返回 true。
 */
bool SAMImagePredictor::isReady() const noexcept
{
    return impl_ && impl_->isReady();
}

/**
 * @brief 获取当前预测器配置。
 * @return 配置常量引用。
 */
const SAMImagePredictorConfig &SAMImagePredictor::config() const noexcept
{
    return impl_->config();
}

/**
 * @brief 对低分辨率 mask logits 执行几何一致的 mask 后处理。
 * @param low_res_masks 低分辨率 mask logits，按 CxHxW 排列。
 * @param mask_count mask 数量。
 * @param low_res_height 低分辨率 logits 高度。
 * @param low_res_width 低分辨率 logits 宽度。
 * @param iou_predictions 模型输出的 IoU/质量预测。
 * @param geometry 还原到原图尺寸所需的几何信息。
 * @param options mask 后处理选项。
 * @return 原图尺寸预测结果和 clamp 后的低分辨率 logits。
 */
SAMImagePrediction SAMImagePredictor::postprocessMasks(const std::vector<float> &low_res_masks, int mask_count,
                                                       int low_res_height, int low_res_width,
                                                       const std::vector<float>         &iou_predictions,
                                                       const SAMMaskPostprocessGeometry &geometry,
                                                       const SAMImagePredictOptions     &options)
{
    validateOptions(options);
    if (mask_count <= 0 || low_res_height <= 0 || low_res_width <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "SAM low_res_masks shape must be positive");
    }
    if (geometry.original_width <= 0 || geometry.original_height <= 0 || geometry.model_width <= 0
        || geometry.model_height <= 0 || geometry.resized_width <= 0 || geometry.resized_height <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "SAM postprocess geometry must be positive");
    }
    const auto         slice = resolveMaskChannelSlice(mask_count, options.mask_output_mode);
    std::vector<float> selected_masks
        = selectMaskChannels(low_res_masks, mask_count, low_res_height, low_res_width, slice);
    std::vector<float> selected_ious = selectIouChannels(iou_predictions, mask_count, slice);

    std::vector<float> cleaned_masks = selected_masks;
    applyLowResMaskCleanup(cleaned_masks, slice.count, low_res_height, low_res_width, options);
    auto high_res_logits = resizeMasks(cleaned_masks, slice.count, low_res_height, low_res_width, geometry);

    SAMImagePrediction prediction;
    prediction.mask_count       = slice.count;
    prediction.width            = geometry.original_width;
    prediction.height           = geometry.original_height;
    prediction.low_res_width    = low_res_width;
    prediction.low_res_height   = low_res_height;
    prediction.masks_are_logits = options.return_logits;
    prediction.low_res_masks    = std::move(selected_masks);
    prediction.iou_predictions  = std::move(selected_ious);

    for (auto &value : prediction.low_res_masks)
    {
        value = std::clamp(value, -32.0F, 32.0F);
    }

    if (options.return_logits)
    {
        prediction.masks = std::move(high_res_logits);
        return prediction;
    }

    prediction.masks.resize(high_res_logits.size());
    prediction.binary_masks.resize(high_res_logits.size());
    for (size_t i = 0; i < high_res_logits.size(); ++i)
    {
        const bool foreground      = high_res_logits[i] > options.mask_threshold;
        prediction.masks[i]        = foreground ? 1.0F : 0.0F;
        prediction.binary_masks[i] = foreground ? std::uint8_t{1} : std::uint8_t{0};
    }
    return prediction;
}

} // namespace irt::features
