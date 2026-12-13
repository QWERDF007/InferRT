#pragma once

#include <ImagePlan.hpp>
#include <opencv2/core.hpp>

/**
 * @file ImageFeatureExtractor.hpp
 * @brief 图像级检索与 ROI 检索共用的模型特征抽取器。
 */

#include <inferrt/features/FeatureConfig.hpp>
#if INFERRT_BUILD_TENSORRT
#    include <inferrt/model/Buffers.hpp>
#    include <inferrt/model/ImagePreprocessor.hpp>
#endif

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace irt::features::priv {

/**
 * @brief 原始图像尺寸。
 */
struct ImageSize
{
    int width{0};  ///< 原始图像宽度。
    int height{0}; ///< 原始图像高度。
};

/**
 * @brief 一批模型特征图输出。
 */
struct FeatureTensorBatch
{
    std::vector<float>     data;           ///< 连续存储的原始特征。
    Shape                  dims{};         ///< 模型输出形状，首轴为批次。
    std::vector<ImageSize> original_sizes; ///< 每张输入图像的原始尺寸。
};

/**
 * @brief 基于 InferRT 模型的图像特征抽取器。
 *
 * 直调复用本实例的预处理器和缓冲。流仅共享已加载的计划，独立创建会话。
 */
class ImageFeatureExtractor
{
public:
    /**
     * @brief 创建特征抽取器并构建或加载模型。
     * @param weights_file 权重、engine 或图模型文件路径。
     * @param config 模型、输出特征与预处理配置。
     */
    ImageFeatureExtractor(FeatureExtractionConfig config, const std::filesystem::path &weights_file,
                          bool use_preprocess_input_shape = false);

    ~ImageFeatureExtractor();

    ImageFeatureExtractor(const ImageFeatureExtractor &)            = delete;
    ImageFeatureExtractor &operator=(const ImageFeatureExtractor &) = delete;

    /**
     * @brief 获取单张图像展平后的输出特征维度。
     */
    int featureDim() const noexcept;

    std::shared_ptr<IExecutionPlan> executionPlan() const
    {
        return plan_;
    }

    model::ModelRuntime runtime() const noexcept
    {
        return config_.model_runtime;
    }

    const std::string &modelName() const noexcept
    {
        return config_.model_name;
    }

    const std::string &featureName() const noexcept
    {
        return config_.feature_name;
    }

    std::vector<float> extractBatch(std::span<const cv::Mat> images, FeatureNorm norm);

    /** @brief 返回加载模型后解析出的有效预处理规格。 */
    const irt::PreprocessSpec &preprocessSpec() const noexcept;

    /**
     * @brief 获取模型输入宽度。
     */
    int inputWidth() const noexcept;

    /**
     * @brief 获取模型输入高度。
     */
    int inputHeight() const noexcept;

    /**
     * @brief 获取模型允许的最大推理 batch。
     */
    size_t maxBatchSize() const noexcept;

    /**
     * @brief 获取构建时解析到的特征张量形状。
     */
    const Shape &featureTensorShape() const noexcept;

    /**
     * @brief 从连续图像区间批量提取归一化展平特征。
     * @param image_paths 图像路径数组。
     * @param begin 起始图像下标。
     * @param count 图像数量。
     * @return 扁平化 ``count x featureDim()`` 特征。
     */
    std::vector<float> extractBatch(const std::vector<std::filesystem::path> &image_paths, size_t begin, size_t count);

    /**
     * @brief 从任意下标列表批量提取归一化展平特征。
     * @param image_paths 完整图像路径数组。
     * @param indices 待抽取图像在 ``image_paths`` 中的下标。
     * @return 扁平化 ``indices.size() x featureDim()`` 特征。
     */
    std::vector<float> extractBatch(const std::vector<std::filesystem::path> &image_paths,
                                    const std::vector<size_t>                &indices);

    /**
     * @brief 提取未归一化的原始特征张量。
     *
     * 调用方负责后续池化、展平和归一化。
     *
     * @param image_paths 图像路径数组。
     * @param begin 起始图像下标。
     * @param count 图像数量，必须不超过 ``maxBatchSize()``。
     * @return 特征张量批次。
     */
    FeatureTensorBatch extractFeatureTensorBatch(const std::vector<std::filesystem::path> &image_paths, size_t begin,
                                                 size_t count);

#if INFERRT_BUILD_TENSORRT
    void uploadSource(const cv::Mat &image);
    void renderDeviceView(cv::Rect roi, cv::Rect content, const std::vector<float> &mask, float keep, size_t index);
    FeatureTensorBatch extractDeviceBatch(size_t count);
#endif
    // The caller supplies normalized NCHW host data, even when image preprocessing uses CUDA.
    FeatureTensorBatch extractPreparedTensorBatch(std::vector<float> &input, size_t count);

private:
    /**
     * @brief 预处理后的一批模型输入。
     */
    struct PreprocessedBatch
    {
        std::vector<float>     input_data;  ///< NCHW 输入张量。
        std::vector<ImageSize> image_sizes; ///< 原始图像尺寸。
    };

    FeatureTensorBatch forwardPrepared(PreprocessedBatch &input_batch, size_t count, bool host_input);
    Shape              resolveInputShape(Shape input_shape);
    void               resolvePreprocessSpec();
    template<class Source>
    std::vector<float> extractRows(std::span<const Source> images, FeatureNorm norm);
    template<class Source>
    FeatureTensorBatch inferImages(std::span<const Source> images);
    Shape              setRuntimeBatchSize(size_t batch_size);

    FeatureExtractionConfig config_{};
    irt::PreprocessSpec     preprocess_spec_{}; ///< 模型输入解析后的唯一预处理规格。

    std::shared_ptr<model::internal::ImagePlan> plan_;

    std::string input_name_;  ///< 输入张量名称。
    std::string output_name_; ///< 输出张量名称。

    Shape               input_shape_{};                         ///< 最大 batch 对应的输入形状。
    Shape               output_dims_{};                         ///< 最大 batch 对应的输出形状。
    irt::TensorDataType output_type_{irt::TensorDataType::F32}; ///< 输出张量数据类型。

    int input_height_{224}; ///< 模型输入高度。
    int input_width_{224};  ///< 模型输入宽度。

    size_t feature_dim_{0};               ///< 单样本展平特征维度。
    size_t max_batch_size_{1};            ///< 最大推理 batch。
    size_t input_elements_per_sample_{0}; ///< 单样本输入元素数。

#if INFERRT_BUILD_TENSORRT
    irt::model::DeviceBuffer device_input_;  ///< TensorRT 设备输入缓冲区。
    irt::model::DeviceBuffer device_output_; ///< TensorRT 设备输出缓冲区。

    cudaStream_t preprocessStream() const;

    // GPU preprocessing scratch buffers.  They grow to the largest image
    // seen and are reused by subsequent batches.
    irt::model::ImagePreprocessor preprocessor_;
#endif
};

} // namespace irt::features::priv
