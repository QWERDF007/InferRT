#pragma once

/**
 * @file PreprocessSpec.hpp
 * @brief 跨 CPU 与 CUDA 后端共享的图像预处理规范与几何映射契约（单一真相源）。
 *
 * 定义色彩格式、插值方式、缩放/填充模式与归一化参数配置（``PreprocessSpec``），
 * 以及统一的源图到目标张量几何解析结果与计算入口（``PreprocessGeometry``、
 * ``resolvePreprocessGeometry``），确保 CPU 预处理、``cvcuda`` GPU 核函数、
 * ``engine`` 流水线、``model`` 工具类与后处理坐标反算保持严格一致。
 */

#include <inferrt/core/Exception.hpp>
#include <inferrt/core/Export.h>
#include <inferrt/core/Status.hpp>
#include <inferrt/core/Tensor.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace irt {

/**
 * @brief 图像像素通道色彩格式枚举。
 */
enum class ColorFormat
{
    BGR,  ///< 3 通道蓝-绿-红顺序（OpenCV 默认格式）。
    RGB,  ///< 3 通道红-绿-蓝顺序。
    GRAY, ///< 单通道灰度格式。
    BGRA, ///< 4 通道蓝-绿-红-透明度顺序。
    RGBA, ///< 4 通道红-绿-蓝-透明度顺序。
};

/**
 * @brief 获取指定色彩格式对应的通道数。
 * @param format 图像色彩格式枚举值。
 * @return 对应的通道数量（``GRAY`` 为 ``1``，``BGR``/``RGB`` 为 ``3``，``BGRA``/``RGBA`` 为 ``4``；未知值返回 ``0``）。
 */
[[nodiscard]] inline constexpr int colorChannels(const ColorFormat format) noexcept
{
    switch (format)
    {
    case ColorFormat::GRAY:
        return 1;
    case ColorFormat::BGR:
    case ColorFormat::RGB:
        return 3;
    case ColorFormat::BGRA:
    case ColorFormat::RGBA:
        return 4;
    }
    return 0;
}

/**
 * @brief 图像缩放重采样插值方式枚举。
 */
enum class Interpolation
{
    Nearest, ///< 最近邻插值。
    Linear,  ///< 双线性插值。
    Cubic,   ///< 双三次插值。
    Area,    ///< 区域像素关系重采样（常用于下采样）。
};

/**
 * @brief 源图到目标输入尺寸的几何适配模式枚举。
 */
enum class PaddingMode
{
    DirectResize, ///< 两轴独立直接拉伸至目标宽高，无填充与裁剪。
    Letterbox,    ///< 保持纵横比等比缩放至目标框内，并在剩余区域补边。
    CenterCrop,   ///< 保持纵横比按短边对齐缩放后，从中心裁剪出目标宽高。
};

/**
 * @brief ``PaddingMode::Letterbox`` 模式下缩放图像的对齐方式枚举。
 */
enum class PaddingAlignment
{
    Center,  ///< 缩放图居中放置，四周均匀补边。
    TopLeft, ///< 缩放图贴齐左上角（``pad_left = pad_top = 0``），仅在右侧和底部补边。
};

/**
 * @brief 图像预处理的执行后端枚举。
 */
enum class PreprocessBackend
{
    CPU,  ///< 在 CPU 侧执行预处理（通常基于 OpenCV）。
    CUDA, ///< 在 GPU 侧执行预处理（基于 ``cvcuda`` CUDA 核函数）。
};

[[nodiscard]] inline constexpr const char *preprocessBackendName(PreprocessBackend backend) noexcept
{
    switch (backend)
    {
    case PreprocessBackend::CPU:
        return "cpu";
    case PreprocessBackend::CUDA:
        return "cuda";
    }
    return "unknown";
}

[[nodiscard]] inline PreprocessBackend parsePreprocessBackend(std::string_view value)
{
    std::string name(value);
    for (char &c : name)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
    if (name == "cpu")
        return PreprocessBackend::CPU;
    if (name == "cuda" || name == "gpu")
        return PreprocessBackend::CUDA;
    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected preprocessing backend cpu or cuda");
}

/**
 * @brief 跨 CPU 与 CUDA 后端共享的图像预处理规范（单一真相源）。
 *
 * 统一定义源图与目标张量的尺寸、色彩转换、缩放/填充模式、线性归一化参数
 * ``(pixel * scale - mean[c]) / stddev[c]`` 以及输出张量布局与数据类型。
 */
struct PreprocessSpec
{
    int               input_width{0};                         ///< 目标网络输入宽度（像素）。
    int               input_height{0};                        ///< 目标网络输入高度（像素）。
    int               input_channels{3};                      ///< 目标输出通道数，须与 ``colorChannels(dst_color)`` 一致。
    int               source_channels{0};                     ///< 源图通道数；为 ``0`` 时按 ``src_color`` 自动推导。
    ColorFormat       src_color{ColorFormat::BGR};            ///< 源图像色彩格式。
    ColorFormat       dst_color{ColorFormat::RGB};            ///< 目标张量色彩格式。
    Interpolation     interpolation{Interpolation::Linear};   ///< 缩放阶段使用的插值算法。
    PaddingMode       padding_mode{PaddingMode::DirectResize};///< 几何缩放与填充/裁剪模式。
    PaddingAlignment  padding_alignment{PaddingAlignment::Center}; ///< Letterbox 模式下的对齐方式。
    PreprocessBackend backend{PreprocessBackend::CPU};        ///< 预处理执行后端（CPU 或 CUDA）。
    int               source_width{0};                        ///< 预期源图宽度；为 ``0`` 表示不固定源图尺寸（需与 ``source_height`` 同时省略或同时为正）。
    int               source_height{0};                       ///< 预期源图高度；为 ``0`` 表示不固定源图尺寸（需与 ``source_width`` 同时省略或同时为正）。
    int               max_source_width{0};                    ///< 动态源图最大宽度上界；为 ``0`` 表示不限制（需与 ``max_source_height`` 同时省略或同时为正）。
    int               max_source_height{0};                   ///< 动态源图最大高度上界；为 ``0`` 表示不限制（需与 ``max_source_width`` 同时省略或同时为正）。
    float             pad_value{114.0f};                      ///< Letterbox 像素空间填充值（``pad_after_normalize == false`` 时生效）。
    bool              pad_after_normalize{false};             ///< 为 ``true`` 时先归一化再在张量空间对 Letterbox 填充区补 ``0.0f``（仅允许配合 ``PaddingMode::Letterbox``）。
    std::vector<float> mean{0.485f, 0.456f, 0.406f};          ///< 各通道归一化均值，长度须等于 ``input_channels``。
    std::vector<float> stddev{0.229f, 0.224f, 0.225f};        ///< 各通道归一化标准差，长度须等于 ``input_channels`` 且绝对值不小于 ``1e-7f``。
    float             scale{1.0f / 255.0f};                   ///< 像素值缩放系数（归一化前与像素相乘）。
    TensorLayout      output_layout{TensorLayout::NCHW};      ///< 输出张量内存布局（仅支持 ``NCHW`` 或 ``CHW``）。
    TensorDataType    output_dtype{TensorDataType::F32};      ///< 输出张量数据类型（当前固定要求 ``TensorDataType::F32``）。

    INFERRT_CORE_API bool operator==(const PreprocessSpec &) const;

    /**
     * @brief 校验当前预处理规范各字段的合法性与自洽性。
     * @param require_geometry 为 ``true`` 时要求 ``input_width`` 与 ``input_height`` 均严格为正；
     *                         为 ``false`` 时允许两者同时为 ``0``（延迟绑定几何尺寸）。
     * @throws irt::Exception 当尺寸、通道与色彩匹配、均值/标准差、填充对齐、布局、输出类型或有限数值检查
     *                        任一项不满足时抛出 ``Status::ERROR_INVALID_ARGUMENT``。
     */
    void validate(bool require_geometry = true) const
    {
        if (input_channels <= 0
            || (require_geometry && (input_width <= 0 || input_height <= 0))
            || (!require_geometry && ((input_width == 0) != (input_height == 0)
                                      || input_width < 0 || input_height < 0)))
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "PreprocessSpec dimensions must be positive, got width=%d, height=%d, channels=%d",
                                 input_width, input_height, input_channels);
        }
        if ((source_width == 0) != (source_height == 0) || source_width < 0 || source_height < 0)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "PreprocessSpec source width and height must both be positive or omitted");
        }
        if ((max_source_width == 0) != (max_source_height == 0) || max_source_width < 0 || max_source_height < 0)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "PreprocessSpec max_source width and height must both be positive or omitted");
        }
        if (source_width != 0 && max_source_width != 0
            && (source_width > max_source_width || source_height > max_source_height))
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "PreprocessSpec source dimensions %dx%d exceed max_source %dx%d", source_width,
                                 source_height, max_source_width, max_source_height);
        }
        if (mean.size() != std::size_t(input_channels) || stddev.size() != std::size_t(input_channels))
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "PreprocessSpec mean/stddev size (%zu/%zu) must match input channels (%d)",
                                 mean.size(), stddev.size(), input_channels);
        }
        const int expected_output_channels = colorChannels(dst_color);
        if (expected_output_channels != input_channels)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "PreprocessSpec destination color format requires %d channels, got %d",
                                 expected_output_channels, input_channels);
        }
        const int expected_source_channels = colorChannels(src_color);
        if (expected_source_channels == 0
            || (source_channels != 0 && source_channels != expected_source_channels))
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "PreprocessSpec source color format and channel count are inconsistent");
        }
        if (output_layout != TensorLayout::NCHW && output_layout != TensorLayout::CHW)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "PreprocessSpec output layout must be NCHW or CHW");
        }
        if (padding_alignment != PaddingAlignment::Center && padding_alignment != PaddingAlignment::TopLeft)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Unsupported PreprocessSpec padding alignment");
        }
        if (output_dtype != TensorDataType::F32 || !std::isfinite(scale) || !std::isfinite(pad_value))
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "PreprocessSpec requires finite scale/pad and float32 output");
        }
        if (pad_after_normalize && padding_mode != PaddingMode::Letterbox)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "PreprocessSpec pad_after_normalize requires Letterbox padding");
        }
        for (std::size_t i = 0; i < stddev.size(); ++i)
        {
            if (!std::isfinite(mean[i]) || !std::isfinite(stddev[i]) || std::abs(stddev[i]) < 1e-7f)
            {
                throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                     "PreprocessSpec stddev[%zu] is too close to zero: %f", i, stddev[i]);
            }
        }
    }
};

/**
 * @brief 所有预处理后端与后处理坐标反算共享的已解析图像几何信息。
 *
 * ``resized_width`` / ``resized_height`` 为取整后的实际缩放栅格尺寸；
 * 填充与裁剪偏移均以目标栅格坐标系计量。``scale`` 在 ``Letterbox`` 与 ``CenterCrop`` 模式下
 * 表示源图到缩放图的各向同性缩放比；在 ``DirectResize`` 模式下保留两轴缩放比的较小值
 * （因为两轴可能独立拉伸）。
 */
struct PreprocessGeometry
{
    int   original_width{0};  ///< 源图像原始宽度（像素）。
    int   original_height{0}; ///< 源图像原始高度（像素）。
    int   resized_width{0};   ///< 缩放后的图像宽度（像素）。
    int   resized_height{0};  ///< 缩放后的图像高度（像素）。
    int   pad_left{0};        ///< Letterbox 左侧填充像素数。
    int   pad_top{0};         ///< Letterbox 顶部填充像素数。
    int   crop_left{0};       ///< CenterCrop 左侧裁剪起始偏移（像素）。
    int   crop_top{0};        ///< CenterCrop 顶部裁剪起始偏移（像素）。
    float scale{1.0F};        ///< 源图到缩放图的缩放比例。
};

namespace detail {

/**
 * @brief 将浮点缩放尺寸安全舍入为合法正整数像素维度。
 * @param value 待舍入的浮点尺寸值（须有限且大于 ``0``；小于 ``1.0`` 时下限钳位为 ``1``）。
 * @param axis 维度名称（如 ``"width"`` / ``"height"``），用于异常信息定位。
 * @return 四舍五入且在 ``[1, INT_MAX]`` 范围内的整数维度。
 * @throws irt::Exception 当 ``value`` 非有限、非正或舍入结果超出 ``int`` 范围时抛出 ``Status::ERROR_INVALID_ARGUMENT``。
 */
[[nodiscard]] inline int roundPreprocessDimension(const double value, const char *axis)
{
    if (!std::isfinite(value) || value <= 0.0)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "Preprocess %s resize dimension is invalid: %.9g", axis, value);
    }
    if (value < 1.0)
    {
        return 1;
    }
    const double rounded = std::round(value);
    if (rounded < 1.0 || rounded > static_cast<double>(std::numeric_limits<int>::max()))
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "Preprocess %s resize dimension is out of range: %.9g", axis, rounded);
    }
    return static_cast<int>(rounded);
}

} // namespace detail

/**
 * @brief 根据预处理规范与单张源图尺寸，解析具体的缩放、填充与裁剪几何参数。
 * @param spec 预处理规范（函数内部会先调用 ``spec.validate()`` 校验）。
 * @param source_width 源图像实际宽度（须为正；若 ``spec.source_width != 0`` 则须精确相等；若 ``spec.max_source_width != 0`` 则不得超过该上界）。
 * @param source_height 源图像实际高度（须为正；若 ``spec.source_height != 0`` 则须精确相等；若 ``spec.max_source_height != 0`` 则不得超过该上界）。
 * @return 已解析的 ``PreprocessGeometry``，按 ``spec.padding_mode`` 分别计算：
 *   - ``DirectResize``：直接拉伸至目标宽高，``pad``/``crop`` 均为 ``0``；
 *   - ``Letterbox``：按 ``min(dst_w / src_w, dst_h / src_h)`` 等比缩放，按 ``padding_alignment`` 计算补边偏移；
 *   - ``CenterCrop``：按 ``max(dst_w / src_w, dst_h / src_h)`` 短边对齐缩放，并计算居中裁剪偏移。
 * @throws irt::Exception 当规范非法、源图尺寸非正、与 ``spec`` 预期源尺寸不一致、超出 ``max_source`` 上界或填充模式不受支持时抛出
 *                        ``Status::ERROR_INVALID_ARGUMENT``。
 */
[[nodiscard]] inline PreprocessGeometry resolvePreprocessGeometry(const PreprocessSpec &spec, const int source_width,
                                                                  const int source_height)
{
    spec.validate();
    if (source_width <= 0 || source_height <= 0)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "Preprocess source dimensions must be positive, got width=%d, height=%d", source_width,
                             source_height);
    }
    if (spec.source_width != 0
        && (spec.source_width != source_width || spec.source_height != source_height))
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "Preprocess source dimensions do not match spec: expected %dx%d, got %dx%d",
                             spec.source_width, spec.source_height, source_width, source_height);
    }
    if (spec.max_source_width != 0
        && (source_width > spec.max_source_width || source_height > spec.max_source_height))
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "Preprocess source dimensions %dx%d exceed max_source %dx%d", source_width, source_height,
                             spec.max_source_width, spec.max_source_height);
    }

    PreprocessGeometry geometry;
    geometry.original_width  = source_width;
    geometry.original_height = source_height;

    switch (spec.padding_mode)
    {
    case PaddingMode::DirectResize:
        geometry.resized_width  = spec.input_width;
        geometry.resized_height = spec.input_height;
        geometry.scale          = std::min(static_cast<float>(spec.input_width) / source_width,
                                           static_cast<float>(spec.input_height) / source_height);
        break;
    case PaddingMode::Letterbox:
    {
        const float scale = std::min(static_cast<float>(spec.input_width) / source_width,
                                     static_cast<float>(spec.input_height) / source_height);
        geometry.resized_width = std::min(
            detail::roundPreprocessDimension(static_cast<double>(source_width) * scale, "width"), spec.input_width);
        geometry.resized_height = std::min(
            detail::roundPreprocessDimension(static_cast<double>(source_height) * scale, "height"), spec.input_height);
        if (spec.padding_alignment == PaddingAlignment::Center)
        {
            geometry.pad_left = (spec.input_width - geometry.resized_width) / 2;
            geometry.pad_top  = (spec.input_height - geometry.resized_height) / 2;
        }
        geometry.scale = scale;
        break;
    }
    case PaddingMode::CenterCrop:
    {
        const float scale = std::max(static_cast<float>(spec.input_width) / source_width,
                                     static_cast<float>(spec.input_height) / source_height);
        geometry.resized_width = std::max(
            spec.input_width, detail::roundPreprocessDimension(static_cast<double>(source_width) * scale, "width"));
        geometry.resized_height = std::max(
            spec.input_height, detail::roundPreprocessDimension(static_cast<double>(source_height) * scale, "height"));
        geometry.crop_left = (geometry.resized_width - spec.input_width) / 2;
        geometry.crop_top  = (geometry.resized_height - spec.input_height) / 2;
        geometry.scale      = scale;
        break;
    }
    default:
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Unsupported PreprocessSpec padding mode");
    }
    return geometry;
}

inline constexpr char          kPreprocessContractVersion[] = "1";
/** Stable numeric descriptor for persisted feature indexes; source bounds and execution policy are excluded. */
[[nodiscard]] INFERRT_CORE_API std::string preprocessSemanticFingerprint(const PreprocessSpec &spec);

} // namespace irt
