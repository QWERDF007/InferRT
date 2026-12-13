#pragma once

#include "IModelImpl.hpp"

namespace irt::model {

/**
 * @brief MobileNet 家族模型实现基类。
 */
class MobileNet : public priv::IModelImpl
{
public:
    static std::vector<std::string> commonFeatures() { return {"features.5", "features.11", "features.16"}; }

    /**
     * @brief 构造 MobileNet 基类实现。
     */
    explicit MobileNet()
        : priv::IModelImpl() {};

    /**
     * @brief 析构 MobileNet 基类实现。
     */
    ~MobileNet() override = default;

    /**
     * @brief 获取模型显示名称。
     * @return `MobileNet`。
     */
    std::string name() const noexcept override
    {
        return "MobileNet";
    }

    /**
     * @brief MobileNet 主干支持仅 batch 维动态的 TensorRT profile。
     * @return 始终返回 true。
     */
    static constexpr bool dynamicBatch = true;
    bool supportsDynamicBatch() const noexcept override
    {
        return dynamicBatch;
    }
};

/**
 * @brief MobileNetV2 模型实现。
 */
class MobileNetV2 : public MobileNet
{
public:
    /**
     * @brief 返回模型注册 key。
     * @return 小写模型名称 `mobilenet_v2`。
     */
    static constexpr const char *key() noexcept
    {
        return "mobilenet_v2";
    }

    /**
     * @brief 获取模型显示名称。
     * @return `MobileNetV2`。
     */
    std::string name() const noexcept override
    {
        return "MobileNetV2";
    }

    /**
     * @brief 构建 MobileNetV2 的 TensorRT 网络。
     * @param network TensorRT 网络定义。
     * @param weights_map 权重映射表。
     */
    void buildNetwork(nvinfer1::INetworkDefinition *network, const WeightsMap &weights_map) override;
};

/**
 * @brief MobileNetV3 Large 模型实现。
 */
class MobileNetV3Large : public MobileNet
{
public:
    /**
     * @brief 返回模型注册 key。
     * @return 小写模型名称 `mobilenet_v3_large`。
     */
    static constexpr const char *key() noexcept
    {
        return "mobilenet_v3_large";
    }

    /**
     * @brief 获取模型显示名称。
     * @return `MobileNetV3Large`。
     */
    std::string name() const noexcept override
    {
        return "MobileNetV3Large";
    }

    /**
     * @brief 构建 MobileNetV3 Large 的 TensorRT 网络。
     * @param network TensorRT 网络定义。
     * @param weights_map 权重映射表。
     */
    void buildNetwork(nvinfer1::INetworkDefinition *network, const WeightsMap &weights_map) override;
};

/**
 * @brief MobileNetV3 Small 模型实现。
 */
class MobileNetV3Small : public MobileNet
{
public:
    static std::vector<std::string> commonFeatures() { return {"features.5", "features.11", "features.12"}; }

    /**
     * @brief 返回模型注册 key。
     * @return 小写模型名称 `mobilenet_v3_small`。
     */
    static constexpr const char *key() noexcept
    {
        return "mobilenet_v3_small";
    }

    /**
     * @brief 获取模型显示名称。
     * @return `MobileNetV3Small`。
     */
    std::string name() const noexcept override
    {
        return "MobileNetV3Small";
    }

    /**
     * @brief 构建 MobileNetV3 Small 的 TensorRT 网络。
     * @param network TensorRT 网络定义。
     * @param weights_map 权重映射表。
     */
    void buildNetwork(nvinfer1::INetworkDefinition *network, const WeightsMap &weights_map) override;
};

} // namespace irt::model
