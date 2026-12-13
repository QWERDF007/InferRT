#pragma once

#include "IModelImpl.hpp"

namespace irt::model {

/**
 * @brief AlexNet 模型实现。
 */
class AlexNet : public priv::IModelImpl
{
public:
    static std::vector<std::string> commonFeatures() { return {"pool1", "pool2", "pool3", "avgpool", "fc1", "fc2"}; }

    /**
     * @brief 返回模型注册 key。
     * @return 小写模型名称 `alexnet`。
     */
    static constexpr const char *key() noexcept
    {
        return "alexnet";
    }

    /**
     * @brief 构造 AlexNet 模型实现。
     */
    explicit AlexNet()
        : priv::IModelImpl() {};

    /**
     * @brief 析构 AlexNet 模型实现。
     */
    ~AlexNet() override = default;

    /**
     * @brief 获取模型显示名称。
     * @return `AlexNet`。
     */
    std::string name() const noexcept
    {
        return "AlexNet";
    }

    /**
     * @brief 构建 AlexNet 的 TensorRT 网络。
     * @param network TensorRT 网络定义。
     * @param weights_map 权重映射表。
     */
    void buildNetwork(nvinfer1::INetworkDefinition *network, const WeightsMap &weights_map) override;
};

} // namespace irt::model
