#pragma once

#include <inferrt/model/Utils.hpp>
#include "Weights.hpp"

namespace irt::model {

/**
 * @brief 将 PyTorch BatchNorm2d 层转换为 TensorRT IScaleLayer。
 *
 * BatchNorm2d 的推理公式为：
 * y = gamma * (x - mean) / sqrt(var + eps) + beta
 *
 * 可重写为 Scale 层的逐通道仿射变换：
 * y = scale * x + shift = (gamma / sqrt(var + eps)) * x + (beta - mean * gamma / sqrt(var + eps))
 *
 * 其中 scale = gamma / sqrt(var + eps)，shift = beta - mean * gamma / sqrt(var + eps)，
 * power 恒为 1。
 *
 * @param network    TensorRT 网络定义
 * @param weights_map 模型权重映射表
 * @param input      输入张量
 * @param lname      BatchNorm 层名前缀
 * @param eps        防止除零的小常数
 * @return IScaleLayer 指针
 */
inline nvinfer1::IScaleLayer *addBatchNorm2d(nvinfer1::INetworkDefinition *network, const WeightsMap &weights_map,
                                             nvinfer1::ITensor &input, std::string lname, float eps)
{
    const auto count = requireWeight(weights_map, lname + ".running_var", "BatchNorm").count;
    if (count <= 0)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Empty BatchNorm channels");
    const auto data = [&](const char *suffix) {
        const auto &w = requireWeight(weights_map, lname + suffix, "BatchNorm", count);
        if (w.type != nvinfer1::DataType::kFLOAT || !w.values)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected float BatchNorm weights");
        return static_cast<const float *>(w.values);
    };
    const auto *gamma = data(".weight"), *beta = data(".bias");
    const auto *mean = data(".running_mean"), *var = data(".running_var");
    std::vector<float> scale(count), shift(count);
    for (int64_t i = 0; i < count; ++i)
    {
        const auto denominator = std::sqrt(var[i] + eps);
        scale[i] = gamma[i] / denominator;
        shift[i] = beta[i] - mean[i] * gamma[i] / denominator;
    }
    auto *layer = network->addScale(input, nvinfer1::ScaleMode::kCHANNEL, ownedFloatVector(std::move(shift)),
                                    ownedFloatVector(std::move(scale)), ownedFloatVector(std::vector<float>(count, 1.F)));
    if (!layer)
        throw Exception(Status::ERROR_INTERNAL, "Cannot create BatchNorm layer %s", lname.c_str());
    return layer;
}

} // namespace irt::model
