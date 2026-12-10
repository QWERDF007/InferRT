/**
 * @file ModelRuntimePlan.hpp
 * @brief 供多个 ExecutionSlot 共享的只读模型执行计划适配器（支持 TensorRT / ONNX Runtime / OpenVINO）。
 */

#pragma once

#include "EngineRuntimePlan.hpp"

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace irt::engine::priv {

/**
 * @brief 在指定运行目标（GPU 设备或 CPU）上加载后端模型，并为同一目标上的多个 Slot 创建独立执行会话。
 *
 * 后端运行时为同目标 Slot 只读共享对象；每个 Slot 通过独立 ``ITensorRuntimeSession``
 * 保存形状和地址绑定状态，因而并发 batch 之间不会相互覆盖。
 */
class ModelRuntimePlan final : public irt::IExecutionPlan
{
public:
    ModelRuntimePlan(const EngineConfig &config, int device_id,
                     const irt::engine::PipelinePlan *pipeline = nullptr);
    ~ModelRuntimePlan() override;

    [[nodiscard]] std::unique_ptr<irt::ITensorRuntimeSession> createSession() const override;
    void executeSession(irt::ITensorRuntimeSession &session, std::span<const irt::BufferView> buffers,
                        irt::ExecuteOptions options = {}) const override;

    [[nodiscard]] std::vector<irt::TensorInfo> inputs() const override;
    [[nodiscard]] std::vector<irt::TensorInfo> outputs() const override;
    [[nodiscard]] irt::ExecutionCapabilities capabilities() const noexcept override;

private:
    std::unique_ptr<irt::IExecutionPlan> backend_;
    std::vector<irt::TensorInfo>         inputs_;
    std::vector<irt::TensorInfo>         outputs_;
    irt::ExecutionCapabilities           capabilities_;
};


} // namespace irt::engine::priv
