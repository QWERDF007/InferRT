#pragma once

#include <inferrt/model/BackendRuntime.hpp>
#include "TRTParams.hpp"
#include "TRTUtils.hpp"

#include <NvInfer.h>

#include <functional>

namespace irt::model::priv {

void ConfigureDynamicBatchProfile(nvinfer1::IBuilder &builder, nvinfer1::IBuilderConfig &builder_config,
                                  nvinfer1::INetworkDefinition &network, const IModelConfig &config);

/**
 * @brief TensorRT-specific backend adapter.
 *
 * This header is private to the model implementation.  Public model and core
 * headers depend only on ``IBackendRuntime`` and core tensor descriptors.
 */
class TensorRTBackend final : public irt::model::IBackendRuntime
{
public:
    using NetworkBuildFn = std::function<void(nvinfer1::INetworkDefinition *)>;

    ModelRuntime::Backend backend() const noexcept override;

    void load(const std::string &engine_file, const IModelConfig &config, const std::string &model_name) override;
    irt::ExecutionCapabilities capabilities() const override;
    void save(const std::string &engine_file) const override;
    std::vector<std::string> ioTensorNames(irt::TensorIOMode mode) const override;
    irt::MemoryKind ioMemoryKind(irt::TensorIOMode mode) const noexcept override;
    irt::Shape tensorShape(const std::string &tensor_name) const override;
    bool isInputBatchDynamic(const std::string &tensor_name) const override;
    irt::TensorDataType tensorDataType(const std::string &tensor_name) const override;
    void setTensorShape(const std::string &tensor_name, const irt::Shape &shape) override;
    std::unique_ptr<irt::ITensorRuntimeSession> createSession() const override;

    void setStream(std::uintptr_t stream) override;
    void clearStream() override;
    std::uintptr_t resolveExecutionStream(std::uintptr_t stream_override = 0) override;
    LogLevel logLevel() const noexcept override;
    void setLogLevel(LogLevel level) override;

    TRTParams &params() noexcept;
    const TRTParams &params() const noexcept;
    void initLogger(const std::string &model_name);

    void buildFromNetwork(const std::string &source_file, const std::string &model_name, const IModelConfig &config,
                          NetworkBuildFn build_fn, const TensorRTBackend &previous);

    /** Mark whether this engine exposes feature outputs instead of primary outputs. */
    void setFeatureOnly(bool feature_only) noexcept;

protected:
    void executeNormalized(std::span<const irt::BufferView> buffers, irt::ExecuteOptions options) override;

private:
    TRTParams params_;
    std::unique_ptr<nvinfer1::IHostMemory> build_timings_;
    int       device_id_{0};
    bool      direct_workspace_ready_{false};
};

} // namespace irt::model::priv
