#pragma once

#include <NvInferRuntime.h>
#include <inferrt/model/Export.h>

#include <string>

namespace irt::model::internal {

// TensorRT retains one logger address across builders and runtimes. Only the
// current synchronous call borrows a sink. Worker threads use the default log.
class INFERRT_MODEL_API TensorRTLogScope final
{
public:
    explicit TensorRTLogScope(nvinfer1::ILogger *sink = nullptr) noexcept;
    ~TensorRTLogScope();
    TensorRTLogScope(const TensorRTLogScope &) = delete;
    TensorRTLogScope &operator=(const TensorRTLogScope &) = delete;

    static nvinfer1::ILogger &logger();
    const char *error() const noexcept { return error_.c_str(); }

private:
    class Router;
    TensorRTLogScope   *previous_;
    nvinfer1::ILogger *sink_;
    std::string        error_;
};

} // namespace irt::model::internal
