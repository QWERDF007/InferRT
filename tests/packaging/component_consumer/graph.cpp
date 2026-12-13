#include <inferrt/core/HostTensor.hpp>
#include <inferrt/model/BackendRuntime.hpp>

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <stdexcept>

#if __has_include(<inferrt/model/ModelFactory.hpp>)
#    error A graph-only package must not advertise native model builders
#endif

namespace {
using namespace irt::model;

void check(const char *target, bool enabled)
{
    const auto runtime = ModelRuntime::parse(target);
    if (!enabled)
    {
        try
        {
            CreateBackendRuntime(runtime.backend());
        }
        catch (const irt::Exception &e)
        {
            if (e.code() == irt::Status::ERROR_NOT_IMPLEMENTED)
                return;
            throw;
        }
        throw std::runtime_error("Disabled backend was available");
    }

    auto         model = loadGraph("neg.onnx", runtime);
    IModelConfig config;
    config.setRuntime(ModelRuntime::parse("tensorrt:gpu"));
    try
    {
        model->load("neg.onnx", config, "neg");
        throw std::runtime_error("Backend accepted a mismatched configuration");
    }
    catch (const irt::Exception &e)
    {
        if (e.code() != irt::Status::ERROR_INVALID_ARGUMENT)
            throw;
    }
#if !INFERRT_ENABLE_CUDA
    if (runtime.backend() == ModelRuntime::Backend::ONNXRuntime)
    {
        config.setRuntime(ModelRuntime::parse("onnxruntime:gpu"));
        try
        {
            model->load("neg.onnx", config, "neg");
            throw std::runtime_error("CUDA provider available in a CPU-only package");
        }
        catch (const irt::Exception &e)
        {
            if (e.code() != irt::Status::ERROR_NOT_IMPLEMENTED)
                throw;
        }
    }
#endif
    auto session = model->createSession();
    session->setTensorShape("x", {2, 2});
    auto       input  = irt::HostTensor::fromVector<float>({2, 2}, {1, -2, 3, -4});
    auto       output = irt::HostTensor::fromVector<float>({2, 2}, {0, 0, 0, 0});
    std::array bindings{output.asBufferView("y"), input.asBufferView("x")};
    model->executeSession(*session, bindings);
    if (!std::ranges::equal(output.asSpan<float>(), std::array{-1.f, 2.f, -3.f, 4.f}))
        throw std::runtime_error("Unexpected Neg result");
    std::cout << target << " Neg passed\n";
}
} // namespace

int main()
try
{
    // ONNX IR 8, opset 13, y = Neg(x), both float[N, 2]. No exporter dependency at test time.
    constexpr unsigned char graph[]{
        0x08, 0x08, 0x3a, 0x3e, 0x0a, 0x0b, 0x0a, 0x01, 0x78, 0x12, 0x01, 0x79, 0x22, 0x03, 0x4e, 0x65, 0x67, 0x12,
        0x03, 0x6e, 0x65, 0x67, 0x5a, 0x14, 0x0a, 0x01, 0x78, 0x12, 0x0f, 0x0a, 0x0d, 0x08, 0x01, 0x12, 0x09, 0x0a,
        0x03, 0x12, 0x01, 0x4e, 0x0a, 0x02, 0x08, 0x02, 0x62, 0x14, 0x0a, 0x01, 0x79, 0x12, 0x0f, 0x0a, 0x0d, 0x08,
        0x01, 0x12, 0x09, 0x0a, 0x03, 0x12, 0x01, 0x4e, 0x0a, 0x02, 0x08, 0x02, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x0d};
    std::ofstream file("neg.onnx", std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char *>(graph), sizeof(graph));
    file.close();
    check("tensorrt:gpu", false);
    check("onnxruntime:cpu", INFERRT_BUILD_ONNX);
    check("openvino:cpu", INFERRT_BUILD_OPENVINO);
    return 0;
}
catch (const std::exception &e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
