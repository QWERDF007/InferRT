#include "priv/BackendRuntime.hpp"
#include "priv/OnnxGraph.hpp"

#include <gtest/gtest.h>

#include <array>

using namespace irt::model;
using namespace irt::model::priv;

// A negative reduction axis and an omitted Clip input exercise signed varints and empty strings.
TEST(PortableModel, InMemoryGraphRunsOnEnabledDevices)
{
    const float cap = 4.f;
    OnnxGraph   graph("capped maximum");
    graph.inputs.push_back({
        "input",
        OnnxType::Float,
        {-1, 3}
    });
    graph.initializers.push_back({
        "cap",
        OnnxType::Float,
        {},
        {reinterpret_cast<const char *>(&cap), sizeof(cap)}
    });
    graph.nodes.push_back({
        "ReduceMax",
        {"input"},
        {"max"},
        {{"axes", std::vector<int64_t>{-1}}, {"keepdims", int64_t(1)}}
    });
    graph.nodes.push_back({
        "Clip",
        {"max", "", "cap"},
        {"output"},
        {}
    });
    graph.outputs.push_back({
        "output",
        OnnxType::Float,
        {-1, 1}
    });
    auto bytes = std::make_shared<const std::string>(graph.serialize());
    for (auto target : {"onnxruntime:cpu", "onnxruntime:0", "openvino:cpu", "openvino:0"})
    {
        SCOPED_TRACE(target);
        IModelConfig config;
        config.setRuntime(ModelRuntime::parse(target));
        if ((config.runtime().backend() == ModelRuntime::Backend::ONNXRuntime && !INFERRT_BUILD_ONNX)
            || (config.runtime().backend() == ModelRuntime::Backend::OpenVINO && !INFERRT_BUILD_OPENVINO))
            continue;
        auto runtime = CreateBackendRuntime(config.runtime().backend());
        dynamic_cast<OnnxMemoryRuntime &>(*runtime).loadOnnx(bytes, config, "capped maximum", {});
        auto session = runtime->createSession();
        session->setTensorShape("input", irt::Shape{
                                             {2, 3}
        });
        float                          x[]{-2, -7, -3, 8, 0, 1}, y[2]{};
        std::array<irt::BufferView, 2> io{irt::BufferView::fromBytes(x, sizeof(x), irt::MemoryKind::HOST, "input"),
                                          irt::BufferView::fromBytes(y, sizeof(y), irt::MemoryKind::HOST, "output")};
        session->execute(io, {});
        EXPECT_FLOAT_EQ(y[0], -2.f);
        EXPECT_FLOAT_EQ(y[1], 4.f);
    }
}
