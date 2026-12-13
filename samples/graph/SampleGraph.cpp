#include <inferrt/core/HostTensor.hpp>
#include <inferrt/model/BackendRuntime.hpp>
#include <inferrt/vision/CpuImagePreprocessor.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

int main(int argc, char **argv)
try
{
    const bool all = argc == 5 && std::string_view(argv[4]) == "--values";
    if (argc != 4 && !all)
    {
        std::cerr << "Usage: inferrt_sample_graph <onnxruntime:cpu|openvino:cpu> <model> <image> [--values]\n";
        return 2;
    }

    const cv::Mat image = cv::imread(argv[3], cv::IMREAD_COLOR);
    if (image.empty())
        throw std::runtime_error("Could not read image");

    auto model  = irt::model::loadGraph(argv[2], irt::model::ModelRuntime{argv[1]});
    auto inputs = model->inputs();
    if (inputs.size() != 1 || inputs.front().desc.data_type != irt::TensorDataType::F32)
        throw std::runtime_error("Expected one float32 input");

    auto &port  = inputs.front();
    auto &shape = port.desc.shape;
    if (shape.rank() != 4 || (shape[0] != 1 && shape[0] != -1) || shape[1] != 3 || shape[2] <= 0 || shape[3] <= 0
        || shape[2] > std::numeric_limits<int>::max() || shape[3] > std::numeric_limits<int>::max())
        throw std::runtime_error("Expected a single NCHW image with fixed height and width");
    shape[0] = 1;
    model->setInputShape(port.name, shape);

    // ImageNet RGB normalization. The tensor owns the pixels read by the backend.
    irt::HostTensor     input(port.desc);
    irt::PreprocessSpec spec;
    spec.input_width  = static_cast<int>(shape[3]);
    spec.input_height = static_cast<int>(shape[2]);
    auto pixels       = input.asMutableSpan<float>();
    irt::vision::CpuImagePreprocessor(spec).write(image, pixels.data(), pixels.size());

    const auto                   outputs = model->outputs();
    std::vector<irt::HostTensor> results;
    results.reserve(outputs.size());
    std::vector<irt::BufferView> bindings{input.asBufferView(port.name)};
    for (const auto &output : outputs)
    {
        if (output.desc.data_type != irt::TensorDataType::F32)
            throw std::runtime_error("Expected float32 outputs");
        bindings.push_back(results.emplace_back(output.desc).asBufferView(output.name));
    }
    model->execute(bindings);

    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (size_t i = 0; i < outputs.size(); ++i)
    {
        const auto values = results[i].asSpan<float>();
        std::cout << outputs[i].name << ' ' << values.size();
        for (float value : values.first(all ? values.size() : std::min<size_t>(values.size(), 4)))
            std::cout << ' ' << value;
        std::cout << '\n';
    }
    return 0;
}
catch (const std::exception &e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
