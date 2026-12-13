#include <DetectionDisplay.hpp>
#include <SampleSupport.hpp>

#include <PreparedImages.hpp>
#include <cuda_runtime_api.h>
#include <cxxopts.hpp>
#include <inferrt/core/Exception.hpp>
#include <inferrt/model/Buffers.hpp>
#include <inferrt/model/Detector.hpp>
#include <inferrt/model/IModel.h>
#include <inferrt/model/Utils.hpp>
#include <inferrt/util/Path.hpp>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using Clock = irt::util::TimingClock;
using irt::model::checkCuda;
using irt::model::DeviceBuffer;
using irt::model::dimsToCsv;
using irt::model::elementCount;
using irt::model::HostBuffer;
using irt::samples::HelpRequested;
using irt::util::elapsedMs;
using irt::util::printTimingStats;
using irt::util::summarizeTimings;
using irt::util::TimingStats;
using irt::util::toLower;

const fs::path kDefaultImagePath{"assets/pics/dog.jpg"};
const fs::path kDefaultLabelPath{"assets/coco80.names"};

enum class DetectionFamily
{
    YOLO,
    RFDETR,
};

/**
 * @brief detection sample 的命令行参数集合。
 */
struct Arguments
{
    irt::PreprocessBackend     preprocess_backend{irt::PreprocessBackend::CPU};
    std::string              model_name;
    fs::path                 weights_file;
    fs::path                 image_path;
    fs::path                 label_file;
    fs::path                 output_image;
    std::string              legacy_anchors;
    int                      input_size{640};
    bool                     input_size_explicit{false};
    int                      batch_min{1};
    int                      batch_opt{1};
    int                      batch_max{1};
    int                      batch_size{1};
    int                      num_classes{80};
    bool                     num_classes_explicit{false};
    int                      max_detections{100};
    float                    conf_threshold{0.25F};
    float                    nms_threshold{0.45F};
    DetectionFamily          family{DetectionFamily::YOLO};
    irt::model::ModelRuntime runtime{};
    irt::model::ModelPrecision precision{irt::model::ModelPrecision::FP32};
    int                      warmup{0};
    int                      repeat{1};
};

struct IterationTiming
{
    double h2d_ms{0.0};
    double inference_ms{0.0};
    double d2h_ms{0.0};

    double totalMs() const noexcept
    {
        return h2d_ms + inference_ms + d2h_ms;
    }
};

DetectionFamily modelFamily(const std::string &model_name)
{
    const std::string normalized = toLower(model_name);
    if (normalized.rfind("rfdetr", 0) == 0 && normalized.find("_seg") == std::string::npos
        && normalized.find("-seg") == std::string::npos)
    {
        return DetectionFamily::RFDETR;
    }
    return DetectionFamily::YOLO;
}

bool isRFDETRSegModelName(const std::string &model_name)
{
    const std::string normalized = toLower(model_name);
    return normalized.rfind("rfdetr", 0) == 0
        && (normalized.find("_seg") != std::string::npos || normalized.find("-seg") != std::string::npos);
}

/**
 * @brief 判断权重文件是否为 ONNX 图。
 *
 * RF-DETR 家族使用 `.onnx` 权重时，sample 会路由到通用 ONNXModel
 * （onnx -> TensorRT parser），而不是原生 `.wts` 逐层构建器。
 */
bool isOnnxWeightsFile(const fs::path &weights_file)
{
    return toLower(weights_file.extension().string()) == ".onnx";
}

const char *modelFamilyName(DetectionFamily family)
{
    return family == DetectionFamily::RFDETR ? "RF-DETR" : "YOLO";
}

std::array<std::array<float, 6>, 3> parseLegacyAnchors(const std::string &text)
{
    if (text.empty())
    {
        return irt::DetectionOptions{}.anchors;
    }

    std::string normalized = text;
    std::replace(normalized.begin(), normalized.end(), ',', ' ');
    std::istringstream iss(normalized);

    std::array<float, 18> flat{};
    for (float &value : flat)
    {
        if (!(iss >> value))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "--legacy-anchors expects 18 comma-separated numbers");
        }
    }

    std::array<std::array<float, 6>, 3> anchors{};
    for (size_t scale = 0; scale < anchors.size(); ++scale)
    {
        for (size_t i = 0; i < anchors[scale].size(); ++i)
        {
            anchors[scale][i] = flat[scale * anchors[scale].size() + i];
        }
    }
    return anchors;
}

/**
 * @brief 构造命令行选项。
 */
cxxopts::Options makeOptions(const char *program_name)
{
    cxxopts::Options options(program_name, "Run InferRT YOLO/RF-DETR detection models on a single image");
    options.add_options()("model,m", "Detection model name, e.g. yolov8n or rfdetr_nano (required)",
                          cxxopts::value<std::string>())(
        "weights-file,w", "Weights/model file (.safetensors, .wts, RF-DETR .pt/.pth, .onnx or OpenVINO IR) (required)", cxxopts::value<std::string>())(
        "image-path,i", "Input image path", cxxopts::value<std::string>()->default_value(""))(
        "label-file,l", "Class label file", cxxopts::value<std::string>()->default_value(""))(
        "output-image,o", "Optional path to save image with boxes", cxxopts::value<std::string>()->default_value(""))(
        "input-size", "Square network input size; YOLO defaults to 640, RF-DETR uses its registered default",
        cxxopts::value<int>())("batch-min", "Minimum native YOLO TensorRT batch profile size",
                               cxxopts::value<int>()->default_value("1"))(
        "batch-opt", "Optimal native YOLO TensorRT batch profile size", cxxopts::value<int>()->default_value("1"))(
        "batch-max", "Maximum native YOLO TensorRT batch profile size", cxxopts::value<int>()->default_value("1"))(
        "batch-size", "Inference batch size; RF-DETR native builds a dynamic 1..N profile, ONNX graphs are static",
        cxxopts::value<int>()->default_value("1"))(
        "classes", "Number of classes used by the YOLO head; for RF-DETR the foreground class count",
        cxxopts::value<int>()->default_value("80"))(
        "conf-threshold", "Confidence threshold", cxxopts::value<float>()->default_value("0.25"))(
        "nms-threshold", "Class-wise NMS IoU threshold", cxxopts::value<float>()->default_value("0.45"))(
        "max-detections", "Maximum detections printed after NMS", cxxopts::value<int>()->default_value("100"))(
        "legacy-anchors", "Legacy YOLOv5 anchors as 18 comma-separated numbers; empty uses COCO defaults",
        cxxopts::value<std::string>()->default_value(""))(
        "runtime", "Model runtime: cpu, gpu:0, cuda:0, or backend:gpu-id (e.g. tensorrt:0)",
        cxxopts::value<std::string>()->default_value("tensorrt:0"))(
        "precision", "TensorRT build precision: fp32 or fp16", cxxopts::value<std::string>()->default_value("fp32"));
    irt::samples::addTimingOptions(options, "Timed inference iterations");
    options.add_options()("h,help", "Show help");
    irt::samples::addPreprocessOption(options);
    return options;
}

/**
 * @brief 解析并校验命令行参数。
 */
Arguments parseArguments(int argc, char *argv[])
{
    auto       options = makeOptions(argv[0]);
    const auto result  = options.parse(argc, argv);
    if (result.count("help"))
    {
        std::cout << options.help() << std::endl;
        std::cout << "Default image: " << kDefaultImagePath.generic_string() << std::endl;
        std::cout << "Default labels: " << kDefaultLabelPath.generic_string() << std::endl;
        throw HelpRequested{};
    }

    if (!result.count("model") || !result.count("weights-file"))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "--model and --weights-file are required");
    }

    Arguments args;
    args.preprocess_backend = irt::samples::preprocessBackend(result);
    args.model_name = result["model"].as<std::string>();
    if (isRFDETRSegModelName(args.model_name))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "RF-DETR segmentation models must be run with inferrt_sample_segmentation");
    }
    args.family              = modelFamily(args.model_name);
    args.weights_file        = result["weights-file"].as<std::string>();
    args.image_path          = result["image-path"].as<std::string>();
    args.label_file          = result["label-file"].as<std::string>();
    args.output_image        = result["output-image"].as<std::string>();
    args.input_size_explicit = result.count("input-size") != 0U;
    args.input_size          = args.input_size_explicit ? result["input-size"].as<int>() : 640;
    args.batch_min           = result["batch-min"].as<int>();
    args.batch_opt           = result["batch-opt"].as<int>();
    args.batch_max           = result["batch-max"].as<int>();
    args.batch_size          = result["batch-size"].as<int>();
    args.num_classes         = result["classes"].as<int>();
    args.num_classes_explicit = result.count("classes") != 0U;
    args.conf_threshold      = result["conf-threshold"].as<float>();
    args.nms_threshold       = result["nms-threshold"].as<float>();
    args.max_detections      = result["max-detections"].as<int>();
    args.legacy_anchors      = result["legacy-anchors"].as<std::string>();
    args.runtime             = irt::model::ModelRuntime::parse(result["runtime"].as<std::string>());
    const std::string precision_name = toLower(result["precision"].as<std::string>());
    if (precision_name == "fp16")
    {
        args.precision = irt::model::ModelPrecision::FP16;
    }
    else if (precision_name != "fp32")
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "--precision must be fp32 or fp16");
    }
    const auto timing        = irt::samples::parseTimingOptions(result);
    args.warmup              = timing.warmup;
    args.repeat              = timing.repeat;

    if (args.family == DetectionFamily::RFDETR)
    {
        if (result.count("conf-threshold") == 0U)
        {
            args.conf_threshold = 0.35F;
        }
        if (result.count("nms-threshold") == 0U)
        {
            args.nms_threshold = 0.50F;
        }
    }

    if (args.family == DetectionFamily::YOLO && (args.input_size <= 0 || args.input_size % 32 != 0))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "--input-size must be positive and divisible by 32");
    }
    if (args.family == DetectionFamily::RFDETR && args.input_size_explicit && args.input_size <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "--input-size must be positive");
    }
    if (args.batch_min <= 0 || args.batch_min > args.batch_opt || args.batch_opt > args.batch_max)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "batch profile must satisfy 1 <= --batch-min <= --batch-opt <= --batch-max");
    }
    if (args.batch_size <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "--batch-size must be positive");
    }
    if (!isOnnxWeightsFile(args.weights_file) && args.batch_size > args.batch_max)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "--batch-size must not exceed --batch-max for the native profile");
    }
    if (args.family == DetectionFamily::RFDETR && args.batch_size > 1 && !isOnnxWeightsFile(args.weights_file)
        && !args.input_size_explicit)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "RF-DETR --batch-size > 1 requires an explicit --input-size");
    }
    if (args.batch_min != 1)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "the single-image detection sample requires --batch-min=1");
    }
    if (args.num_classes <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "--classes must be positive");
    }
    if (args.conf_threshold < 0.0F || args.conf_threshold > 1.0F || args.nms_threshold < 0.0F
        || args.nms_threshold > 1.0F)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "thresholds must be in [0, 1]");
    }
    if (args.max_detections <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "--max-detections must be positive");
    }
    return args;
}

} // namespace

/**
 * @brief 运行单张图片检测模型，由 SDK 逐图解码与抑制重叠框。
 */
int main(int argc, char *argv[])
{
    try
    {
        const Arguments args = parseArguments(argc, argv);
        std::cout << "Config: runtime=" << args.runtime.toString() << ", preprocess=" << irt::preprocessBackendName(args.preprocess_backend) << '\n';
        if (!irt::model::isSupportedModel(args.model_name))
        {
            std::cerr << "Unsupported model: " << args.model_name << std::endl;
            return -1;
        }
        const bool native_weights = irt::model::isModelWeightsFile(args.weights_file);

        fs::path project_root = irt::util::findProjectRoot(argv[0], {kDefaultImagePath, kDefaultLabelPath}, __FILE__);
        fs::path image_path   = args.image_path.empty() ? project_root / kDefaultImagePath : args.image_path;
        fs::path label_path   = args.label_file.empty() ? project_root / kDefaultLabelPath : args.label_file;

        auto config = std::make_unique<irt::model::IModelConfig>();
        config->setRuntime(args.runtime);
        config->setPrecision(args.precision);
        if (native_weights)
        {
            if (args.family == DetectionFamily::YOLO)
            {
                config->setInputShape(irt::Shape{args.batch_opt, 3, args.input_size, args.input_size});
                if (args.batch_min != args.batch_max)
                {
                    config->setDynamicBatchRange(args.batch_min, args.batch_opt, args.batch_max);
                }
                config->setNumClasses(args.num_classes);
                config->setOutputTensorNames({"output0", "output1", "output2"});
            }
            else if (args.num_classes_explicit)
            {
                config->setNumClasses(args.num_classes);
            }
            if (args.family == DetectionFamily::RFDETR && args.input_size_explicit)
            {
                config->setInputShape(irt::Shape{args.batch_max, 3, args.input_size, args.input_size});
                if (args.batch_max > 1)
                {
                    config->setDynamicBatchRange(1, args.batch_opt, args.batch_max);
                }
            }
        }

        const std::string runtime_model_name
            = native_weights ? args.model_name : "onnx";
        auto model = irt::model::CreateModel(runtime_model_name, std::move(config));
        if (!model)
        {
            std::cerr << "Failed to create model: " << runtime_model_name << std::endl;
            return -1;
        }
        model->setLogLevel(irt::model::LogLevel::Info);

        std::cout << "Building or loading model..." << std::endl;
        const auto build_start = Clock::now();
        model->buildOrLoad(args.weights_file.string());
        const auto build_end = Clock::now();
        std::cout << "Model loaded successfully." << std::endl;

        std::cout << "Loading image: " << image_path.generic_string() << std::endl;
        cv::Mat image = cv::imread(image_path.string());
        if (image.empty())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to read image: %s",
                                 image_path.string().c_str());
        }

        const auto input_names  = model->ioTensorNames(irt::TensorIOMode::Input);
        const auto output_names = model->ioTensorNames(irt::TensorIOMode::Output);
        const bool output_contract_ok
            = args.family == DetectionFamily::RFDETR ? output_names.size() == 2U : (output_names.size() == 3U || output_names.size() == 1U);
        if (input_names.size() != 1 || !output_contract_ok)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "%s detection sample expects one input and %s outputs", modelFamilyName(args.family),
                                 args.family == DetectionFamily::RFDETR ? "two" : "one or three");
        }

        if (args.family == DetectionFamily::YOLO)
        {
            model->setTensorShape(input_names.front(),
                                  irt::Shape{args.batch_size, 3, args.input_size, args.input_size});
        }
        else if (args.family == DetectionFamily::RFDETR && args.batch_max > 1)
        {
            const irt::Shape engine_dims = model->tensorShape(input_names.front());
            model->setTensorShape(input_names.front(),
                                  irt::Shape{args.batch_size, 3, engine_dims[2], engine_dims[3]});
        }
        const irt::Shape input_dims = model->tensorShape(input_names.front());
        if (input_dims.rank() != 4 || input_dims[0] != args.batch_size || input_dims[1] != 3)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Unexpected input shape: %s (expected batch=%d, 3 channels)", dimsToCsv(input_dims).c_str(),
                                 args.batch_size);
        }

        const auto         preprocess_start = Clock::now();
        const bool uses_tensorrt = args.runtime.backend() == irt::model::ModelRuntime::Backend::TensorRT;
        const auto stream        = uses_tensorrt ? reinterpret_cast<cudaStream_t>(model->resolveExecutionStream()) : nullptr;
        auto spec = irt::detectionPreprocess({int(input_dims[3]), int(input_dims[2])},
                                             args.family == DetectionFamily::RFDETR);
        irt::samples::PreparedImages input(std::vector<cv::Mat>(size_t(input_dims[0]), image), spec,
                                           args.preprocess_backend, uses_tensorrt, stream);
        const auto                   preprocess_end = Clock::now();

        std::vector<irt::Shape> output_dims;
        std::vector<DeviceBuffer>   device_outputs;
        std::vector<HostBuffer>     host_outputs;
        output_dims.reserve(output_names.size());
        device_outputs.reserve(output_names.size());
        host_outputs.reserve(output_names.size());

        for (const auto &output_name : output_names)
        {
            const auto dims = model->tensorShape(output_name);
            const auto type = model->tensorDataType(output_name);
            if (type != irt::TensorDataType::F32)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Detection sample expects float32 outputs");
            }
            output_dims.push_back(dims);
            if (uses_tensorrt)
            {
                device_outputs.emplace_back(elementCount(dims), type);
            }
            host_outputs.emplace_back(elementCount(dims), type);
            std::cout << "Output " << output_name << " shape: " << dimsToCsv(dims) << std::endl;
        }

        std::vector<irt::BufferView> buffers;
        buffers.reserve(1 + output_names.size());
        buffers.push_back(input.binding(input_names.front()));
        for (size_t i = 0; i < output_names.size(); ++i)
        {
            buffers.push_back(uses_tensorrt
                              ? irt::BufferView::fromBytes(device_outputs[i].data(), device_outputs[i].sizeBytes(),
                                                               irt::MemoryKind::DEVICE, output_names[i])
                              : irt::BufferView::fromBytes(host_outputs[i].data(), host_outputs[i].sizeBytes(),
                                                               irt::MemoryKind::HOST, output_names[i]));
        }

        auto run_inference_once = [&]() -> IterationTiming
        {
            IterationTiming timing;

            const auto h2d_start = Clock::now();
            input.transfer();
            const auto h2d_end = Clock::now();
            timing.h2d_ms      = elapsedMs(h2d_start, h2d_end);

            const auto inference_start = Clock::now();
            model->infer(buffers, reinterpret_cast<std::uintptr_t>(stream), true);
            if (uses_tensorrt)
            {
                checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(inference)");
            }
            const auto inference_end = Clock::now();
            timing.inference_ms      = elapsedMs(inference_start, inference_end);

            const auto d2h_start = Clock::now();
            if (uses_tensorrt)
            {
                for (size_t i = 0; i < host_outputs.size(); ++i)
                {
                    checkCuda(cudaMemcpyAsync(host_outputs[i].data(), device_outputs[i].data(),
                                              host_outputs[i].sizeBytes(), cudaMemcpyDeviceToHost, stream),
                              "cudaMemcpyAsync(D2H output)");
                }
                checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(D2H output)");
            }
            const auto d2h_end = Clock::now();
            timing.d2h_ms      = elapsedMs(d2h_start, d2h_end);
            return timing;
        };

        std::cout << "Running inference warmup=" << args.warmup << ", repeat=" << args.repeat << "..." << std::endl;
        for (int i = 0; i < args.warmup; ++i)
        {
            (void)run_inference_once();
        }

        std::vector<double> h2d_times_ms;
        std::vector<double> inference_times_ms;
        std::vector<double> d2h_times_ms;
        std::vector<double> end_to_end_times_ms;
        h2d_times_ms.reserve(static_cast<size_t>(args.repeat));
        inference_times_ms.reserve(static_cast<size_t>(args.repeat));
        d2h_times_ms.reserve(static_cast<size_t>(args.repeat));
        end_to_end_times_ms.reserve(static_cast<size_t>(args.repeat));
        const auto infer_start = Clock::now();
        for (int i = 0; i < args.repeat; ++i)
        {
            const auto timing = run_inference_once();
            h2d_times_ms.push_back(timing.h2d_ms);
            inference_times_ms.push_back(timing.inference_ms);
            d2h_times_ms.push_back(timing.d2h_ms);
            end_to_end_times_ms.push_back(timing.totalMs());
        }
        const auto infer_end = Clock::now();

        auto labels = irt::samples::readLabelNames(label_path);
        const auto postprocess_start = Clock::now();
        std::vector<irt::DetectionTensor> tensors;
        for (size_t i = 0; i < output_names.size(); ++i)
            tensors.push_back({output_names[i], output_dims[i],
                               {static_cast<const float *>(host_outputs[i].data()), output_dims[i].elementCount()}});
        irt::DetectionOptions decode;
        decode.labels = std::move(labels);
        decode.min_score = args.conf_threshold;
        decode.nms_threshold = args.nms_threshold;
        decode.max_detections = args.max_detections;
        decode.input_size = {int(input_dims[3]), int(input_dims[2])};
        decode.classes = args.family == DetectionFamily::YOLO ? args.num_classes : 0;
        decode.anchors = parseLegacyAnchors(args.legacy_anchors);
        auto batch = irt::decodeDetections(tensors, std::vector<cv::Size>(args.batch_size, image.size()), decode);
        const auto postprocess_end = Clock::now();

        // The timing batch repeats one image. Display only its first result.
        const auto &detections = batch.front();
        irt::samples::printDetections(detections);
        irt::samples::drawDetections(image, detections, args.output_image);

        const auto h2d_stats        = summarizeTimings(h2d_times_ms);
        const auto inference_stats  = summarizeTimings(inference_times_ms);
        const auto d2h_stats        = summarizeTimings(d2h_times_ms);
        const auto end_to_end_stats = summarizeTimings(end_to_end_times_ms);
        std::cout << "Timing: build_or_load=" << elapsedMs(build_start, build_end)
                  << " ms, preprocess=" << elapsedMs(preprocess_start, preprocess_end) << " ms";
        printTimingStats(std::cout, "h2d", h2d_stats);
        printTimingStats(std::cout, "inference", inference_stats);
        printTimingStats(std::cout, "d2h", d2h_stats);
        printTimingStats(std::cout, "end_to_end", end_to_end_stats);
        if (args.batch_size > 1)
        {
            std::cout << "Per-image (batch=" << args.batch_size << "): h2d="
                      << h2d_stats.avg_ms / static_cast<double>(args.batch_size)
                      << " ms, inference=" << inference_stats.avg_ms / static_cast<double>(args.batch_size)
                      << " ms, d2h=" << d2h_stats.avg_ms / static_cast<double>(args.batch_size)
                      << " ms, end_to_end=" << end_to_end_stats.avg_ms / static_cast<double>(args.batch_size) << " ms"
                      << std::endl;
        }
        std::cout << ", timed_loop_wall=" << elapsedMs(infer_start, infer_end)
                  << " ms, postprocess=" << elapsedMs(postprocess_start, postprocess_end) << " ms" << std::endl;
        std::cout << "Done!" << std::endl;
        return 0;
    }
    catch (const HelpRequested &)
    {
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
}
