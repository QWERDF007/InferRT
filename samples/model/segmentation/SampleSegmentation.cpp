#include "../CocoLabels.hpp"

#include <PreparedImages.hpp>
#include <cuda_runtime_api.h>
#include <cxxopts.hpp>
#include <inferrt/core/Exception.hpp>
#include <inferrt/model/Buffers.hpp>
#include <inferrt/model/IModel.h>
#include <inferrt/model/InstanceSegmenter.hpp>
#include <inferrt/model/Utils.hpp>
#include <inferrt/util/Path.hpp>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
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

enum class SegmentationFamily
{
    RFDETR,
    YOLOV8,
};

/**
 * @brief 单图实例分割示例的命令行参数。
 */
struct Arguments
{
    irt::PreprocessBackend   preprocess_backend{irt::PreprocessBackend::CPU};
    std::string              model_name;
    fs::path                 weights_file;
    fs::path                 image_path;
    fs::path                 label_file;
    fs::path                 output_image;
    int                      input_size{0};
    bool                     input_size_explicit{false};
    int                      num_classes{80};
    float                    conf_threshold{0.35F};
    float                    mask_threshold{0.0F};
    float                    nms_threshold{0.50F};
    int                      max_instances{20};
    SegmentationFamily       family{SegmentationFamily::RFDETR};
    irt::model::ModelRuntime runtime{};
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

bool isRFDETRSegModelName(const std::string &model_name)
{
    const std::string normalized = toLower(model_name);
    return normalized.rfind("rfdetr", 0) == 0
        && (normalized.find("_seg") != std::string::npos || normalized.find("-seg") != std::string::npos);
}

bool isYOLOv8SegModelName(const std::string &model_name)
{
    const std::string normalized = toLower(model_name);
    return normalized.rfind("yolov8", 0) == 0
        && (normalized.find("_seg") != std::string::npos || normalized.find("-seg") != std::string::npos);
}

SegmentationFamily modelFamily(const std::string &model_name)
{
    if (isRFDETRSegModelName(model_name))
    {
        return SegmentationFamily::RFDETR;
    }
    if (isYOLOv8SegModelName(model_name))
    {
        return SegmentationFamily::YOLOV8;
    }
    throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                         "Segmentation sample expects RF-DETR-Seg or YOLOv8-Seg model");
}

const char *modelFamilyName(SegmentationFamily family)
{
    return family == SegmentationFamily::RFDETR ? "RF-DETR-Seg" : "YOLOv8-Seg";
}

void display(const cv::Mat &image, const irt::Instances &instances, const fs::path &path)
{
    std::cout << "\nInstances: " << instances.size() << '\n';
    cv::Mat visual = image.clone();
    const auto colorFor = [&](size_t i)
    {
        const unsigned seed = unsigned(instances[i].class_id) * 37u + unsigned(i) * 13u;
        return cv::Scalar((seed * 3 + 80) % 255, (seed * 7 + 120) % 255, (seed * 11 + 160) % 255);
    };
    // Draw higher scoring masks last and blend once, before adding outlines and labels.
    for (size_t i = instances.size(); i > 0; --i)
        visual.setTo(colorFor(i - 1), instances[i - 1].mask);
    cv::addWeighted(image, .55, visual, .45, 0, visual);
    for (size_t i = 0; i < instances.size(); ++i)
    {
        const auto &hit = instances[i];
        std::cout << std::fixed << std::setprecision(4) << "#" << i << " score=" << hit.score
                  << " class=" << hit.class_id << " (" << hit.label << ") box=[" << hit.x1 << ", " << hit.y1 << ", "
                  << hit.x2 << ", " << hit.y2 << "] pixels=" << cv::countNonZero(hit.mask) << '\n';
        const auto color = colorFor(i);
        const cv::Point origin(cvRound(hit.x1), cvRound(hit.y1));
        cv::rectangle(visual, origin, cv::Point(cvRound(hit.x2), cvRound(hit.y2)), color, 2);
        std::ostringstream text;
        text << hit.label << ' ' << std::fixed << std::setprecision(2) << hit.score;
        cv::putText(visual, text.str(), {origin.x, std::max(16, origin.y - 4)}, cv::FONT_HERSHEY_SIMPLEX, .5, color, 2,
                    cv::LINE_AA);
    }
    if (!path.parent_path().empty())
        fs::create_directories(path.parent_path());
    if (!cv::imwrite(path.string(), visual))
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to write image: %s", path.string().c_str());
    std::cout << "Saved segmentation image to: " << fs::absolute(path).string() << '\n';
}

cxxopts::Options makeOptions(const char *program_name)
{
    cxxopts::Options options(program_name, "Run image-only instance segmentation models");
    options.add_options()("model,m", "Model key, e.g. rfdetr_seg_nano or yolov8n_seg (required)",
                          cxxopts::value<std::string>())("weights-file,w", "Native weights or ONNX graph",
                                                         cxxopts::value<std::string>())(
        "image-path,i", "Input image path", cxxopts::value<std::string>()->default_value(""))(
        "label-file,l", "Optional class label file", cxxopts::value<std::string>()->default_value(""))(
        "output-image,o", "Path to save mask overlay", cxxopts::value<std::string>()->default_value(""))(
        "input-size", "Optional square network input size; default uses the registered model size",
        cxxopts::value<int>())("conf-threshold", "Instance confidence threshold",
                               cxxopts::value<float>()->default_value("0.35"))(
        "num-classes", "Number of YOLO classes; ignored by RF-DETR-Seg", cxxopts::value<int>()->default_value("80"))(
        "mask-threshold", "Mask logit threshold", cxxopts::value<float>()->default_value("0.0"))(
        "nms-threshold", "Class-wise NMS IoU threshold", cxxopts::value<float>()->default_value("0.50"))(
        "max-instances", "Maximum instances to draw", cxxopts::value<int>()->default_value("20"))(
        "runtime", "Model runtime: gpu:0, cuda:0, or backend:gpu-id (e.g. tensorrt:0)",
        cxxopts::value<std::string>()->default_value("tensorrt:0"));
    irt::samples::addTimingOptions(options, "Timed inference iterations");
    options.add_options()("h,help", "Show help");
    irt::samples::addPreprocessOption(options);
    return options;
}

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
    args.preprocess_backend  = irt::samples::preprocessBackend(result);
    args.model_name          = result["model"].as<std::string>();
    args.weights_file        = result["weights-file"].as<std::string>();
    args.image_path          = result["image-path"].as<std::string>();
    args.label_file          = result["label-file"].as<std::string>();
    args.output_image        = result["output-image"].as<std::string>();
    args.input_size_explicit = result.count("input-size") != 0U;
    args.input_size          = args.input_size_explicit ? result["input-size"].as<int>() : 0;
    args.num_classes         = result["num-classes"].as<int>();
    args.conf_threshold      = result["conf-threshold"].as<float>();
    args.mask_threshold      = result["mask-threshold"].as<float>();
    args.nms_threshold       = result["nms-threshold"].as<float>();
    args.max_instances       = result["max-instances"].as<int>();
    args.runtime             = irt::model::ModelRuntime::parse(result["runtime"].as<std::string>());
    const auto timing        = irt::samples::parseTimingOptions(result);
    args.warmup              = timing.warmup;
    args.repeat              = timing.repeat;
    args.family              = modelFamily(args.model_name);

    if (args.input_size_explicit && args.input_size <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "--input-size must be positive");
    }
    if (args.family == SegmentationFamily::YOLOV8 && args.input_size_explicit && args.input_size % 32 != 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "YOLO input size must be divisible by 32");
    }
    if (args.num_classes <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "--num-classes must be positive");
    }
    if (args.conf_threshold < 0.0F || args.conf_threshold > 1.0F || args.nms_threshold < 0.0F
        || args.nms_threshold > 1.0F)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "thresholds must be in [0, 1]");
    }
    if (args.max_instances <= 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "--max-instances must be positive");
    }
    return args;
}

} // namespace

int main(int argc, char *argv[])
{
    try
    {
        const Arguments args = parseArguments(argc, argv);
        std::cout << "Config: runtime=" << args.runtime.toString()
                  << ", preprocess=" << irt::preprocessBackendName(args.preprocess_backend) << '\n';
        if (!irt::model::isSupportedModel(args.model_name))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unsupported model: %s", args.model_name.c_str());
        }

        const fs::path project_root
            = irt::util::findProjectRoot(argv[0], {kDefaultImagePath, kDefaultLabelPath}, __FILE__);
        const fs::path image_path  = args.image_path.empty() ? (project_root / kDefaultImagePath) : args.image_path;
        const fs::path label_path  = args.label_file.empty() ? (project_root / kDefaultLabelPath) : args.label_file;
        const fs::path output_path = args.output_image.empty()
                                       ? (fs::current_path() / (args.model_name + "_segmentation.jpg"))
                                       : args.output_image;

        auto config = std::make_unique<irt::model::IModelConfig>();
        config->setRuntime(args.runtime);
        if (args.input_size_explicit)
        {
            config->setInputShape(irt::Shape{1, 3, args.input_size, args.input_size});
        }
        if (args.family == SegmentationFamily::YOLOV8)
        {
            config->setNumClasses(args.num_classes);
        }

        auto model = irt::model::CreateModel(
            irt::model::isModelWeightsFile(args.weights_file) ? args.model_name : "onnx", std::move(config));
        if (!model)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to create model: %s",
                                 args.model_name.c_str());
        }
        model->setLogLevel(irt::model::LogLevel::Info);

        std::cout << "Building or loading " << modelFamilyName(args.family) << " model..." << std::endl;
        const auto build_start = Clock::now();
        model->buildOrLoad(args.weights_file.string());
        const auto build_end = Clock::now();
        std::cout << "Model loaded successfully." << std::endl;

        cv::Mat image = cv::imread(image_path.string(), cv::IMREAD_COLOR);
        if (image.empty())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to load image: %s",
                                 image_path.string().c_str());
        }

        const auto input_names  = model->ioTensorNames(irt::TensorIOMode::Input);
        const auto output_names = model->ioTensorNames(irt::TensorIOMode::Output);
        if (input_names.size() != 1)
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Expected one image input");

        const auto input_dims       = model->tensorShape(input_names.front());
        const auto preprocess_start = Clock::now();
        if (input_dims.rank() != 4 || input_dims[1] != 3 || input_dims[2] <= 0 || input_dims[3] <= 0)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "%s expects Nx3xHxW input, got %s",
                                 modelFamilyName(args.family), dimsToCsv(input_dims).c_str());
        }
        const bool native = args.runtime.backend() == irt::model::ModelRuntime::Backend::TensorRT;
        const auto stream = native ? reinterpret_cast<cudaStream_t>(model->resolveExecutionStream()) : nullptr;
        const auto spec   = irt::detectionPreprocess({int(input_dims[3]), int(input_dims[2])},
                                                     args.family == SegmentationFamily::RFDETR);
        irt::samples::PreparedImages input({image}, spec, args.preprocess_backend, native, stream);
        const auto                   preprocess_end = Clock::now();

        std::vector<irt::Shape>   output_dims;
        std::vector<DeviceBuffer> device_outputs;
        std::vector<HostBuffer>   host_outputs;
        output_dims.reserve(output_names.size());
        device_outputs.reserve(output_names.size());
        host_outputs.reserve(output_names.size());
        for (const auto &output_name : output_names)
        {
            const auto dims = model->tensorShape(output_name);
            const auto type = model->tensorDataType(output_name);
            if (type != irt::TensorDataType::F32)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                     "Segmentation sample expects float32 outputs");
            }
            output_dims.push_back(dims);
            if (native)
                device_outputs.emplace_back(elementCount(dims), type);
            host_outputs.emplace_back(elementCount(dims), type);
            std::cout << "Output " << output_name << " dims=[" << dimsToCsv(dims) << "]" << std::endl;
        }

        std::vector<irt::BufferView> buffers;
        buffers.reserve(1 + output_names.size());
        buffers.push_back(input.binding(input_names.front()));
        for (size_t index = 0; index < host_outputs.size(); ++index)
        {
            if (!native)
                buffers.push_back(irt::BufferView::fromBytes(host_outputs[index].data(),
                                                             host_outputs[index].sizeBytes(), irt::MemoryKind::HOST,
                                                             output_names[index]));
            else
                buffers.push_back(irt::BufferView::fromBytes(device_outputs[index].data(),
                                                             device_outputs[index].sizeBytes(), irt::MemoryKind::DEVICE,
                                                             output_names[index]));
        }

        auto run_inference_once = [&]() -> IterationTiming
        {
            IterationTiming timing;

            if (!native)
            {
                const auto start = Clock::now();
                model->infer(buffers);
                timing.inference_ms = elapsedMs(start, Clock::now());
                return timing;
            }
            const auto h2d_start = Clock::now();
            input.transfer();
            const auto h2d_end = Clock::now();
            timing.h2d_ms      = elapsedMs(h2d_start, h2d_end);

            const auto inference_start = Clock::now();
            model->infer(buffers, reinterpret_cast<std::uintptr_t>(stream), true);
            checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(RF-DETR-Seg inference)");
            const auto inference_end = Clock::now();
            timing.inference_ms      = elapsedMs(inference_start, inference_end);

            const auto d2h_start = Clock::now();
            for (size_t i = 0; i < host_outputs.size(); ++i)
            {
                checkCuda(cudaMemcpyAsync(host_outputs[i].data(), device_outputs[i].data(), host_outputs[i].sizeBytes(),
                                          cudaMemcpyDeviceToHost, stream),
                          "cudaMemcpyAsync(RF-DETR-Seg output)");
            }
            checkCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(RF-DETR-Seg output)");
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

        const auto                        post_start = Clock::now();
        std::vector<irt::DetectionTensor> tensors;
        for (size_t i = 0; i < host_outputs.size(); ++i)
            tensors.push_back({
                output_names[i],
                output_dims[i],
                {static_cast<const float *>(host_outputs[i].data()), host_outputs[i].size()}
            });
        const bool            coco_ids = std::any_of(tensors.begin(), tensors.end(), [](const auto &t)
                                                     { return t.name == "labels" && t.shape.rank() == 3 && t.shape[2] == 91; });
        irt::DetectionOptions options{
            args.conf_threshold,
            args.nms_threshold,
            args.max_instances,
            irt::samples::readDetectionLabels(label_path, coco_ids),
            {int(input_dims[3]), int(input_dims[2])}
        };
        if (args.family == SegmentationFamily::YOLOV8)
            options.classes = args.num_classes;
        const cv::Size sizes[]{image.size()};
        const auto     rows = irt::decodeInstances(tensors, sizes, options, args.mask_threshold);
        display(image, rows.front(), output_path);
        const auto post_end = Clock::now();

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
        std::cout << ", timed_loop_wall=" << elapsedMs(infer_start, infer_end)
                  << " ms, postprocess=" << elapsedMs(post_start, post_end) << " ms" << std::endl;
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
