#include <PreparedImages.hpp>
#include <SampleSupport.hpp>
#include <cuda_runtime_api.h>
#include <cxxopts.hpp>
#include <inferrt/core/Exception.hpp>
#include <inferrt/model/Buffers.hpp>
#include <inferrt/model/Classifier.hpp>
#include <inferrt/model/IModel.h>
#include <inferrt/model/Utils.hpp>
#include <inferrt/util/File.hpp>
#include <inferrt/util/Path.hpp>
#include <inferrt/util/Timing.hpp>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <span>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using Clock = irt::util::TimingClock;
using irt::model::checkCuda;
using irt::model::dataTypeToString;
using irt::model::dimsToCsv;
using irt::samples::HelpRequested;
using irt::util::elapsedMs;
using irt::util::printTimingStats;
using irt::util::sanitizeFileStem;
using irt::util::summarizeTimings;
using irt::util::TimingStats;
using irt::util::writeBinaryFile;

/**
 * @brief 分类 sample 的命令行参数集合。
 */
struct Arguments
{
    irt::PreprocessBackend   preprocess_backend{irt::PreprocessBackend::CPU};
    std::string              model_name;
    fs::path                 weights_file;
    std::vector<fs::path>    image_paths;
    fs::path                 label_file;
    fs::path                 dump_dir;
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


void printPredictions(const irt::Classifications &predictions)
{
    std::cout << "\nTop-" << predictions.size() << " predictions:\n";
    for (size_t i = 0; i < predictions.size(); ++i)
    {
        const auto &item = predictions[i];
        std::cout << "top: " << (i + 1) << ", score: " << item.score << ", logit: " << item.logit
                  << ", label[" << item.class_id << "]: " << item.label << '\n';
    }
}

void printFeatures(std::span<const float> row)
{
    if (!std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); }))
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Nonfinite feature value");
    std::vector<size_t> indices(row.size());
    std::iota(indices.begin(), indices.end(), size_t{0});
    const auto topk = std::min<size_t>(3, indices.size());
    std::partial_sort(indices.begin(), indices.begin() + topk, indices.end(), [&](size_t a, size_t b) {
        return row[a] == row[b] ? a < b : row[a] > row[b];
    });
    std::cout << "\nTop-" << topk << " feature values:\n";
    for (size_t i = 0; i < topk; ++i)
        std::cout << "top: " << (i + 1) << ", value: " << row[indices[i]] << ", feature[" << indices[i] << "]\n";
}

/**
 * @brief 构造命令行选项定义。
 * @param program_name 可执行文件名。
 * @return cxxopts 选项对象。
 */
cxxopts::Options makeOptions(const char *program_name)
{
    cxxopts::Options options(program_name, "Run InferRT classification models on one image or an image batch");
    options.add_options()("model,m", "Built-in model name (required)", cxxopts::value<std::string>())(
        "weights-file,w", "Weights/model file (.safetensors, .pt/.pth, .wts, .onnx or OpenVINO IR) (required)", cxxopts::value<std::string>())(
        "image-path,i", "Input image path, or comma/semicolon-separated image paths",
        cxxopts::value<std::string>()->default_value(""))("label-file,l", "ImageNet label file",
                                                          cxxopts::value<std::string>()->default_value(""))(
        "dump-dir,o", "Optional directory to dump input/output tensors for parity tests",
        cxxopts::value<std::string>()->default_value(""))("runtime",
                                                          "Model runtime: cpu, gpu:0, cuda:0, or backend:gpu-id (e.g. tensorrt:0)",
                                                           cxxopts::value<std::string>()->default_value("tensorrt:0"));
    irt::samples::addTimingOptions(options, "Timed inference iterations");
    options.add_options()("h,help", "Show help");
    irt::samples::addPreprocessOption(options);
    return options;
}

/**
 * @brief 解析并校验命令行参数。
 * @param argc 命令行参数个数。
 * @param argv 命令行参数数组。
 * @return 解析后的参数。
 */
Arguments parseArguments(int argc, char *argv[])
{
    auto       options = makeOptions(argv[0]);
    const auto result  = options.parse(argc, argv);
    if (result.count("help"))
    {
        std::cout << options.help() << std::endl;
        std::cout << "Default image: " << irt::model::ImageNetUtil::kDefaultImagePath.generic_string() << std::endl;
        std::cout << "Default labels: " << irt::model::ImageNetUtil::kDefaultLabelPath.generic_string() << std::endl;
        std::cout << "Supported models:";
        for (const auto &model_name : irt::model::getRegisteredModelNames())
        {
            std::cout << ' ' << model_name;
        }
        std::cout << std::endl;
        throw HelpRequested{};
    }

    if (!result.count("model") || !result.count("weights-file"))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "--model and --weights-file are required");
    }

    Arguments args;
    args.preprocess_backend = irt::samples::preprocessBackend(result);
    args.model_name   = result["model"].as<std::string>();
    args.weights_file = result["weights-file"].as<std::string>();
    args.image_paths  = irt::samples::parsePathList(result["image-path"].as<std::string>());
    args.label_file   = result["label-file"].as<std::string>();
    args.dump_dir     = result["dump-dir"].as<std::string>();
    args.runtime      = irt::model::ModelRuntime::parse(result["runtime"].as<std::string>());
    const auto timing = irt::samples::parseTimingOptions(result);
    args.warmup       = timing.warmup;
    args.repeat       = timing.repeat;
    return args;
}

} // namespace

/**
 * @brief 运行单张或批量图片推理，并打印分类 logits 或特征向量的 Top-3 结果。
 * @param argc 命令行参数个数。
 * @param argv 命令行参数数组。
 * @return 成功返回 0，失败返回非 0。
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

        fs::path project_root = irt::util::findProjectRoot(
            argv[0], {irt::model::ImageNetUtil::kDefaultImagePath, irt::model::ImageNetUtil::kDefaultLabelPath},
            __FILE__);
        std::vector<fs::path> image_paths
            = irt::samples::resolvePaths(project_root, args.image_paths, irt::model::ImageNetUtil::kDefaultImagePath);
        if (image_paths.empty())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "At least one image path is required");
        }
        if (image_paths.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Batch size is too large: %zu",
                                 image_paths.size());
        }
        fs::path label_file
            = args.label_file.empty() ? project_root / irt::model::ImageNetUtil::kDefaultLabelPath : args.label_file;

        auto config = std::make_unique<irt::model::IModelConfig>();
        if (image_paths.size() > 1)
        {
            const int batch_size = static_cast<int>(image_paths.size());
            config->setDynamicBatchRange(1, batch_size, batch_size);
        }
        config->setRuntime(args.runtime);

        const std::string runtime_model_name
            = irt::model::isModelWeightsFile(args.weights_file) ? args.model_name : "onnx";
        auto model = irt::model::CreateModel(runtime_model_name, std::move(config));
        if (!model)
        {
            std::cerr << "Failed to create model: " << runtime_model_name << std::endl;
            return -1;
        }

        model->setLogLevel(irt::model::LogLevel::Info);

        std::cout << "Building or Loading model..." << std::endl;
        const auto build_start = Clock::now();
        model->buildOrLoad(args.weights_file.string());
        const auto build_end = Clock::now();
        std::cout << "Model loaded successfully." << std::endl;

        std::vector<cv::Mat> images;
        images.reserve(image_paths.size());
        for (const auto &image_path : image_paths)
        {
            std::cout << "Loading image: " << image_path.generic_string() << std::endl;
            cv::Mat img = cv::imread(image_path.generic_string());
            if (img.empty())
            {
                std::cerr << "Failed to load image: " << image_path.generic_string() << std::endl;
                return -1;
            }
            images.push_back(std::move(img));
        }

        const auto input_tensor_names  = model->ioTensorNames(irt::TensorIOMode::Input);
        const auto output_tensor_names = model->ioTensorNames(irt::TensorIOMode::Output);
        if (input_tensor_names.empty() || output_tensor_names.empty())
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Model must expose at least one input and one output tensor");
        }
        if (input_tensor_names.size() != 1)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Classification sample expects exactly one input tensor, got %zu",
                                 input_tensor_names.size());
        }

        const std::string &input_tensor_name = input_tensor_names.front();
        irt::Shape          input_dims        = model->tensorShape(input_tensor_name);
        const auto          input_type        = model->tensorDataType(input_tensor_name);
        if (input_type != irt::TensorDataType::F32)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Classification sample expects float32 input tensor");
        }
        if (input_dims.rank() != 4 || input_dims[1] != 3 || input_dims[2] <= 0 || input_dims[3] <= 0)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Classification sample expects input shape Nx3xHxW, got %s",
                                 dimsToCsv(input_dims).c_str());
        }
        if (input_dims[0] != static_cast<int64_t>(images.size()))
        {
            input_dims[0] = static_cast<int64_t>(images.size());
            model->setTensorShape(input_tensor_name, input_dims);
        }

        const bool uses_tensorrt = args.runtime.backend() == irt::model::ModelRuntime::Backend::TensorRT;
        const cudaStream_t stream = uses_tensorrt ? reinterpret_cast<cudaStream_t>(model->resolveExecutionStream()) : nullptr;
        const auto         preprocess_start = Clock::now();
        irt::samples::PreparedImages input(images, irt::samples::imageNetSpec(input_dims), args.preprocess_backend,
                                           uses_tensorrt, stream);
        const auto                   preprocess_end = Clock::now();

        struct Output
        {
            irt::Shape shape;
            irt::model::HostBuffer host;
            irt::model::DeviceBuffer device;
        };
        std::vector<Output> outputs;
        outputs.reserve(output_tensor_names.size());
        std::vector<irt::BufferView> buffers;
        buffers.reserve(1 + output_tensor_names.size());
        buffers.push_back(input.binding(input_tensor_name));
        for (const auto &name : output_tensor_names)
        {
            auto &output = outputs.emplace_back();
            output.shape = model->tensorShape(name);
            const auto type = model->tensorDataType(name);
            const auto count = output.shape.elementCount();
            output.host.resize(count, type);
            if (uses_tensorrt)
                output.device.resize(count, type);
            buffers.push_back(irt::BufferView::fromBytes(
                uses_tensorrt ? output.device.data() : output.host.data(), output.host.sizeBytes(),
                uses_tensorrt ? irt::MemoryKind::DEVICE : irt::MemoryKind::HOST, name));
        }

        auto run_inference_once = [&]() -> IterationTiming
        {
            IterationTiming timing;
            const auto      h2d_start = Clock::now();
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
                for (auto &output : outputs)
                {
                    checkCuda(cudaMemcpyAsync(output.host.data(), output.device.data(), output.host.sizeBytes(),
                                              cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync(D2H output)");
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

        const auto               postprocess_start = Clock::now();
        std::vector<std::string> labels;
        if (!label_file.empty() && fs::exists(label_file))
        {
            labels = irt::model::readImagenetLabels(label_file.string());
        }

        const auto &primary = outputs.front();
        if (primary.host.dataType() != irt::TensorDataType::F32 || primary.shape.rank() < 1 ||
            primary.shape[0] != static_cast<int64_t>(images.size()))
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                                 "Expected float32 output with one row per input image");
        const std::span<const float> values(static_cast<const float *>(primary.host.data()), primary.host.size());
        const auto width = values.size() / images.size();
        std::vector<irt::Classifications> predictions;
        if (primary.shape.rank() == 2 && !labels.empty() && labels.size() == width)
            predictions = irt::decodeClassifications(values, primary.shape, 3, labels);
        const auto   postprocess_end   = Clock::now();

        if (!args.dump_dir.empty())
        {
            fs::create_directories(args.dump_dir);
            writeBinaryFile(args.dump_dir / "input.bin", input.hostSnapshot(), input.sizeBytes());

            std::ofstream manifest(args.dump_dir / "manifest.txt");
            if (!manifest)
            {
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to open manifest file");
            }

            manifest << "version=1\n";
            manifest << "runtime=" << args.runtime.toString() << "\n";
            manifest << "warmup=" << args.warmup << "\n";
            manifest << "repeat=" << args.repeat << "\n";
            manifest << "model_name=" << args.model_name << "\n";
            manifest << "weights_file=" << fs::absolute(args.weights_file).generic_string() << "\n";
            manifest << "image_count=" << image_paths.size() << "\n";
            manifest << "image_path=" << fs::absolute(image_paths.front()).generic_string() << "\n";
            for (size_t i = 0; i < image_paths.size(); ++i)
            {
                manifest << "image_path_" << i << "=" << fs::absolute(image_paths[i]).generic_string() << "\n";
            }
            manifest << "tensor|input|float32|" << dimsToCsv(input_dims) << "|input.bin\n";

            for (size_t i = 0; i < outputs.size(); ++i)
            {
                const auto &name = output_tensor_names[i];
                const auto &output = outputs[i];
                const std::string file_name = sanitizeFileStem(name) + ".bin";
                writeBinaryFile(args.dump_dir / file_name, output.host.data(), output.host.sizeBytes());
                manifest << "tensor|" << name << "|" << irt::model::dataTypeToString(output.host.dataType())
                         << "|" << dimsToCsv(output.shape) << "|" << file_name << "\n";
            }

            std::cout << "Saved classification dump to: " << fs::absolute(args.dump_dir).string() << std::endl;
            std::cout << "Primary output tensor: " << output_tensor_names.front() << std::endl;
        }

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
                  << " ms, postprocess=" << elapsedMs(postprocess_start, postprocess_end) << " ms" << std::endl;

        for (size_t i = 0; i < images.size(); ++i)
        {
            std::cout << "\nBatch " << i << " image: " << image_paths[i].generic_string() << '\n';
            if (!predictions.empty())
                printPredictions(predictions[i]);
            else
                printFeatures(values.subspan(i * width, width));
        }

        std::cout << "\nDone!" << std::endl;
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "Error: " << e.what() << std::endl;
        return -1;
    }
    catch (const HelpRequested &)
    {
        return 0;
    }
}
