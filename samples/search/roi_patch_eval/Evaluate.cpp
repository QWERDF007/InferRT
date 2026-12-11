#include "JsonHelpers.hpp"

#include <SampleSupport.hpp>
#include <faiss/gpu/GpuIndexFlat.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <inferrt/features/RoiFeatureEncoder.hpp>
#include <inferrt/features/RoiPatchLibrary.hpp>
#include <inferrt/model/ModelFactory.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
namespace fs = std::filesystem;
using namespace irt::features;
using Clock = std::chrono::steady_clock;

struct Frame
{
    fs::path                    file;
    bool                        train;
    std::vector<RoiFeatureItem> boxes;
    std::vector<std::string>    labels;
};

cv::Mat readImage(const fs::path &p)
{
    std::ifstream        stream(p, std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(stream)), {});
    return cv::imdecode(bytes, cv::IMREAD_UNCHANGED);
}

void fillFrame(std::vector<RoiFeatureItem> &q, const cv::Mat &im)
{
    if (q.size() > 50)
        throw std::runtime_error("More than 50 annotated ROIs");
    for (int i = 0; q.size() < 50; ++i)
    {
        int   w = std::min(im.cols, 12 + i * 23 % 96), h = std::min(im.rows, 14 + i * 37 % 112);
        float x = float((i * 197 + 13) % (im.cols - w + 1)), y = float((i * 131 + 7) % (im.rows - h + 1));
        if (std::none_of(q.begin(), q.end(), [&](auto &b)
                         { return b.roi.x1 == x && b.roi.y1 == y && b.roi.x2 == x + w && b.roi.y2 == y + h; }))
            q.push_back({
                -1,
                {},
                {x, y, x + w, y + h},
                {}
            });
    }
}
int main(int argc, char **argv)
try
{
    cxxopts::Options options(argv[0], "Evaluate ROI preprocessing and retrieval");
    irt::samples::addPreprocessOption(options);
    options.add_options()
        ("method", "ROI spatial method: stretch|letterbox|crop", cxxopts::value<std::string>()->default_value("stretch"))
        ("precision", "Model precision: fp32|fp16|fp8", cxxopts::value<std::string>()->default_value("fp16"))
        ("shape-weight", "Area-IoU penalty weight (<0 for method default, [0,1] to override)",
         cxxopts::value<float>()->default_value("-1.0"))
        ("h,help", "Show usage");
    options.allow_unrecognised_options();
    const auto parsed     = options.parse(argc, argv);
    const auto positional = parsed.unmatched();
    argc                  = int(positional.size()) + 1;
    if (parsed.count("help") || argc < 4 || argc > 6)
    {
        std::cerr << "usage: roi_patch_eval patch16|crop112 ENGINE_OR_WEIGHTS NXNY_SPLIT.json [cluster_count|fixed:K] "
                     "[index_output] [--preprocess-backend cpu|cuda] [--method stretch|letterbox|crop] "
                     "[--precision fp32|fp16|fp8] [--shape-weight <float>]\n";
        return parsed.count("help") ? 0 : 2;
    }
    const bool        fixed = argc >= 5 && std::string_view(positional[3]).starts_with("fixed:");
    int               top   = fixed ? std::stoi(positional[3].substr(6)) : 1;
    const std::string mode  = positional[0];
    RoiPatchConfig    patchConfig;
    patchConfig.preprocess_backend = irt::samples::preprocessBackend(
        parsed, mode == "crop112" ? irt::PreprocessBackend::CPU : irt::PreprocessBackend::CUDA);
    const auto method_arg = parsed["method"].as<std::string>();
    if (method_arg == "stretch")
        patchConfig.method = RoiPatchMethod::Stretch;
    else if (method_arg == "letterbox")
        patchConfig.method = RoiPatchMethod::Letterbox;
    else if (method_arg == "crop")
        patchConfig.method = RoiPatchMethod::Crop;
    else
        return 2;
    const auto prec_arg = parsed["precision"].as<std::string>();
    if (prec_arg == "fp32")
        patchConfig.precision = irt::model::ModelPrecision::FP32;
    else if (prec_arg == "fp16")
        patchConfig.precision = irt::model::ModelPrecision::FP16;
    else if (prec_arg == "fp8")
        patchConfig.precision = irt::model::ModelPrecision::FP8;
    else
        return 2;
    patchConfig.shape_weight = parsed["shape-weight"].as<float>();
    if (mode != "crop112" && mode != "patch16")
        return 2;
    if (((fixed || argc == 6) && mode != "patch16") || top < 1 || top > 50)
        return 2;
    std::cerr << "Config: preprocess=" << irt::preprocessBackendName(patchConfig.preprocess_backend)
              << " method=" << roiPatchMethodName(patchConfig.method)
              << " precision=" << irt::model::modelPrecisionName(patchConfig.precision)
              << " shape_weight=" << patchConfig.shape_weight << '\n';
    auto                     doc = irt::internal::json::parseJsonFile(fs::u8path(positional[2]));
    std::vector<Frame>       frames;
    std::vector<std::string> labels;
    size_t                   held = 0;
    for (auto &v : doc.GetArray())
    {
        Frame f{fs::u8path(v["file"].GetString()), v["train"].GetBool()};
        for (auto &b : v["boxes"].GetArray())
        {
            float x = b[1].GetFloat(), y = b[2].GetFloat(), w = b[3].GetFloat(), h = b[4].GetFloat();
            f.boxes.push_back({
                int64_t(labels.size()),
                f.file,
                {x, y, x + w, y + h},
                {}
            });
            f.labels.emplace_back(v["labels"][int(f.labels.size())].GetString());
            if (f.train)
                labels.push_back(f.labels.back());
        }
        if (!f.train)
            ++held;
        frames.push_back(std::move(f));
    }
    std::unique_ptr<RoiPatchLibrary>                  lib;
    std::unique_ptr<RoiFeatureEncoder>                encoder;
    std::unique_ptr<faiss::gpu::StandardGpuResources> resources;
    std::unique_ptr<faiss::gpu::GpuIndexFlatIP>       index;
    if (mode == "crop112")
    {
        RoiFeatureConfig c;
        c.preprocess_backend     = patchConfig.preprocess_backend;
        c.model_batch_size       = 50;
        c.preprocess.input_width = c.preprocess.input_height = 112;
        c.model_precision                                    = irt::model::ModelPrecision::FP16;
        encoder   = std::make_unique<RoiFeatureEncoder>(c, fs::u8path(positional[1]));
        resources = std::make_unique<faiss::gpu::StandardGpuResources>();
        resources->setTempMemory(2u << 20);
        resources->setPinnedMemory(0);
        index = std::make_unique<faiss::gpu::GpuIndexFlatIP>(resources.get(), encoder->featureDim());
    }
    else
    {
        const auto model_path = fs::u8path(positional[1]);
        lib                   = std::make_unique<RoiPatchLibrary>(model_path, patchConfig);
        if (patchConfig.precision == irt::model::ModelPrecision::FP8 && irt::model::isModelWeightsFile(model_path))
        {
            std::vector<RoiPatchCalibrationFrame> calFrames;
            for (const auto &f : frames)
            {
                if (f.train && !f.boxes.empty())
                    calFrames.push_back({readImage(f.file), f.boxes});
            }
            if (!calFrames.empty())
                lib->calibrate(calFrames);
        }
    }
    const size_t limit = argc >= 5 && !fixed ? std::stoul(positional[3]) : labels.size();
    if (limit < 2 || limit > labels.size())
        return 2;
    size_t             added = 0;
    std::vector<float> clusterRows;
    const auto         begin = Clock::now();
    for (const auto &f : frames)
        if (f.train && added < limit)
        {
            auto boxes = f.boxes;
            boxes.resize(std::min(boxes.size(), limit - added));
            added += boxes.size();
            if (lib)
                lib->append(readImage(f.file), boxes);
            else
            {
                auto v = encoder->extract(boxes);
                if (argc >= 5 && !fixed)
                    clusterRows.insert(clusterRows.end(), v.begin(), v.end());
                else
                    index->add(boxes.size(), v.data());
            }
        }
    auto seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    if (argc == 6 && fixed)
    {
        lib->saveIndex(fs::u8path(positional[4]));
        auto restored = std::make_unique<RoiPatchLibrary>(fs::u8path(positional[1]), patchConfig);
        restored->loadIndex(fs::u8path(positional[4]));
        if (top == 1)
        {
            size_t count = 0, correct = 0;
            for (auto &f : frames)
                if (!f.train)
                {
                    auto im     = readImage(f.file);
                    auto before = lib->search(im, f.boxes);
                    auto after  = restored->search(im, f.boxes);
                    for (size_t i = 0; i < before.size(); ++i)
                    {
                        if (before[i][0].roi_id != after[i][0].roi_id || before[i][0].score != after[i][0].score)
                            throw std::runtime_error("Search roundtrip mismatch");
                        ++count;
                        correct += f.labels[i] == labels.at(after[i][0].roi_id);
                    }
                }
            std::cout << "natural_roundtrip=" << count << " correct=" << correct << std::endl;
        }
        lib = std::move(restored);
    }
    if (argc >= 5 && !fixed)
    {
        irt::ops::HDBSCANConfig config;
        config.algorithm = irt::ops::ClusteringAlgorithm::Brute;
        const auto start = Clock::now();
        auto       result
            = lib ? lib->cluster(config) : irt::ops::hdbscan(clusterRows.data(), added, encoder->featureDim(), config);
        const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (argc == 6)
        {
            if (!lib)
                throw std::runtime_error("Index reload requires patch gallery");
            lib->saveIndex(fs::u8path(positional[4]));
            RoiPatchLibrary loaded(fs::u8path(positional[1]), patchConfig);
            loaded.loadIndex(fs::u8path(positional[4]));
            auto replay = loaded.cluster(config);
            if (result.labels != replay.labels || result.probabilities != replay.probabilities)
                throw std::runtime_error("Cluster roundtrip mismatch");
            std::cout << "roundtrip=exact ";
        }
        std::cout << "mode=" << mode << " rows=" << added << " cluster_ms=" << ms
                  << " clusters=" << 1 + *std::max_element(result.labels.begin(), result.labels.end())
                  << " noise=" << std::count(result.labels.begin(), result.labels.end(), -1) << '\n';
        return 0;
    }
    if (fixed)
    {
        if (!lib)
            return 2;
        for (int round = 0; round < (top == 1 ? 3 : 1); ++round)
        {
            std::vector<double> times;
            size_t              correct = 0, total = 0;
            for (auto &f : frames)
                if (!f.train)
                {
                    auto im = readImage(f.file);
                    auto q  = f.boxes;
                    fillFrame(q, im);
                    if (times.empty())
                        for (int i = 0; i < 12; ++i) lib->search(im, q, top);
                    auto start = Clock::now();
                    auto rows  = lib->search(im, q, top);
                    times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
                    if (rows.size() != 50)
                        throw std::runtime_error("Missing ROI results");
                    for (auto &r : rows)
                        if (r.size() != size_t(top)
                            || !std::is_sorted(r.begin(), r.end(), [](auto a, auto b) { return a.score > b.score; }))
                            throw std::runtime_error("Invalid ranks");
                    for (size_t i = 0; i < f.labels.size(); ++i)
                    {
                        correct += labels.at(rows[i][0].roi_id) == f.labels[i];
                        ++total;
                    }
                }
            std::sort(times.begin(), times.end());
            std::cout << "K=" << top << " n=" << times.size() << " correct=" << correct << " total=" << total
                      << " p50=" << times[(times.size() - 1) / 2]
                      << " p95=" << times[size_t(std::ceil(.95 * times.size())) - 1] << " max=" << times.back()
                      << " misses=" << (times.end() - std::lower_bound(times.begin(), times.end(), 5.0)) << std::endl;
        }
        return 0;
    }
    std::vector<double> times, modelTimes;
    size_t              correct = 0, total = 0, ordinal = 0, next = 0;
    for (const auto &f : frames)
        if (!f.train)
        {
            auto queries = f.boxes;
            bool timed   = next < 32 && ordinal == next * (held - 1) / 31;
            ++ordinal;
            if (timed)
            {
                ++next;
                auto im = readImage(f.file);
                fillFrame(queries, im);
            }
            auto query = [&]
            {
                std::vector<int64_t> ids;
                if (lib)
                {
                    auto pixels     = readImage(f.file);
                    auto inferStart = Clock::now();
                    auto matches    = lib->search(pixels, queries);
                    if (timed)
                        modelTimes.push_back(
                            std::chrono::duration<double, std::milli>(Clock::now() - inferStart).count());
                    for (auto &r : matches) ids.push_back(r.at(0).roi_id);
                }
                else
                {
                    auto v = encoder->extract(queries);
                    ids.resize(queries.size());
                    std::vector<float> scores(queries.size());
                    index->search(queries.size(), v.data(), 1, scores.data(), ids.data());
                }
                return ids;
            };
            if (timed && times.empty())
            {
                query();
                modelTimes.clear();
            }
            auto t   = Clock::now();
            auto ids = query();
            if (timed)
                times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t).count());
            for (size_t i = 0; i < f.labels.size(); ++i)
            {
                ++total;
                correct += f.labels[i] == labels.at(ids[i]);
            }
        }
    std::sort(modelTimes.begin(), modelTimes.end());
    if (!modelTimes.empty())
        std::cout << "decoded_frame_p95_ms=" << modelTimes.at(size_t(std::ceil(.95 * modelTimes.size())) - 1) << " ";
    std::sort(times.begin(), times.end());
    std::cout << "mode=" << mode << " gallery=" << labels.size() << " build_s=" << seconds << " correct=" << correct
              << " queries=" << total << " top1=" << double(correct) / total << " timed_images=" << times.size()
              << " decode_encode_search_p50_ms=" << times.at(times.size() / 2)
              << " p95_ms=" << times.at(size_t(std::ceil(.95 * times.size())) - 1) << '\n';
    return 0;
}
catch (const std::exception &e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
