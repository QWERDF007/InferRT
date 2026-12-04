#include "JsonHelpers.hpp"

#include <faiss/gpu/GpuIndexFlat.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <inferrt/features/RoiFeatureEncoder.hpp>
#include <inferrt/features/RoiPatchLibrary.hpp>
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
    return cv::imdecode(bytes, cv::IMREAD_COLOR);
}
int main(int argc, char **argv)
try
{
    if (argc != 4 && argc != 5)
    {
        std::cerr << "usage: roi_patch_eval patch16|patch8|crop112 ENGINE_OR_WEIGHTS NXNY_SPLIT.json [cluster_count]\n";
        return 2;
    }
    const std::string mode = argv[1];
    if (mode != "crop112" && mode != "patch16" && mode != "patch8")
        return 2;
    auto                     doc = irt::internal::json::parseJsonFile(fs::u8path(argv[3]));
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
        c.model_batch_size       = 50;
        c.preprocess.input_width = c.preprocess.input_height = 112;
        c.model_precision                                    = irt::model::ModelPrecision::FP16;
        encoder   = std::make_unique<RoiFeatureEncoder>(c, fs::u8path(argv[2]));
        resources = std::make_unique<faiss::gpu::StandardGpuResources>();
        resources->setTempMemory(2u << 20);
        resources->setPinnedMemory(0);
        index = std::make_unique<faiss::gpu::GpuIndexFlatIP>(resources.get(), encoder->featureDim());
    }
    else
    {
        RoiPatchConfig c;
        c.storage = mode == "patch8" ? PatchStorage::E4M3 : PatchStorage::Float16;
        lib       = std::make_unique<RoiPatchLibrary>(fs::u8path(argv[2]), labels.size(), c);
    }
    const size_t limit = argc == 5 ? std::stoul(argv[4]) : labels.size();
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
                if (argc == 5)
                    clusterRows.insert(clusterRows.end(), v.begin(), v.end());
                else
                    index->add(boxes.size(), v.data());
            }
        }
    auto seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    if (argc == 5)
    {
        irt::ops::HDBSCANConfig config;
        config.algorithm = irt::ops::ClusteringAlgorithm::Brute;
        const auto start = Clock::now();
        auto       result
            = lib ? lib->cluster(config) : irt::ops::hdbscan(clusterRows.data(), added, encoder->featureDim(), config);
        const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        std::cout << "mode=" << mode << " rows=" << added << " cluster_ms=" << ms
                  << " clusters=" << 1 + *std::max_element(result.labels.begin(), result.labels.end())
                  << " noise=" << std::count(result.labels.begin(), result.labels.end(), -1) << '\n';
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
                for (int i = 0; queries.size() < 50; ++i)
                {
                    int   w = std::min(im.cols, 12 + i * 23 % 96), h = std::min(im.rows, 14 + i * 37 % 112);
                    float x = float((i * 197 + 13) % (im.cols - w + 1)), y = float((i * 131 + 7) % (im.rows - h + 1));
                    queries.push_back({
                        -1,
                        f.file,
                        {x, y, x + w, y + h},
                        {}
                    });
                }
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
