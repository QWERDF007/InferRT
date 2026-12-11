#include <benchmark/benchmark.h>
#include <inferrt/model/ImagePreprocessor.hpp>
#include <inferrt/model/Utils.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <chrono>

namespace {
// End to end: decoded pageable BGR to a complete input at the named memory boundary.
void BM_ImagePreprocess(benchmark::State &state)
{
    const int  edge = int(state.range(0));
    const bool cuda = state.range(1) != 0, device = state.range(2) != 0;
    const bool small = state.range(3) == 1;
    cv::Mat    image(small ? 32 : 720, small ? 32 : 1280, CV_8UC3);
    cv::RNG(42).fill(image, cv::RNG::UNIFORM, 0, 256);
    irt::PreprocessSpec spec;
    spec.input_width = spec.input_height   = edge;
    spec.padding_mode                      = irt::PaddingMode::Letterbox;
    const size_t                  elements = size_t(edge) * edge * 3;
    irt::model::ImagePreprocessor stage;
    irt::model::DeviceBuffer      output;
    irt::model::PinnedHostBuffer  pinned;
    if (device || cuda)
        output.resize(elements);
    if (cuda && !device)
        pinned.resize(elements);
    auto run = [&]
    {
        if (cuda)
        {
            stage.upload(image, nullptr);
            stage.render(spec, static_cast<float *>(output.data()), elements);
            if (!device)
                irt::model::checkCuda(
                    cudaMemcpyAsync(pinned.data(), output.data(), output.sizeBytes(), cudaMemcpyDeviceToHost),
                    "Download benchmark tensor");
        }
        else
        {
            auto host = stage.toHost(image, spec);
            if (device)
                irt::model::checkCuda(
                    cudaMemcpy(output.data(), host.data(), output.sizeBytes(), cudaMemcpyHostToDevice),
                    "Upload benchmark tensor");
            benchmark::DoNotOptimize(host.data());
        }
        if (cuda || device)
            irt::model::checkCuda(cudaStreamSynchronize(nullptr), "Finish preprocessing");
    };
    for (int warmup = 0; warmup < 20; ++warmup) run();
    const auto               before = stage.storageAllocations();
    // Bound sampling storage even for very fast CPU cases. Time each completed frame.
    std::array<double, 4096> samples{};
    size_t                   n = 0;
    for (auto _ : state)
    {
        const auto start = std::chrono::steady_clock::now();
        run();
        samples[n++ % samples.size()]
            = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    }
    size_t retained = std::min(n, samples.size());
    std::sort(samples.begin(), samples.begin() + retained);
    if (retained)
    {
        state.counters["p50_us"] = samples[(retained - 1) / 2];
        state.counters["p95_us"] = samples[(retained * 95 + 99) / 100 - 1];
    }
    const auto extra = stage.storageAllocations() - before;
    if (extra)
        state.SkipWithError("CUDA staging allocated after warmup");
    state.SetLabel(std::string(cuda ? "cuda" : "cpu") + "->" + (device ? "device" : "host"));
    state.counters["staging_allocs_after_warmup"] = double(extra);
    state.counters["h2d_bytes/frame"]             = double(cuda     ? image.total() * image.elemSize()
                                                           : device ? elements * sizeof(float)
                                                                    : 0);
    state.counters["d2h_bytes/frame"]             = double(cuda && !device ? elements * sizeof(float) : 0);
    state.counters["opencv_threads"]              = cv::getNumThreads();
    state.SetItemsProcessed(state.iterations());
}

BENCHMARK(BM_ImagePreprocess)
    ->ArgsProduct({
        {224, 518, 640, 1024},
        {0, 1},
        {0, 1},
        {0}
})
    ->Args({32, 0, 0, 1})
    ->Args({32, 1, 0, 1})
    ->Args({32, 0, 1, 1})
    ->Args({32, 1, 1, 1})
    ->UseRealTime()
    ->Unit(benchmark::kMillisecond);

// Grouped preprocessing to device storage. For ROI workloads one upload serves the whole group.
void BM_GroupedPreprocess(benchmark::State &state)
{
    const int        count = int(state.range(0));
    const bool       cuda = state.range(1) != 0, regions = state.range(2) != 0, pinned_source = state.range(3) != 0;
    constexpr int    width = 1920, height = 1080, edge = 224;
    constexpr size_t elements = size_t(edge) * edge * 3, source_bytes = size_t(width) * height * 3;
    irt::model::PinnedHostBuffer pinned;
    if (pinned_source)
        pinned.resize(source_bytes, irt::TensorDataType::U8);
    cv::Mat source = pinned_source ? cv::Mat(height, width, CV_8UC3, pinned.data()) : cv::Mat(height, width, CV_8UC3);
    cv::RNG(42).fill(source, cv::RNG::UNIFORM, 0, 256);
    std::vector<cv::Rect> rects;
    for (int i = 0; i < count; ++i)
        rects.push_back(regions ? cv::Rect(i * 71 % (width - 320), i * 53 % (height - 240), 320, 240)
                                : cv::Rect(0, 0, width, height));
    irt::PreprocessSpec spec;
    spec.input_width = spec.input_height = edge;
    irt::model::ImagePreprocessor stage;
    irt::model::DeviceBuffer      output(elements * count);
    auto                          run = [&]
    {
        if (cuda && regions)
            pinned_source ? stage.uploadPinned(source, nullptr) : stage.upload(source, nullptr);
        for (int i = 0; i < count; ++i)
        {
            auto *dst = static_cast<float *>(output.data()) + i * elements;
            if (cuda)
            {
                if (regions)
                    stage.renderView(rects[i], {0, 0, edge, edge}, spec, nullptr, 1.f, dst, elements);
                else
                {
                    pinned_source ? stage.uploadPinned(source, nullptr) : stage.upload(source, nullptr);
                    stage.render(spec, dst, elements);
                }
            }
            else
            {
                const auto tensor = stage.toHost(source(rects[i]), spec);
                irt::model::checkCuda(cudaMemcpy(dst, tensor.data(), elements * sizeof(float), cudaMemcpyHostToDevice),
                                      "Upload grouped CPU tensor");
            }
        }
        irt::model::checkCuda(cudaStreamSynchronize(nullptr), "Finish grouped preprocessing");
    };
    for (int i = 0; i < 20; ++i) run();
    const auto before = stage.storageAllocations();
    for (auto _ : state) run();
    const auto growth = stage.storageAllocations() - before;
    if (growth)
        state.SkipWithError("CUDA staging allocated after warmup");
    state.counters["staging_allocs_after_warmup"] = double(growth);
    state.counters["h2d_bytes/group"]
        = cuda ? double(source_bytes) * (regions ? 1 : count) : double(count) * elements * sizeof(float);
    state.counters["d2h_bytes/group"] = 0;
    state.SetLabel(std::string(cuda ? "cuda" : "cpu") + "->device/" + (regions ? "roi/" : "frames/")
                   + (pinned_source ? "pinned" : "pageable"));
    state.SetItemsProcessed(state.iterations() * count);
}

BENCHMARK(BM_GroupedPreprocess)
    ->ArgsProduct({
        {1, 4, 8},
        {0, 1},
        {0},
        {0, 1}
})
    ->ArgsProduct({{1, 8, 32, 64}, {0, 1}, {1}, {0, 1}})
    ->UseRealTime()
    ->Unit(benchmark::kMillisecond);
} // namespace
