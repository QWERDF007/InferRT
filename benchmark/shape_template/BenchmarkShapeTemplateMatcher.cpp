#include "GradientKernel.hpp"

#include <benchmark/benchmark.h>
#include <inferrt/vision/Vision.hpp>
#include <opencv2/imgproc.hpp>
namespace v = irt::vision;
namespace m = irt::vision::matching;

namespace {
cv::Mat modelImage()
{
    cv::Mat im(64, 64, CV_8U, cv::Scalar(32));
    cv::rectangle(im, {8, 13, 25, 11}, 230, -1);
    cv::circle(im, {42, 46}, 7, 185, -1);
    return im;
}

void Kernel(benchmark::State &state, m::Accumulate fn, int feature)
{
    if (feature && !cv::checkHardwareSupport(feature))
    {
        state.SkipWithMessage("Unsupported ISA");
        return;
    }
    if (feature == CV_CPU_AVX_512F && !cv::checkHardwareSupport(CV_CPU_AVX_512BW))
    {
        state.SkipWithMessage("Missing AVX512BW");
        return;
    }
    std::vector<float> x(4099, .6f), y(x.size(), .8f), out(x.size()), ref(x.size());
    m::gradientScalar(ref.data(), x.data(), y.data(), int(x.size()), -.25, .5, true);
    fn(out.data(), x.data(), y.data(), int(x.size()), -.25, .5, true);
    if (cv::norm(ref, out, cv::NORM_INF) > 1e-4)
    {
        state.SkipWithError("Numerical mismatch");
        return;
    }
    for (auto _ : state)
    {
        fn(out.data(), x.data(), y.data(), int(x.size()), -.25, .5, true);
        benchmark::ClobberMemory();
    }
    state.SetItemsProcessed(state.iterations() * int64_t(x.size()));
}

BENCHMARK_CAPTURE(Kernel, Scalar, m::gradientScalar, 0);
BENCHMARK_CAPTURE(Kernel, AVX2, m::gradientAvx2, CV_CPU_AVX2);
BENCHMARK_CAPTURE(Kernel, AVX512, m::gradientAvx512, CV_CPU_AVX_512F);

template<class M, class O>
void Match(benchmark::State &state)
{
    auto    t     = modelImage();
    auto    model = M::create(t);
    cv::Mat scene(256, 320, CV_8U, cv::Scalar(32));
    t.copyTo(scene(cv::Rect(77, 91, 64, 64)));
    O opts;
    opts.angle_start_rad  = -.2;
    opts.angle_extent_rad = .4;
    for (auto _ : state) benchmark::DoNotOptimize(model.find(scene, opts));
}

BENCHMARK_TEMPLATE(Match, v::ShapeModel, v::ShapeModelFindParams);
BENCHMARK_TEMPLATE(Match, v::NccModel, v::NccModelFindParams);

void Measure(benchmark::State &state, bool circle)
{
    auto              im = modelImage();
    v::MetrologyModel model;
    model.setImageSize(im.size());
    v::MetrologyObjectParams p;
    p.num_measures    = 24;
    p.measure_length1 = 5;
    p.measure_length2 = 1;
    if (circle)
        model.addCircleMeasure({42, 46}, 7, p);
    else
        model.addLineMeasure({9, 13}, {31, 13}, p);
    for (auto _ : state)
    {
        model.apply(im);
        benchmark::ClobberMemory();
    }
}

BENCHMARK_CAPTURE(Measure, Line, false);
BENCHMARK_CAPTURE(Measure, Circle, true);
} // namespace

BENCHMARK_MAIN();
