#include "GradientKernel.hpp"

#include <benchmark/benchmark.h>
#include <inferrt/vision.hpp>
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

void NccCopies(benchmark::State &state, v::NccSubPixel mode)
{
    auto tile = modelImage();
    cv::GaussianBlur(tile, tile, {7, 7}, 1.4);
    auto model = v::NccModel::create(tile);
    cv::Mat frame;
    cv::warpAffine(tile, frame, cv::Matx23d(1, 0, 16.25, 0, 1, 16.375), {96, 96},
                   cv::INTER_CUBIC, cv::BORDER_CONSTANT, cv::Scalar(32));
    const auto scene = cv::repeat(frame, 4, 4);
    v::NccModelFindParams options;
    options.angle_start_rad = options.angle_extent_rad = 0;
    options.min_score = .9;
    options.num_matches = 16;
    options.sub_pixel = mode;
    if (model.find(scene, options).size() != 16)
    {
        state.SkipWithError("Expected all 16 translated copies");
        return;
    }
    for (auto _ : state)
        benchmark::DoNotOptimize(model.find(scene, options));
}

BENCHMARK_CAPTURE(NccCopies, Quadratic, v::NccSubPixel::QuadraticInterpolation)->UseRealTime();
BENCHMARK_CAPTURE(NccCopies, GaussNewton, v::NccSubPixel::InverseCompositionalGN)->UseRealTime();

void FitPoints(benchmark::State &state, bool circle)
{
    const int n = int(state.range(0)), limit = int(state.range(1));
    std::vector<v::Point2d> points;
    for (int i = 0; i < n; ++i)
    {
        const double t = double(i) / (n - 1);
        const double noise = .02 * std::sin(37 * t) + (i % 17 == 3 ? 1.5 : 0.);
        if (circle)
            points.emplace_back(30 + (50 + noise) * std::cos(t), 60 + (50 + noise) * std::sin(t));
        else
            points.emplace_back(100 * t, 20 + 30 * t + noise);
    }
    const v::CircleFitParams cp{.max_num_points = limit};
    const v::LineFitParams lp{.max_num_points = limit};
    const auto c = v::fitCircle(points, cp);
    const auto l = v::fitLine(points, lp);
    if (circle ? (!c || std::abs(c->radius - 50) > .5) : (!l || std::abs(l->start.y - 20) > .1))
    {
        state.SkipWithError("Fit missed the reference geometry");
        return;
    }
    for (auto _ : state)
    {
        if (circle)
            benchmark::DoNotOptimize(v::fitCircle(points, cp));
        else
            benchmark::DoNotOptimize(v::fitLine(points, lp));
    }
}

BENCHMARK_CAPTURE(FitPoints, Line, false)->Args({64, -1})->Args({8192, 64})->UseRealTime();
BENCHMARK_CAPTURE(FitPoints, Arc, true)->Args({64, -1})->Args({8192, 64})->UseRealTime();

void InspectLines(benchmark::State &state)
{
    cv::Mat im(1080, 1920, CV_MAKETYPE(CV_8U, int(state.range(0))), cv::Scalar::all(28));
    irt::Inspection inspection;
    for (int i = 0; i < state.range(1); ++i)
    {
        const int y = 60 + 60 * i;
        im.rowRange(y, y + 30).setTo(cv::Scalar::all(220));
        v::MetrologyObjectParams p;
        p.num_measures = 24;
        p.measure_length1 = 10;
        p.measure_length2 = 2;
        inspection.add(std::to_string(i), irt::LineGauge({20., double(y)}, {440., double(y)}, p), {-1, 1});
    }
    if (inspection.run(im).decision != irt::Decision::Accept)
    {
        state.SkipWithError("Expected every line within one pixel");
        return;
    }
    for (auto _ : state)
        benchmark::DoNotOptimize(inspection.run(im));
}

BENCHMARK(InspectLines)->Args({1, 16})->Args({3, 1})->Args({3, 16})->UseRealTime();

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
