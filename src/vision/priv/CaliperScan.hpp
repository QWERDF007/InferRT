#pragma once

#include <inferrt/vision/Caliper.hpp>
#include <utility>

namespace irt::vision {
using OffsetRange = std::optional<std::pair<double, double>>;

template<class Options>
struct EdgeFilter
{
    explicit EdgeFilter(const Options &params)
        : options(params)
        , first(analyticGaussianDerivativeKernel(options.sigma, options.sample_step, options.contrast_normalized))
    {
        if (options.subpixel_mode == SubpixelPeakMode::GaussianZeroCrossing)
            second = analyticGaussianSecondDerivativeKernel(options.sigma, options.sample_step);
    }

    Options options;
    std::vector<double> first, second;
};

double peakMargin(const MeasurePosParams &params);
std::vector<Edge1D> scanEdges(const CaliperHandle &handle, const cv::Mat &gray,
                              const EdgeFilter<MeasurePosParams> &filter, OffsetRange offsets,
                              bool &observable, std::vector<Point2d> *candidates,
                              std::size_t *subpixel_failures = nullptr);
EdgePairMeasurement scanPairs(const CaliperHandle &handle, const cv::Mat &gray,
                              const EdgeFilter<MeasurePairsParams> &filter);
} // namespace irt::vision
