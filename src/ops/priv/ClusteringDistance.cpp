#include "ClusteringDistance.hpp"
#include "ClusteringDistanceSimd.hpp"

#include <cpuinfo.h>
#include <inferrt/core/Exception.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace irt::ops::detail {
namespace {

[[nodiscard]] bool hasRuntimeAvx2()
{
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    static const bool supported = cpuinfo_initialize() && cpuinfo_has_x86_avx2();
    return supported;
#else
    return false;
#endif
}

[[nodiscard]] double squaredEuclideanDistanceUnchecked(const float *samples, int64_t lhs, int64_t rhs,
                                                       int64_t num_features)
{
    const float *lhs_ptr = samples + lhs * num_features;
    const float *rhs_ptr = samples + rhs * num_features;
    if (num_features >= 4 && hasRuntimeAvx2())
    {
        return squaredEuclideanDistanceAvx2(lhs_ptr, rhs_ptr, num_features);
    }

    double sum = 0.0;
    for (int64_t feature = 0; feature < num_features; ++feature)
    {
        const double diff = static_cast<double>(lhs_ptr[feature]) - static_cast<double>(rhs_ptr[feature]);
        sum += diff * diff;
    }
    return sum;
}

[[nodiscard]] bool isMinkowskiP3(double minkowski_p)
{
    return std::abs(minkowski_p - 3.0) <= 1e-12;
}

[[nodiscard]] double minkowskiPower(double value, double minkowski_p)
{
    if (isMinkowskiP3(minkowski_p))
    {
        return value * value * value;
    }
    if (minkowski_p == 2.0)
    {
        return value * value;
    }
    if (minkowski_p == 1.0)
    {
        return value;
    }
    return std::pow(value, minkowski_p);
}

[[nodiscard]] double minkowskiRoot(double value, double minkowski_p)
{
    if (isMinkowskiP3(minkowski_p))
    {
        return std::cbrt(value);
    }
    if (minkowski_p == 2.0)
    {
        return std::sqrt(value);
    }
    if (minkowski_p == 1.0)
    {
        return value;
    }
    return std::pow(value, 1.0 / minkowski_p);
}

[[nodiscard]] int maskFromDistanceBlock4(const DistanceBlock4 &distances, double search_radius)
{
    int mask = 0;
    if (distances.first <= search_radius)
    {
        mask |= 1;
    }
    if (distances.second <= search_radius)
    {
        mask |= 2;
    }
    if (distances.third <= search_radius)
    {
        mask |= 4;
    }
    if (distances.fourth <= search_radius)
    {
        mask |= 8;
    }
    return mask;
}

[[nodiscard]] double manhattanDistanceUnchecked(const float *samples, int64_t lhs, int64_t rhs, int64_t num_features)
{
    const float *lhs_ptr = samples + lhs * num_features;
    const float *rhs_ptr = samples + rhs * num_features;
    if (num_features >= 4 && hasRuntimeAvx2())
    {
        return manhattanDistanceAvx2(lhs_ptr, rhs_ptr, num_features);
    }
    if (num_features == 3)
    {
        return std::abs(static_cast<double>(lhs_ptr[0]) - static_cast<double>(rhs_ptr[0]))
               + std::abs(static_cast<double>(lhs_ptr[1]) - static_cast<double>(rhs_ptr[1]))
               + std::abs(static_cast<double>(lhs_ptr[2]) - static_cast<double>(rhs_ptr[2]));
    }

    double sum = 0.0;
    for (int64_t feature = 0; feature < num_features; ++feature)
    {
        sum += std::abs(static_cast<double>(lhs_ptr[feature]) - static_cast<double>(rhs_ptr[feature]));
    }
    return sum;
}

[[nodiscard]] double chebyshevDistanceUnchecked(const float *samples, int64_t lhs, int64_t rhs, int64_t num_features)
{
    const float *lhs_ptr = samples + lhs * num_features;
    const float *rhs_ptr = samples + rhs * num_features;
    if (num_features >= 4 && hasRuntimeAvx2())
    {
        return chebyshevDistanceAvx2(lhs_ptr, rhs_ptr, num_features);
    }
    if (num_features == 3)
    {
        const double diff0 = std::abs(static_cast<double>(lhs_ptr[0]) - static_cast<double>(rhs_ptr[0]));
        const double diff1 = std::abs(static_cast<double>(lhs_ptr[1]) - static_cast<double>(rhs_ptr[1]));
        const double diff2 = std::abs(static_cast<double>(lhs_ptr[2]) - static_cast<double>(rhs_ptr[2]));
        return std::max(diff0, std::max(diff1, diff2));
    }

    double max_diff = 0.0;
    for (int64_t feature = 0; feature < num_features; ++feature)
    {
        max_diff = std::max(
            max_diff, std::abs(static_cast<double>(lhs_ptr[feature]) - static_cast<double>(rhs_ptr[feature])));
    }
    return max_diff;
}

[[nodiscard]] double minkowskiPoweredDistanceUnchecked(const float *samples, int64_t lhs, int64_t rhs,
                                                       int64_t num_features, double minkowski_p)
{
    const float *lhs_ptr = samples + lhs * num_features;
    const float *rhs_ptr = samples + rhs * num_features;
    if (num_features >= 4 && isMinkowskiP3(minkowski_p) && hasRuntimeAvx2())
    {
        return minkowskiP3DistanceAvx2(lhs_ptr, rhs_ptr, num_features);
    }
    if (isMinkowskiP3(minkowski_p) && num_features == 3)
    {
        const double diff0 = std::abs(static_cast<double>(lhs_ptr[0]) - static_cast<double>(rhs_ptr[0]));
        const double diff1 = std::abs(static_cast<double>(lhs_ptr[1]) - static_cast<double>(rhs_ptr[1]));
        const double diff2 = std::abs(static_cast<double>(lhs_ptr[2]) - static_cast<double>(rhs_ptr[2]));
        return diff0 * diff0 * diff0 + diff1 * diff1 * diff1 + diff2 * diff2 * diff2;
    }
    if (minkowski_p == 2.0)
    {
        return squaredEuclideanDistanceUnchecked(samples, lhs, rhs, num_features);
    }
    if (minkowski_p == 1.0)
    {
        return manhattanDistanceUnchecked(samples, lhs, rhs, num_features);
    }

    double sum = 0.0;
    for (int64_t feature = 0; feature < num_features; ++feature)
    {
        const double diff = std::abs(static_cast<double>(lhs_ptr[feature]) - static_cast<double>(rhs_ptr[feature]));
        sum += std::pow(diff, minkowski_p);
    }
    return sum;
}

[[nodiscard]] double cosineDistanceUnchecked(const float *samples, int64_t lhs, int64_t rhs, int64_t num_features)
{
    const float *lhs_ptr = samples + lhs * num_features;
    const float *rhs_ptr = samples + rhs * num_features;

    double dot      = 0.0;
    double lhs_norm = 0.0;
    double rhs_norm = 0.0;
    if (num_features >= 4 && hasRuntimeAvx2())
    {
        dot      = dotProductAvx2(lhs_ptr, rhs_ptr, num_features);
        lhs_norm = dotProductAvx2(lhs_ptr, lhs_ptr, num_features);
        rhs_norm = dotProductAvx2(rhs_ptr, rhs_ptr, num_features);
    }
    else if (num_features == 3)
    {
        const double lhs0 = static_cast<double>(lhs_ptr[0]);
        const double lhs1 = static_cast<double>(lhs_ptr[1]);
        const double lhs2 = static_cast<double>(lhs_ptr[2]);
        const double rhs0 = static_cast<double>(rhs_ptr[0]);
        const double rhs1 = static_cast<double>(rhs_ptr[1]);
        const double rhs2 = static_cast<double>(rhs_ptr[2]);
        dot               = lhs0 * rhs0 + lhs1 * rhs1 + lhs2 * rhs2;
        lhs_norm          = lhs0 * lhs0 + lhs1 * lhs1 + lhs2 * lhs2;
        rhs_norm          = rhs0 * rhs0 + rhs1 * rhs1 + rhs2 * rhs2;
    }
    else
    {
        for (int64_t feature = 0; feature < num_features; ++feature)
        {
            const double lhs_value = static_cast<double>(lhs_ptr[feature]);
            const double rhs_value = static_cast<double>(rhs_ptr[feature]);
            dot += lhs_value * rhs_value;
            lhs_norm += lhs_value * lhs_value;
            rhs_norm += rhs_value * rhs_value;
        }
    }

    if (lhs_norm == 0.0 && rhs_norm == 0.0)
    {
        return 0.0;
    }
    if (lhs_norm == 0.0 || rhs_norm == 0.0)
    {
        return 1.0;
    }

    const double similarity = std::clamp(dot / (std::sqrt(lhs_norm) * std::sqrt(rhs_norm)), -1.0, 1.0);
    return 1.0 - similarity;
}

} // namespace

std::vector<double> cosineInverseNorms(const float *samples, int64_t num_samples, int64_t num_features)
{
    std::vector<double> result(static_cast<size_t>(num_samples), 0.0);
    const bool          use_avx2 = num_features >= 4 && hasRuntimeAvx2();
    for (int64_t sample = 0; sample < num_samples; ++sample)
    {
        const float *sample_ptr = samples + sample * num_features;
        double       norm       = 0.0;
        if (use_avx2)
        {
            norm = dotProductAvx2(sample_ptr, sample_ptr, num_features);
        }
        else
        {
            for (int64_t feature = 0; feature < num_features; ++feature)
            {
                const double sample_value = static_cast<double>(sample_ptr[feature]);
                norm += sample_value * sample_value;
            }
        }
        if (norm > 0.0)
        {
            result[static_cast<size_t>(sample)] = 1.0 / std::sqrt(norm);
        }
    }
    return result;
}

SearchDistanceCalculator::SearchDistanceCalculator(const float *samples, int64_t num_features, ClusteringMetric metric,
                                                   double minkowski_p,
                                                   const std::vector<double> *inverse_norms)
    : samples_(samples)
    , num_features_(num_features)
    , metric_(metric)
    , minkowski_p_(minkowski_p)
    , inverse_norms_(inverse_norms)
{
}

double SearchDistanceCalculator::operator()(int64_t lhs, int64_t rhs) const
{
    if (metric_ == ClusteringMetric::Cosine && inverse_norms_ != nullptr)
    {
        const double lhs_inv_norm = (*inverse_norms_)[static_cast<size_t>(lhs)];
        const double rhs_inv_norm = (*inverse_norms_)[static_cast<size_t>(rhs)];
        if (lhs_inv_norm == 0.0 && rhs_inv_norm == 0.0)
        {
            return 0.0;
        }
        if (lhs_inv_norm == 0.0 || rhs_inv_norm == 0.0)
        {
            return 1.0;
        }

        const float *lhs_ptr = samples_ + lhs * num_features_;
        const float *rhs_ptr = samples_ + rhs * num_features_;
        double       dot     = 0.0;
        if (num_features_ >= 4 && hasRuntimeAvx2())
        {
            dot = dotProductAvx2(lhs_ptr, rhs_ptr, num_features_);
        }
        else
        {
            for (int64_t feature = 0; feature < num_features_; ++feature)
            {
                dot += static_cast<double>(lhs_ptr[feature]) * static_cast<double>(rhs_ptr[feature]);
            }
        }
        const double similarity = std::clamp(dot * lhs_inv_norm * rhs_inv_norm, -1.0, 1.0);
        return 1.0 - similarity;
    }

    return clusteringSearchDistance(samples_, lhs, rhs, num_features_, metric_, minkowski_p_);
}

bool SearchDistanceCalculator::canUseBlock4() const
{
    if (!hasRuntimeAvx2())
    {
        return false;
    }
    return canUseAvx2Block4(num_features_, metric_, minkowski_p_, inverse_norms_ != nullptr);
}

DistanceBlock4 SearchDistanceCalculator::block4(int64_t lhs, int64_t first_rhs) const
{
    if (canUseBlock4())
    {
        return block4Avx2(samples_, num_features_, metric_, minkowski_p_, inverse_norms_, lhs, first_rhs);
    }
    return {(*this)(lhs, first_rhs), (*this)(lhs, first_rhs + 1), (*this)(lhs, first_rhs + 2),
            (*this)(lhs, first_rhs + 3)};
}

DistanceBlock4 SearchDistanceCalculator::indexedBlock4(int64_t lhs, const int64_t *rhs_indices) const
{
    if (canUseBlock4())
    {
        return indexedBlock4Avx2(samples_, num_features_, metric_, minkowski_p_, inverse_norms_, lhs, rhs_indices);
    }
    return {(*this)(lhs, rhs_indices[0]), (*this)(lhs, rhs_indices[1]), (*this)(lhs, rhs_indices[2]),
            (*this)(lhs, rhs_indices[3])};
}

int SearchDistanceCalculator::withinRadiusMask4(int64_t lhs, int64_t first_rhs, double search_radius) const
{
    if (num_features_ >= 4 && canUseBlock4())
    {
        if (metric_ == ClusteringMetric::Euclidean
            || (metric_ == ClusteringMetric::Minkowski && minkowski_p_ == 2.0))
        {
            return maskFromDistanceBlock4(block4(lhs, first_rhs), search_radius);
        }
        return maskFromDistanceBlock4({(*this)(lhs, first_rhs), (*this)(lhs, first_rhs + 1),
                                       (*this)(lhs, first_rhs + 2), (*this)(lhs, first_rhs + 3)},
                                      search_radius);
    }
    const DistanceBlock4 distances = block4(lhs, first_rhs);
    return maskFromDistanceBlock4(distances, search_radius);
}

int SearchDistanceCalculator::indexedWithinRadiusMask4(int64_t lhs, const int64_t *rhs_indices,
                                                       double search_radius) const
{
    if (num_features_ >= 4 && canUseBlock4())
    {
        if (metric_ == ClusteringMetric::Euclidean
            || (metric_ == ClusteringMetric::Minkowski && minkowski_p_ == 2.0))
        {
            return maskFromDistanceBlock4(indexedBlock4(lhs, rhs_indices), search_radius);
        }
        return maskFromDistanceBlock4({(*this)(lhs, rhs_indices[0]), (*this)(lhs, rhs_indices[1]),
                                       (*this)(lhs, rhs_indices[2]), (*this)(lhs, rhs_indices[3])},
                                      search_radius);
    }
    const DistanceBlock4 distances = indexedBlock4(lhs, rhs_indices);
    return maskFromDistanceBlock4(distances, search_radius);
}

namespace {

[[nodiscard]] double searchRadiusForMetric(double radius, ClusteringMetric metric, double minkowski_p)
{
    switch (metric)
    {
    case ClusteringMetric::Euclidean:
        return radius * radius;
    case ClusteringMetric::Minkowski:
        return minkowskiPower(radius, minkowski_p);
    case ClusteringMetric::Manhattan:
    case ClusteringMetric::Chebyshev:
    case ClusteringMetric::Cosine:
        return radius;
    default:
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "unsupported clustering metric");
    }
}

[[nodiscard]] double outputDistanceForMetric(double search_distance, ClusteringMetric metric, double minkowski_p)
{
    switch (metric)
    {
    case ClusteringMetric::Euclidean:
        return std::sqrt(search_distance);
    case ClusteringMetric::Minkowski:
        return minkowskiRoot(search_distance, minkowski_p);
    case ClusteringMetric::Manhattan:
    case ClusteringMetric::Chebyshev:
    case ClusteringMetric::Cosine:
        return search_distance;
    default:
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "unsupported clustering metric");
    }
}

} // namespace

double squaredEuclideanDistance(const float *samples, int64_t lhs, int64_t rhs, int64_t num_features)
{
    double       sum     = 0.0;
    const float *lhs_ptr = samples + lhs * num_features;
    const float *rhs_ptr = samples + rhs * num_features;
    for (int64_t feature = 0; feature < num_features; ++feature)
    {
        const float lhs_value = lhs_ptr[feature];
        const float rhs_value = rhs_ptr[feature];
        if (!std::isfinite(lhs_value) || !std::isfinite(rhs_value))
        {
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "samples must be finite");
        }
        const double diff = static_cast<double>(lhs_value) - static_cast<double>(rhs_value);
        sum += diff * diff;
    }
    return sum;
}

double euclideanDistance(const float *samples, int64_t lhs, int64_t rhs, int64_t num_features)
{
    return std::sqrt(squaredEuclideanDistance(samples, lhs, rhs, num_features));
}

double clusteringDistance(const float *samples, int64_t lhs, int64_t rhs, int64_t num_features, ClusteringMetric metric,
                          double minkowski_p)
{
    switch (metric)
    {
    case ClusteringMetric::Euclidean:
        return euclideanDistance(samples, lhs, rhs, num_features);
    case ClusteringMetric::Manhattan:
        return manhattanDistanceUnchecked(samples, lhs, rhs, num_features);
    case ClusteringMetric::Chebyshev:
        return chebyshevDistanceUnchecked(samples, lhs, rhs, num_features);
    case ClusteringMetric::Minkowski:
    {
        if (!std::isfinite(minkowski_p) || minkowski_p <= 0.0)
        {
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "minkowski_p must be positive and finite");
        }
        return minkowskiRoot(minkowskiPoweredDistanceUnchecked(samples, lhs, rhs, num_features, minkowski_p),
                             minkowski_p);
    }
    case ClusteringMetric::Cosine:
        return cosineDistanceUnchecked(samples, lhs, rhs, num_features);
    default:
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "unsupported clustering metric");
    }
}

double clusteringSearchDistance(const float *samples, int64_t lhs, int64_t rhs, int64_t num_features,
                                ClusteringMetric metric, double minkowski_p)
{
    switch (metric)
    {
    case ClusteringMetric::Euclidean:
        return squaredEuclideanDistanceUnchecked(samples, lhs, rhs, num_features);
    case ClusteringMetric::Manhattan:
        return manhattanDistanceUnchecked(samples, lhs, rhs, num_features);
    case ClusteringMetric::Chebyshev:
        return chebyshevDistanceUnchecked(samples, lhs, rhs, num_features);
    case ClusteringMetric::Minkowski:
    {
        if (!std::isfinite(minkowski_p) || minkowski_p <= 0.0)
        {
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "minkowski_p must be positive and finite");
        }
        return minkowskiPoweredDistanceUnchecked(samples, lhs, rhs, num_features, minkowski_p);
    }
    case ClusteringMetric::Cosine:
        return cosineDistanceUnchecked(samples, lhs, rhs, num_features);
    default:
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "unsupported clustering metric");
    }
}

double clusteringMinkowskiPower(double value, double minkowski_p)
{
    return minkowskiPower(value, minkowski_p);
}

double clusteringMinkowskiRoot(double value, double minkowski_p)
{
    return minkowskiRoot(value, minkowski_p);
}

double clusteringSearchRadius(double radius, ClusteringMetric metric, double minkowski_p)
{
    return searchRadiusForMetric(radius, metric, minkowski_p);
}

double clusteringOutputDistance(double search_distance, ClusteringMetric metric, double minkowski_p)
{
    return outputDistanceForMetric(search_distance, metric, minkowski_p);
}

} // namespace irt::ops::detail
