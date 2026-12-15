#include "ClusteringDistanceSimd.hpp"

#if defined(_MSC_VER)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#elif defined(__clang__) || defined(__GNUC__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <algorithm>
#include <cmath>

#if defined(INFERRT_OPS_SIMD_AVX2)
#include <immintrin.h>
#endif

namespace irt::ops::detail {
namespace {

[[nodiscard]] bool isMinkowskiP3(double minkowski_p)
{
    return std::abs(minkowski_p - 3.0) <= 1e-12;
}

#if defined(INFERRT_OPS_SIMD_AVX2)

[[nodiscard]] double sampleValue(const float *samples, int64_t sample, int64_t feature, int64_t num_features)
{
    return static_cast<double>(samples[sample * num_features + feature]);
}

[[nodiscard]] __m256d absPd256(__m256d value)
{
    return _mm256_andnot_pd(_mm256_set1_pd(-0.0), value);
}

[[nodiscard]] __m256d loadFloat4AsDouble(const float *values)
{
    return _mm256_cvtps_pd(_mm_loadu_ps(values));
}

[[nodiscard]] double sumPd256(__m256d values)
{
    double lanes[4];
    _mm256_storeu_pd(lanes, values);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

[[nodiscard]] double maxPd256(__m256d values)
{
    double lanes[4];
    _mm256_storeu_pd(lanes, values);
    return std::max(std::max(lanes[0], lanes[1]), std::max(lanes[2], lanes[3]));
}

[[nodiscard]] __m256d loadContiguousFeature4(const float *samples, int64_t num_features, int64_t first_sample,
                                             int64_t feature)
{
    return _mm256_set_pd(static_cast<double>(samples[(first_sample + 3) * num_features + feature]),
                         static_cast<double>(samples[(first_sample + 2) * num_features + feature]),
                         static_cast<double>(samples[(first_sample + 1) * num_features + feature]),
                         static_cast<double>(samples[first_sample * num_features + feature]));
}

[[nodiscard]] __m256d loadIndexedFeature4(const float *samples, int64_t num_features, const int64_t *indices,
                                          int64_t feature)
{
    return _mm256_set_pd(static_cast<double>(samples[indices[3] * num_features + feature]),
                         static_cast<double>(samples[indices[2] * num_features + feature]),
                         static_cast<double>(samples[indices[1] * num_features + feature]),
                         static_cast<double>(samples[indices[0] * num_features + feature]));
}

[[nodiscard]] DistanceBlock4 storeDistanceBlock4(__m256d values)
{
    double lanes[4];
    _mm256_storeu_pd(lanes, values);
    return {lanes[0], lanes[1], lanes[2], lanes[3]};
}

[[nodiscard]] double cosineDistanceFromDot(double dot, double lhs_inv_norm, double rhs_inv_norm)
{
    if (lhs_inv_norm == 0.0 && rhs_inv_norm == 0.0)
    {
        return 0.0;
    }
    if (lhs_inv_norm == 0.0 || rhs_inv_norm == 0.0)
    {
        return 1.0;
    }
    const double similarity = std::clamp(dot * lhs_inv_norm * rhs_inv_norm, -1.0, 1.0);
    return 1.0 - similarity;
}

[[nodiscard]] DistanceBlock4 highDimSquaredEuclideanBlock4(const float *lhs_ptr, const float *rhs0_ptr,
                                                           const float *rhs1_ptr, const float *rhs2_ptr,
                                                           const float *rhs3_ptr, int64_t num_features)
{
    __m256d sum0    = _mm256_setzero_pd();
    __m256d sum1    = _mm256_setzero_pd();
    __m256d sum2    = _mm256_setzero_pd();
    __m256d sum3    = _mm256_setzero_pd();
    int64_t feature = 0;
    for (; feature + 3 < num_features; feature += 4)
    {
        const __m256d lhs = loadFloat4AsDouble(lhs_ptr + feature);
        const auto accumulate = [&](const float *rhs_ptr, __m256d &sum)
        {
            const __m256d diff = _mm256_sub_pd(lhs, loadFloat4AsDouble(rhs_ptr + feature));
            sum                = _mm256_add_pd(sum, _mm256_mul_pd(diff, diff));
        };
        accumulate(rhs0_ptr, sum0);
        accumulate(rhs1_ptr, sum1);
        accumulate(rhs2_ptr, sum2);
        accumulate(rhs3_ptr, sum3);
    }

    DistanceBlock4 result{sumPd256(sum0), sumPd256(sum1), sumPd256(sum2), sumPd256(sum3)};
    for (; feature < num_features; ++feature)
    {
        const double lhs = static_cast<double>(lhs_ptr[feature]);
        const auto add = [&](const float *rhs_ptr, double &sum)
        {
            const double diff = lhs - static_cast<double>(rhs_ptr[feature]);
            sum += diff * diff;
        };
        add(rhs0_ptr, result.first);
        add(rhs1_ptr, result.second);
        add(rhs2_ptr, result.third);
        add(rhs3_ptr, result.fourth);
    }
    return result;
}

[[nodiscard]] DistanceBlock4 highDimManhattanBlock4(const float *lhs_ptr, const float *rhs0_ptr,
                                                    const float *rhs1_ptr, const float *rhs2_ptr,
                                                    const float *rhs3_ptr, int64_t num_features)
{
    __m256d sum0    = _mm256_setzero_pd();
    __m256d sum1    = _mm256_setzero_pd();
    __m256d sum2    = _mm256_setzero_pd();
    __m256d sum3    = _mm256_setzero_pd();
    int64_t feature = 0;
    for (; feature + 3 < num_features; feature += 4)
    {
        const __m256d lhs = loadFloat4AsDouble(lhs_ptr + feature);
        const auto accumulate = [&](const float *rhs_ptr, __m256d &sum)
        {
            const __m256d diff = absPd256(_mm256_sub_pd(lhs, loadFloat4AsDouble(rhs_ptr + feature)));
            sum                = _mm256_add_pd(sum, diff);
        };
        accumulate(rhs0_ptr, sum0);
        accumulate(rhs1_ptr, sum1);
        accumulate(rhs2_ptr, sum2);
        accumulate(rhs3_ptr, sum3);
    }

    DistanceBlock4 result{sumPd256(sum0), sumPd256(sum1), sumPd256(sum2), sumPd256(sum3)};
    for (; feature < num_features; ++feature)
    {
        const double lhs = static_cast<double>(lhs_ptr[feature]);
        const auto add = [&](const float *rhs_ptr, double &sum)
        { sum += std::abs(lhs - static_cast<double>(rhs_ptr[feature])); };
        add(rhs0_ptr, result.first);
        add(rhs1_ptr, result.second);
        add(rhs2_ptr, result.third);
        add(rhs3_ptr, result.fourth);
    }
    return result;
}

[[nodiscard]] DistanceBlock4 highDimChebyshevBlock4(const float *lhs_ptr, const float *rhs0_ptr,
                                                    const float *rhs1_ptr, const float *rhs2_ptr,
                                                    const float *rhs3_ptr, int64_t num_features)
{
    __m256d max0    = _mm256_setzero_pd();
    __m256d max1    = _mm256_setzero_pd();
    __m256d max2    = _mm256_setzero_pd();
    __m256d max3    = _mm256_setzero_pd();
    int64_t feature = 0;
    for (; feature + 3 < num_features; feature += 4)
    {
        const __m256d lhs = loadFloat4AsDouble(lhs_ptr + feature);
        const auto accumulate = [&](const float *rhs_ptr, __m256d &max_value)
        {
            const __m256d diff = absPd256(_mm256_sub_pd(lhs, loadFloat4AsDouble(rhs_ptr + feature)));
            max_value          = _mm256_max_pd(max_value, diff);
        };
        accumulate(rhs0_ptr, max0);
        accumulate(rhs1_ptr, max1);
        accumulate(rhs2_ptr, max2);
        accumulate(rhs3_ptr, max3);
    }

    DistanceBlock4 result{maxPd256(max0), maxPd256(max1), maxPd256(max2), maxPd256(max3)};
    for (; feature < num_features; ++feature)
    {
        const double lhs = static_cast<double>(lhs_ptr[feature]);
        const auto update = [&](const float *rhs_ptr, double &max_value)
        { max_value = std::max(max_value, std::abs(lhs - static_cast<double>(rhs_ptr[feature]))); };
        update(rhs0_ptr, result.first);
        update(rhs1_ptr, result.second);
        update(rhs2_ptr, result.third);
        update(rhs3_ptr, result.fourth);
    }
    return result;
}

[[nodiscard]] DistanceBlock4 highDimMinkowskiP3Block4(const float *lhs_ptr, const float *rhs0_ptr,
                                                      const float *rhs1_ptr, const float *rhs2_ptr,
                                                      const float *rhs3_ptr, int64_t num_features)
{
    __m256d sum0    = _mm256_setzero_pd();
    __m256d sum1    = _mm256_setzero_pd();
    __m256d sum2    = _mm256_setzero_pd();
    __m256d sum3    = _mm256_setzero_pd();
    int64_t feature = 0;
    for (; feature + 3 < num_features; feature += 4)
    {
        const __m256d lhs = loadFloat4AsDouble(lhs_ptr + feature);
        const auto accumulate = [&](const float *rhs_ptr, __m256d &sum)
        {
            const __m256d diff   = absPd256(_mm256_sub_pd(lhs, loadFloat4AsDouble(rhs_ptr + feature)));
            const __m256d diff_2 = _mm256_mul_pd(diff, diff);
            sum                  = _mm256_add_pd(sum, _mm256_mul_pd(diff_2, diff));
        };
        accumulate(rhs0_ptr, sum0);
        accumulate(rhs1_ptr, sum1);
        accumulate(rhs2_ptr, sum2);
        accumulate(rhs3_ptr, sum3);
    }

    DistanceBlock4 result{sumPd256(sum0), sumPd256(sum1), sumPd256(sum2), sumPd256(sum3)};
    for (; feature < num_features; ++feature)
    {
        const double lhs = static_cast<double>(lhs_ptr[feature]);
        const auto add = [&](const float *rhs_ptr, double &sum)
        {
            const double diff = std::abs(lhs - static_cast<double>(rhs_ptr[feature]));
            sum += diff * diff * diff;
        };
        add(rhs0_ptr, result.first);
        add(rhs1_ptr, result.second);
        add(rhs2_ptr, result.third);
        add(rhs3_ptr, result.fourth);
    }
    return result;
}

[[nodiscard]] DistanceBlock4 highDimDotBlock4(const float *lhs_ptr, const float *rhs0_ptr, const float *rhs1_ptr,
                                              const float *rhs2_ptr, const float *rhs3_ptr, int64_t num_features)
{
    __m256d sum0    = _mm256_setzero_pd();
    __m256d sum1    = _mm256_setzero_pd();
    __m256d sum2    = _mm256_setzero_pd();
    __m256d sum3    = _mm256_setzero_pd();
    int64_t feature = 0;
    for (; feature + 3 < num_features; feature += 4)
    {
        const __m256d lhs = loadFloat4AsDouble(lhs_ptr + feature);
        const auto accumulate = [&](const float *rhs_ptr, __m256d &sum)
        { sum = _mm256_add_pd(sum, _mm256_mul_pd(lhs, loadFloat4AsDouble(rhs_ptr + feature))); };
        accumulate(rhs0_ptr, sum0);
        accumulate(rhs1_ptr, sum1);
        accumulate(rhs2_ptr, sum2);
        accumulate(rhs3_ptr, sum3);
    }

    DistanceBlock4 result{sumPd256(sum0), sumPd256(sum1), sumPd256(sum2), sumPd256(sum3)};
    for (; feature < num_features; ++feature)
    {
        const double lhs = static_cast<double>(lhs_ptr[feature]);
        const auto add = [&](const float *rhs_ptr, double &sum)
        { sum += lhs * static_cast<double>(rhs_ptr[feature]); };
        add(rhs0_ptr, result.first);
        add(rhs1_ptr, result.second);
        add(rhs2_ptr, result.third);
        add(rhs3_ptr, result.fourth);
    }
    return result;
}

[[nodiscard]] DistanceBlock4 highDimSearchDistanceBlock4(const float *lhs_ptr, const float *rhs0_ptr,
                                                         const float *rhs1_ptr, const float *rhs2_ptr,
                                                         const float *rhs3_ptr, int64_t num_features,
                                                         ClusteringMetric metric, double minkowski_p)
{
    if (metric == ClusteringMetric::Euclidean || (metric == ClusteringMetric::Minkowski && minkowski_p == 2.0))
    {
        return highDimSquaredEuclideanBlock4(lhs_ptr, rhs0_ptr, rhs1_ptr, rhs2_ptr, rhs3_ptr, num_features);
    }
    if (metric == ClusteringMetric::Manhattan || (metric == ClusteringMetric::Minkowski && minkowski_p == 1.0))
    {
        return highDimManhattanBlock4(lhs_ptr, rhs0_ptr, rhs1_ptr, rhs2_ptr, rhs3_ptr, num_features);
    }
    if (metric == ClusteringMetric::Chebyshev)
    {
        return highDimChebyshevBlock4(lhs_ptr, rhs0_ptr, rhs1_ptr, rhs2_ptr, rhs3_ptr, num_features);
    }
    return highDimMinkowskiP3Block4(lhs_ptr, rhs0_ptr, rhs1_ptr, rhs2_ptr, rhs3_ptr, num_features);
}

[[nodiscard]] DistanceBlock4 highDimCosineDistanceBlock4(const float *lhs_ptr, const float *rhs0_ptr,
                                                         const float *rhs1_ptr, const float *rhs2_ptr,
                                                         const float *rhs3_ptr, int64_t num_features,
                                                         double lhs_inv_norm, double rhs_inv0, double rhs_inv1,
                                                         double rhs_inv2, double rhs_inv3)
{
    DistanceBlock4 dots = highDimDotBlock4(lhs_ptr, rhs0_ptr, rhs1_ptr, rhs2_ptr, rhs3_ptr, num_features);
    return {cosineDistanceFromDot(dots.first, lhs_inv_norm, rhs_inv0),
            cosineDistanceFromDot(dots.second, lhs_inv_norm, rhs_inv1),
            cosineDistanceFromDot(dots.third, lhs_inv_norm, rhs_inv2),
            cosineDistanceFromDot(dots.fourth, lhs_inv_norm, rhs_inv3)};
}

template <typename LoadRhsFeature>
[[nodiscard]] __m256d lowDimSearchDistance4(const float *samples, int64_t num_features, int64_t lhs,
                                            LoadRhsFeature load_rhs_feature, ClusteringMetric metric,
                                            double minkowski_p)
{
    __m256d result = _mm256_setzero_pd();
    for (int64_t feature = 0; feature < num_features; ++feature)
    {
        const __m256d lhs_value = _mm256_set1_pd(sampleValue(samples, lhs, feature, num_features));
        const __m256d rhs_value = load_rhs_feature(feature);
        const __m256d diff      = absPd256(_mm256_sub_pd(lhs_value, rhs_value));

        if (metric == ClusteringMetric::Chebyshev)
        {
            result = _mm256_max_pd(result, diff);
        }
        else if (metric == ClusteringMetric::Minkowski && isMinkowskiP3(minkowski_p))
        {
            const __m256d diff_2 = _mm256_mul_pd(diff, diff);
            result               = _mm256_add_pd(result, _mm256_mul_pd(diff_2, diff));
        }
        else if (metric == ClusteringMetric::Euclidean
                 || (metric == ClusteringMetric::Minkowski && minkowski_p == 2.0))
        {
            result = _mm256_add_pd(result, _mm256_mul_pd(diff, diff));
        }
        else
        {
            result = _mm256_add_pd(result, diff);
        }
    }
    return result;
}

template <typename LoadRhsFeature>
[[nodiscard]] __m256d lowDimCosineDistance4(const float *samples, int64_t num_features, int64_t lhs,
                                            LoadRhsFeature load_rhs_feature, double lhs_inv_norm,
                                            __m256d rhs_inv_norms)
{
    __m256d dot = _mm256_setzero_pd();
    for (int64_t feature = 0; feature < num_features; ++feature)
    {
        const __m256d lhs_value = _mm256_set1_pd(sampleValue(samples, lhs, feature, num_features));
        dot                     = _mm256_add_pd(dot, _mm256_mul_pd(lhs_value, load_rhs_feature(feature)));
    }
    __m256d similarity = _mm256_mul_pd(_mm256_mul_pd(dot, _mm256_set1_pd(lhs_inv_norm)), rhs_inv_norms);
    similarity         = _mm256_min_pd(_mm256_max_pd(similarity, _mm256_set1_pd(-1.0)), _mm256_set1_pd(1.0));
    return _mm256_sub_pd(_mm256_set1_pd(1.0), similarity);
}

#endif

} // namespace

double squaredEuclideanDistanceAvx2(const float *lhs_ptr, const float *rhs_ptr, int64_t num_features)
{
#if defined(INFERRT_OPS_SIMD_AVX2)
    __m256d sum     = _mm256_setzero_pd();
    int64_t feature = 0;
    for (; feature + 3 < num_features; feature += 4)
    {
        const __m256d lhs  = loadFloat4AsDouble(lhs_ptr + feature);
        const __m256d rhs  = loadFloat4AsDouble(rhs_ptr + feature);
        const __m256d diff = _mm256_sub_pd(lhs, rhs);
        sum                = _mm256_add_pd(sum, _mm256_mul_pd(diff, diff));
    }
    double result = sumPd256(sum);
    for (; feature < num_features; ++feature)
    {
        const double diff = static_cast<double>(lhs_ptr[feature]) - static_cast<double>(rhs_ptr[feature]);
        result += diff * diff;
    }
    return result;
#else
    (void)lhs_ptr;
    (void)rhs_ptr;
    (void)num_features;
    return 0.0;
#endif
}

double manhattanDistanceAvx2(const float *lhs_ptr, const float *rhs_ptr, int64_t num_features)
{
#if defined(INFERRT_OPS_SIMD_AVX2)
    __m256d sum     = _mm256_setzero_pd();
    int64_t feature = 0;
    for (; feature + 3 < num_features; feature += 4)
    {
        const __m256d lhs  = loadFloat4AsDouble(lhs_ptr + feature);
        const __m256d rhs  = loadFloat4AsDouble(rhs_ptr + feature);
        const __m256d diff = absPd256(_mm256_sub_pd(lhs, rhs));
        sum                = _mm256_add_pd(sum, diff);
    }
    double result = sumPd256(sum);
    for (; feature < num_features; ++feature)
    {
        result += std::abs(static_cast<double>(lhs_ptr[feature]) - static_cast<double>(rhs_ptr[feature]));
    }
    return result;
#else
    (void)lhs_ptr;
    (void)rhs_ptr;
    (void)num_features;
    return 0.0;
#endif
}

double chebyshevDistanceAvx2(const float *lhs_ptr, const float *rhs_ptr, int64_t num_features)
{
#if defined(INFERRT_OPS_SIMD_AVX2)
    __m256d max_diff = _mm256_setzero_pd();
    int64_t feature  = 0;
    for (; feature + 3 < num_features; feature += 4)
    {
        const __m256d lhs  = loadFloat4AsDouble(lhs_ptr + feature);
        const __m256d rhs  = loadFloat4AsDouble(rhs_ptr + feature);
        const __m256d diff = absPd256(_mm256_sub_pd(lhs, rhs));
        max_diff           = _mm256_max_pd(max_diff, diff);
    }
    double result = maxPd256(max_diff);
    for (; feature < num_features; ++feature)
    {
        result = std::max(result,
                          std::abs(static_cast<double>(lhs_ptr[feature]) - static_cast<double>(rhs_ptr[feature])));
    }
    return result;
#else
    (void)lhs_ptr;
    (void)rhs_ptr;
    (void)num_features;
    return 0.0;
#endif
}

double minkowskiP3DistanceAvx2(const float *lhs_ptr, const float *rhs_ptr, int64_t num_features)
{
#if defined(INFERRT_OPS_SIMD_AVX2)
    __m256d sum     = _mm256_setzero_pd();
    int64_t feature = 0;
    for (; feature + 3 < num_features; feature += 4)
    {
        const __m256d lhs    = loadFloat4AsDouble(lhs_ptr + feature);
        const __m256d rhs    = loadFloat4AsDouble(rhs_ptr + feature);
        const __m256d diff   = absPd256(_mm256_sub_pd(lhs, rhs));
        const __m256d diff_2 = _mm256_mul_pd(diff, diff);
        sum                  = _mm256_add_pd(sum, _mm256_mul_pd(diff_2, diff));
    }
    double result = sumPd256(sum);
    for (; feature < num_features; ++feature)
    {
        const double diff = std::abs(static_cast<double>(lhs_ptr[feature]) - static_cast<double>(rhs_ptr[feature]));
        result += diff * diff * diff;
    }
    return result;
#else
    (void)lhs_ptr;
    (void)rhs_ptr;
    (void)num_features;
    return 0.0;
#endif
}

double dotProductAvx2(const float *lhs_ptr, const float *rhs_ptr, int64_t num_features)
{
#if defined(INFERRT_OPS_SIMD_AVX2)
    __m256d sum     = _mm256_setzero_pd();
    int64_t feature = 0;
    for (; feature + 3 < num_features; feature += 4)
    {
        const __m256d lhs = loadFloat4AsDouble(lhs_ptr + feature);
        const __m256d rhs = loadFloat4AsDouble(rhs_ptr + feature);
        sum               = _mm256_add_pd(sum, _mm256_mul_pd(lhs, rhs));
    }
    double result = sumPd256(sum);
    for (; feature < num_features; ++feature)
    {
        result += static_cast<double>(lhs_ptr[feature]) * static_cast<double>(rhs_ptr[feature]);
    }
    return result;
#else
    (void)lhs_ptr;
    (void)rhs_ptr;
    (void)num_features;
    return 0.0;
#endif
}

bool canUseAvx2Block4(int64_t num_features, ClusteringMetric metric, double minkowski_p, bool has_inverse_norms)
{
#if defined(INFERRT_OPS_SIMD_AVX2)
    if (num_features < 1)
    {
        return false;
    }
    if (num_features < 4 && metric == ClusteringMetric::Cosine)
    {
        return has_inverse_norms;
    }
    return metric == ClusteringMetric::Euclidean || metric == ClusteringMetric::Manhattan
           || metric == ClusteringMetric::Chebyshev || metric == ClusteringMetric::Cosine
           || (metric == ClusteringMetric::Minkowski
               && (isMinkowskiP3(minkowski_p) || minkowski_p == 1.0 || minkowski_p == 2.0));
#else
    (void)num_features;
    (void)metric;
    (void)minkowski_p;
    (void)has_inverse_norms;
    return false;
#endif
}

DistanceBlock4 block4Avx2(const float *samples, int64_t num_features, ClusteringMetric metric, double minkowski_p,
                          const std::vector<double> *inverse_norms, int64_t lhs, int64_t first_rhs)
{
#if defined(INFERRT_OPS_SIMD_AVX2)
    if (num_features < 4)
    {
        const auto load_rhs_feature = [&](int64_t feature)
        { return loadContiguousFeature4(samples, num_features, first_rhs, feature); };
        if (metric == ClusteringMetric::Cosine)
        {
            const double lhs_inv_norm = (*inverse_norms)[static_cast<size_t>(lhs)];
            const double rhs_inv0     = (*inverse_norms)[static_cast<size_t>(first_rhs)];
            const double rhs_inv1     = (*inverse_norms)[static_cast<size_t>(first_rhs + 1)];
            const double rhs_inv2     = (*inverse_norms)[static_cast<size_t>(first_rhs + 2)];
            const double rhs_inv3     = (*inverse_norms)[static_cast<size_t>(first_rhs + 3)];
            if (lhs_inv_norm != 0.0 && rhs_inv0 != 0.0 && rhs_inv1 != 0.0 && rhs_inv2 != 0.0 && rhs_inv3 != 0.0)
            {
                return storeDistanceBlock4(
                    lowDimCosineDistance4(samples, num_features, lhs, load_rhs_feature, lhs_inv_norm,
                                          _mm256_set_pd(rhs_inv3, rhs_inv2, rhs_inv1, rhs_inv0)));
            }
            auto scalarCosine = [&](int64_t rhs_idx, double rhs_inv)
            {
                double dot = 0.0;
                for (int64_t f = 0; f < num_features; ++f)
                {
                    dot += sampleValue(samples, lhs, f, num_features) * sampleValue(samples, rhs_idx, f, num_features);
                }
                return cosineDistanceFromDot(dot, lhs_inv_norm, rhs_inv);
            };
            return {scalarCosine(first_rhs, rhs_inv0), scalarCosine(first_rhs + 1, rhs_inv1),
                    scalarCosine(first_rhs + 2, rhs_inv2), scalarCosine(first_rhs + 3, rhs_inv3)};
        }
        return storeDistanceBlock4(
            lowDimSearchDistance4(samples, num_features, lhs, load_rhs_feature, metric, minkowski_p));
    }

    const float *lhs_ptr  = samples + lhs * num_features;
    const float *rhs0_ptr = samples + first_rhs * num_features;
    const float *rhs1_ptr = rhs0_ptr + num_features;
    const float *rhs2_ptr = rhs1_ptr + num_features;
    const float *rhs3_ptr = rhs2_ptr + num_features;
    if (metric == ClusteringMetric::Cosine)
    {
        const double lhs_inv_norm = (*inverse_norms)[static_cast<size_t>(lhs)];
        const double rhs_inv0     = (*inverse_norms)[static_cast<size_t>(first_rhs)];
        const double rhs_inv1     = (*inverse_norms)[static_cast<size_t>(first_rhs + 1)];
        const double rhs_inv2     = (*inverse_norms)[static_cast<size_t>(first_rhs + 2)];
        const double rhs_inv3     = (*inverse_norms)[static_cast<size_t>(first_rhs + 3)];
        return highDimCosineDistanceBlock4(lhs_ptr, rhs0_ptr, rhs1_ptr, rhs2_ptr, rhs3_ptr, num_features,
                                           lhs_inv_norm, rhs_inv0, rhs_inv1, rhs_inv2, rhs_inv3);
    }
    return highDimSearchDistanceBlock4(lhs_ptr, rhs0_ptr, rhs1_ptr, rhs2_ptr, rhs3_ptr, num_features, metric,
                                       minkowski_p);
#else
    (void)samples;
    (void)num_features;
    (void)metric;
    (void)minkowski_p;
    (void)inverse_norms;
    (void)lhs;
    (void)first_rhs;
    return {};
#endif
}

DistanceBlock4 indexedBlock4Avx2(const float *samples, int64_t num_features, ClusteringMetric metric, double minkowski_p,
                                 const std::vector<double> *inverse_norms, int64_t lhs, const int64_t *rhs_indices)
{
#if defined(INFERRT_OPS_SIMD_AVX2)
    if (num_features < 4)
    {
        const auto load_rhs_feature = [&](int64_t feature)
        { return loadIndexedFeature4(samples, num_features, rhs_indices, feature); };
        if (metric == ClusteringMetric::Cosine)
        {
            const double lhs_inv_norm = (*inverse_norms)[static_cast<size_t>(lhs)];
            const double rhs_inv0     = (*inverse_norms)[static_cast<size_t>(rhs_indices[0])];
            const double rhs_inv1     = (*inverse_norms)[static_cast<size_t>(rhs_indices[1])];
            const double rhs_inv2     = (*inverse_norms)[static_cast<size_t>(rhs_indices[2])];
            const double rhs_inv3     = (*inverse_norms)[static_cast<size_t>(rhs_indices[3])];
            if (lhs_inv_norm != 0.0 && rhs_inv0 != 0.0 && rhs_inv1 != 0.0 && rhs_inv2 != 0.0 && rhs_inv3 != 0.0)
            {
                return storeDistanceBlock4(
                    lowDimCosineDistance4(samples, num_features, lhs, load_rhs_feature, lhs_inv_norm,
                                          _mm256_set_pd(rhs_inv3, rhs_inv2, rhs_inv1, rhs_inv0)));
            }
            auto scalarCosine = [&](int64_t rhs_idx, double rhs_inv)
            {
                double dot = 0.0;
                for (int64_t f = 0; f < num_features; ++f)
                {
                    dot += sampleValue(samples, lhs, f, num_features) * sampleValue(samples, rhs_idx, f, num_features);
                }
                return cosineDistanceFromDot(dot, lhs_inv_norm, rhs_inv);
            };
            return {scalarCosine(rhs_indices[0], rhs_inv0), scalarCosine(rhs_indices[1], rhs_inv1),
                    scalarCosine(rhs_indices[2], rhs_inv2), scalarCosine(rhs_indices[3], rhs_inv3)};
        }
        return storeDistanceBlock4(
            lowDimSearchDistance4(samples, num_features, lhs, load_rhs_feature, metric, minkowski_p));
    }

    const float *lhs_ptr  = samples + lhs * num_features;
    const float *rhs0_ptr = samples + rhs_indices[0] * num_features;
    const float *rhs1_ptr = samples + rhs_indices[1] * num_features;
    const float *rhs2_ptr = samples + rhs_indices[2] * num_features;
    const float *rhs3_ptr = samples + rhs_indices[3] * num_features;
    if (metric == ClusteringMetric::Cosine)
    {
        const double lhs_inv_norm = (*inverse_norms)[static_cast<size_t>(lhs)];
        const double rhs_inv0     = (*inverse_norms)[static_cast<size_t>(rhs_indices[0])];
        const double rhs_inv1     = (*inverse_norms)[static_cast<size_t>(rhs_indices[1])];
        const double rhs_inv2     = (*inverse_norms)[static_cast<size_t>(rhs_indices[2])];
        const double rhs_inv3     = (*inverse_norms)[static_cast<size_t>(rhs_indices[3])];
        return highDimCosineDistanceBlock4(lhs_ptr, rhs0_ptr, rhs1_ptr, rhs2_ptr, rhs3_ptr, num_features,
                                           lhs_inv_norm, rhs_inv0, rhs_inv1, rhs_inv2, rhs_inv3);
    }
    return highDimSearchDistanceBlock4(lhs_ptr, rhs0_ptr, rhs1_ptr, rhs2_ptr, rhs3_ptr, num_features, metric,
                                       minkowski_p);
#else
    (void)samples;
    (void)num_features;
    (void)metric;
    (void)minkowski_p;
    (void)inverse_norms;
    (void)lhs;
    (void)rhs_indices;
    return {};
#endif
}

} // namespace irt::ops::detail
