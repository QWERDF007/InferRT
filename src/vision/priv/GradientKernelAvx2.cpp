#include "GradientKernel.hpp"

#include <immintrin.h>

namespace irt::vision::matching {
void gradientAvx2(float *dst, const float *x, const float *y, int n, float u, float v, bool local)
{
    int  i = 0;
    auto a = _mm256_set1_ps(u), b = _mm256_set1_ps(v);
    for (; i + 8 <= n; i += 8)
    {
        __m256 dot = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), a), _mm256_mul_ps(_mm256_loadu_ps(y + i), b));
        if (local)
            dot = _mm256_max_ps(dot, _mm256_sub_ps(_mm256_setzero_ps(), dot));
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), dot));
    }
    gradientScalar(dst + i, x + i, y + i, n - i, u, v, local);
}

void nccAvx2(float *dst, const float *cross, const float *sum, const float *sum2, int n, double count, double energy,
             bool absolute)
{
    int  i   = 0;
    auto inv = _mm256_set1_pd(1 / count), e = _mm256_set1_pd(energy), floor = _mm256_set1_pd(count * .01),
         bad = _mm256_set1_pd(-2), one = _mm256_set1_pd(1), negative = _mm256_set1_pd(-1);
    auto load = [](const float *p)
    {
        return _mm256_cvtps_pd(_mm_loadu_ps(p));
    };
    for (; i + 4 <= n; i += 4)
    {
        auto s        = load(sum + i);
        auto variance = _mm256_sub_pd(load(sum2 + i), _mm256_mul_pd(s, _mm256_mul_pd(s, inv)));
        auto score = _mm256_div_pd(load(cross + i), _mm256_sqrt_pd(_mm256_mul_pd(e, _mm256_max_pd(variance, floor))));
        if (absolute)
            score = _mm256_max_pd(score, _mm256_sub_pd(_mm256_setzero_pd(), score));
        score = _mm256_max_pd(negative, _mm256_min_pd(one, score));
        _mm_storeu_ps(dst + i,
                      _mm256_cvtpd_ps(_mm256_blendv_pd(bad, score, _mm256_cmp_pd(variance, floor, _CMP_GT_OQ))));
    }
    nccScalar(dst + i, cross + i, sum + i, sum2 + i, n - i, count, energy, absolute);
}
} // namespace irt::vision::matching
