#include "GradientKernel.hpp"

#include <immintrin.h>

namespace irt::vision::matching {
void gradientAvx512(float *dst, const float *x, const float *y, int n, float u, float v, bool local)
{
    int  i = 0;
    auto a = _mm512_set1_ps(u), b = _mm512_set1_ps(v);
    for (; i + 16 <= n; i += 16)
    {
        __m512 dot = _mm512_add_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), a), _mm512_mul_ps(_mm512_loadu_ps(y + i), b));
        if (local)
            dot = _mm512_max_ps(dot, _mm512_sub_ps(_mm512_setzero_ps(), dot));
        _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), dot));
    }
    gradientScalar(dst + i, x + i, y + i, n - i, u, v, local);
}

void nccAvx512(float *dst, const float *cross, const float *sum, const float *sum2, int n, double count, double energy,
               bool absolute)
{
    int  i   = 0;
    auto inv = _mm512_set1_pd(1 / count), e = _mm512_set1_pd(energy), floor = _mm512_set1_pd(count * .01),
         bad = _mm512_set1_pd(-2), one = _mm512_set1_pd(1), negative = _mm512_set1_pd(-1);
    auto load = [](const float *p)
    {
        return _mm512_cvtps_pd(_mm256_loadu_ps(p));
    };
    for (; i + 8 <= n; i += 8)
    {
        auto s        = load(sum + i);
        auto variance = _mm512_sub_pd(load(sum2 + i), _mm512_mul_pd(s, _mm512_mul_pd(s, inv)));
        auto score = _mm512_div_pd(load(cross + i), _mm512_sqrt_pd(_mm512_mul_pd(e, _mm512_max_pd(variance, floor))));
        if (absolute)
            score = _mm512_max_pd(score, _mm512_sub_pd(_mm512_setzero_pd(), score));
        score = _mm512_max_pd(negative, _mm512_min_pd(one, score));
        _mm256_storeu_ps(dst + i, _mm512_cvtpd_ps(_mm512_mask_blend_pd(_mm512_cmp_pd_mask(variance, floor, _CMP_GT_OQ),
                                                                       bad, score)));
    }
    nccScalar(dst + i, cross + i, sum + i, sum2 + i, n - i, count, energy, absolute);
}
} // namespace irt::vision::matching
