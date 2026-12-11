#include "StageFrame.hpp"

#if defined(INFERRT_PATCH_SIMD_AVX2) && (defined(__x86_64__) || defined(_M_X64))
#    include <immintrin.h>
#endif

namespace irt::features::patch {

int gatherPairsAvx2(uint8_t *dst, const uint8_t *a, const uint8_t *b, const int *xs, int x, int end, int last)
{
#if defined(INFERRT_PATCH_SIMD_AVX2) && (defined(__x86_64__) || defined(_M_X64))
    const __m256i mask = _mm256_set1_epi32(0xffff);
    for (; x + 8 <= end && xs[x + 7] <= last - 3; x += 8)
    {
        auto idx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs + x));
        auto top = _mm256_i32gather_epi32(reinterpret_cast<const int *>(a), idx, 1);
        auto bot = _mm256_i32gather_epi32(reinterpret_cast<const int *>(b), idx, 1);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + x * 4),
                            _mm256_or_si256(_mm256_and_si256(top, mask), _mm256_slli_epi32(bot, 16)));
    }
#else
    (void)dst;
    (void)a;
    (void)b;
    (void)xs;
    (void)end;
    (void)last;
#endif
    return x;
}

} // namespace irt::features::patch
