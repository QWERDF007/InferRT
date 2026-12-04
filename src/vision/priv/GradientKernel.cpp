#include "GradientKernel.hpp"

#include <opencv2/core/utility.hpp>

#include <algorithm>
#include <cmath>

namespace irt::vision::matching {
void gradientScalar(float *dst, const float *x, const float *y, int n, float u, float v, bool local)
{
    for (int i = 0; i < n; ++i)
    {
        float dot = x[i] * u + y[i] * v;
        dst[i] += local ? std::abs(dot) : dot;
    }
}

Accumulate gradientKernel()
{
    if (cv::checkHardwareSupport(CV_CPU_AVX_512F) && cv::checkHardwareSupport(CV_CPU_AVX_512BW))
        return gradientAvx512;
    if (cv::checkHardwareSupport(CV_CPU_AVX2))
        return gradientAvx2;
    return gradientScalar;
}

void nccScalar(float *dst, const float *cross, const float *sum, const float *sum2, int n, double count, double energy,
               bool absolute)
{
    for (int i = 0; i < n; ++i)
    {
        double v = sum2[i] - double(sum[i]) * sum[i] / count;
        if (v <= count * .01)
        {
            dst[i] = -2;
            continue;
        }
        double score = cross[i] / std::sqrt(energy * v);
        dst[i]       = float(std::clamp(absolute ? std::abs(score) : score, -1., 1.));
    }
}

NormalizeNcc nccKernel()
{
    if (cv::checkHardwareSupport(CV_CPU_AVX_512F) && cv::checkHardwareSupport(CV_CPU_AVX_512BW))
        return nccAvx512;
    if (cv::checkHardwareSupport(CV_CPU_AVX2))
        return nccAvx2;
    return nccScalar;
}
} // namespace irt::vision::matching
