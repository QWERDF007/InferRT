#include <gtest/gtest.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/ops/RoIAlign.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

void expectNearVector(const std::vector<float> &actual, const std::vector<float> &expected, float atol = 1e-5f)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < actual.size(); ++i)
    {
        EXPECT_NEAR(actual[i], expected[i], atol) << "index=" << i;
    }
}

std::vector<float> referenceRoIAlign(const std::vector<float> &input, const std::array<int64_t, 4> &shape,
                                     const std::vector<float> &rois, int pooled_h, int pooled_w, float spatial_scale,
                                     int sampling_ratio, bool aligned)
{
    const int64_t C = shape[1];
    const int64_t H = shape[2];
    const int64_t W = shape[3];
    const int64_t num_rois = static_cast<int64_t>(rois.size() / 5);
    std::vector<float> out(static_cast<size_t>(num_rois * C * pooled_h * pooled_w), 0.0f);
    const float offset = aligned ? 0.5f : 0.0f;

    auto sample = [&](int64_t b, int64_t c, float y, float x) -> float
    {
        y = std::max(y, 0.0f);
        x = std::max(x, 0.0f);
        int64_t y_lo = static_cast<int64_t>(y);
        int64_t x_lo = static_cast<int64_t>(x);
        int64_t y_hi = (y_lo >= H - 1) ? H - 1 : y_lo + 1;
        int64_t x_hi = (x_lo >= W - 1) ? W - 1 : x_lo + 1;
        y_lo = std::min(y_lo, H - 1);
        x_lo = std::min(x_lo, W - 1);
        const float ly = y - static_cast<float>(y_lo);
        const float lx = x - static_cast<float>(x_lo);
        const float hy = 1.0f - ly;
        const float hx = 1.0f - lx;
        const size_t base = static_cast<size_t>((b * C + c) * H * W);
        return hy * hx * input[base + static_cast<size_t>(y_lo * W + x_lo)]
             + hy * lx * input[base + static_cast<size_t>(y_lo * W + x_hi)]
             + ly * hx * input[base + static_cast<size_t>(y_hi * W + x_lo)]
             + ly * lx * input[base + static_cast<size_t>(y_hi * W + x_hi)];
    };

    for (int64_t r = 0; r < num_rois; ++r)
    {
        const float *roi = rois.data() + r * 5;
        const int64_t b = static_cast<int64_t>(roi[0]);
        const float sw = roi[1] * spatial_scale - offset;
        const float sh = roi[2] * spatial_scale - offset;
        const float ew = roi[3] * spatial_scale - offset;
        const float eh = roi[4] * spatial_scale - offset;
        float rw = ew - sw;
        float rh = eh - sh;
        if (!aligned)
        {
            rw = std::max(rw, 1.0f);
            rh = std::max(rh, 1.0f);
        }
        const float bh = rh / static_cast<float>(pooled_h);
        const float bw = rw / static_cast<float>(pooled_w);
        const int gh = sampling_ratio > 0 ? sampling_ratio : static_cast<int>(std::ceil(rh / pooled_h));
        const int gw = sampling_ratio > 0 ? sampling_ratio : static_cast<int>(std::ceil(rw / pooled_w));
        const int lgh = std::max(gh, 0);
        const int lgw = std::max(gw, 0);
        const float count = static_cast<float>(std::max(lgh * lgw, 1));
        for (int64_t c = 0; c < C; ++c)
        {
            for (int ph = 0; ph < pooled_h; ++ph)
            {
                for (int pw = 0; pw < pooled_w; ++pw)
                {
                    float sum = 0.0f;
                    for (int iy = 0; iy < lgh; ++iy)
                    {
                        const float y = sh + ph * bh + (iy + 0.5f) * bh / gh;
                        for (int ix = 0; ix < lgw; ++ix)
                        {
                            const float x = sw + pw * bw + (ix + 0.5f) * bw / gw;
                            sum += sample(b, c, y, x);
                        }
                    }
                    out[static_cast<size_t>(((r * C + c) * pooled_h + ph) * pooled_w + pw)] = sum / count;
                }
            }
        }
    }
    return out;
}

} // namespace

TEST(RoIAlignTest, MatchesTorchvisionLegacySamplingRatioOne)
{
    const std::array<int64_t, 4> shape{1, 1, 4, 4};
    const std::vector<float>     input{
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    };
    const std::vector<float> rois{0.0f, 0.0f, 0.0f, 3.0f, 3.0f};

    const irt::ops::RoIAlign roi_align(2, 2, 1.0f, 1, false);
    const auto               output = roi_align.forward(input.data(), shape.data(), rois.data(), 1);

    expectNearVector(output, {3.75f, 5.25f, 9.75f, 11.25f});
}

TEST(RoIAlignTest, MatchesTorchvisionAlignedSamplingRatioTwo)
{
    const std::array<int64_t, 4> shape{1, 1, 4, 4};
    const std::vector<float>     input{
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    };
    const std::vector<float> rois{0.0f, 0.5f, 0.5f, 2.5f, 2.5f};

    const irt::ops::RoIAlign roi_align({2, 2}, 1.0f, 2, true);
    const auto               output = roi_align.forward(input.data(), shape.data(), rois.data(), 1);

    expectNearVector(output, {2.5f, 3.5f, 6.5f, 7.5f});
}

TEST(RoIAlignTest, SupportsAdaptiveSampling)
{
    const std::array<int64_t, 4> shape{1, 1, 4, 4};
    const std::vector<float>     input{
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    };
    const std::vector<float> rois{0.0f, 0.0f, 0.0f, 3.0f, 3.0f};

    const irt::ops::RoIAlign roi_align(2, 2, 1.0f, -1, false);
    const auto               output = roi_align.forward(input.data(), shape.data(), rois.data(), 1);

    expectNearVector(output, {3.75f, 5.25f, 9.75f, 11.25f});
}

TEST(RoIAlignTest, SupportsMultipleBatchesAndChannels)
{
    const std::array<int64_t, 4> shape{2, 2, 2, 2};
    const std::vector<float>     input{
        1.0f, 2.0f, 3.0f, 4.0f, 10.0f, 20.0f, 30.0f, 40.0f, 5.0f, 6.0f, 7.0f, 8.0f, 50.0f, 60.0f, 70.0f, 80.0f,
    };
    const std::vector<float> rois{
        0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f,
    };

    const irt::ops::RoIAlign roi_align(1, 1, 1.0f, 1, false);
    const auto               output = roi_align.forward(input.data(), shape.data(), rois.data(), 2);

    expectNearVector(output, {2.5f, 25.0f, 6.5f, 65.0f});
}

TEST(RoIAlignTest, RejectsInvalidArguments)
{
    EXPECT_THROW((irt::ops::RoIAlign(0, 2, 1.0f, 1, false)), irt::Exception);

    const irt::ops::RoIAlign     roi_align(2, 2, 1.0f, 1, false);
    const std::array<int64_t, 4> shape{1, 1, 2, 2};
    const std::vector<float>     input{1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float>     rois{1.0f, 0.0f, 0.0f, 1.0f, 1.0f};
    std::vector<float>           output(4);

    EXPECT_THROW(roi_align.forward(input.data(), shape.data(), rois.data(), 1, output.data()), irt::Exception);
    EXPECT_THROW((void)roi_align.forward(input.data(), shape.data(), rois.data(), -1), irt::Exception);

    const std::vector<float> nan_rois{0.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f, 1.0f, 1.0f};
    EXPECT_THROW(roi_align.forward(input.data(), shape.data(), nan_rois.data(), 1, output.data()), irt::Exception);
}

TEST(RoIAlignTest, MatchesNaiveReferenceMultiChannelAndAdaptive)
{
    const std::array<int64_t, 4> shape{2, 32, 16, 16};
    std::vector<float>           input(static_cast<size_t>(2 * 32 * 16 * 16));
    for (size_t i = 0; i < input.size(); ++i)
    {
        input[i] = std::sin(static_cast<float>(i) * 0.017f) * 3.5f;
    }
    const std::vector<float> rois{
        0.0f, 1.2f, 2.3f, 11.4f, 13.7f,
        1.0f, 0.0f, 0.5f, 15.5f, 14.5f,
        0.0f, -1.0f, 4.0f, 7.0f, 12.0f,
    };

    for (bool aligned : {false, true})
    {
        for (int sampling_ratio : {2, -1})
        {
            const irt::ops::RoIAlign op(5, 4, 0.5f, sampling_ratio, aligned);
            const auto               actual = op.forward(input.data(), shape.data(), rois.data(), 3);
            const auto               expected = referenceRoIAlign(input, shape, rois, 5, 4, 0.5f, sampling_ratio, aligned);
            expectNearVector(actual, expected, 1e-6f);
        }
    }
}

TEST(RoIAlignTest, InvertedAlignedRoiProducesFiniteZeros)
{
    const std::array<int64_t, 4> shape{1, 4, 8, 8};
    const std::vector<float>     input(static_cast<size_t>(1 * 4 * 8 * 8), 7.0f);
    const std::vector<float>     rois{0.0f, 5.0f, 2.0f, 1.0f, 6.0f};
    const irt::ops::RoIAlign     op(3, 3, 1.0f, -1, true);
    const auto                   out = op.forward(input.data(), shape.data(), rois.data(), 1);
    ASSERT_EQ(out.size(), 36U);
    for (float v : out)
    {
        EXPECT_TRUE(std::isfinite(v));
        EXPECT_FLOAT_EQ(v, 0.0f);
    }
}
