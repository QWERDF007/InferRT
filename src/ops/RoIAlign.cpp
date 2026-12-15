#include <inferrt/core/Exception.hpp>
#include <inferrt/core/Tensor.hpp>
#include <inferrt/ops/RoIAlign.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace irt::ops {
namespace {

void validateConstructorArgs(int pooled_height, int pooled_width, float spatial_scale)
{
    if (pooled_height <= 0 || pooled_width <= 0)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "RoIAlign output_size must be positive, got %dx%d",
                        pooled_height, pooled_width);
    }
    if (!std::isfinite(spatial_scale))
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "RoIAlign spatial_scale must be finite");
    }
}

void validateInputShape(const int64_t input_shape[4])
{
    if (input_shape == nullptr)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "input_shape must not be null");
    }
    for (int i = 0; i < 4; ++i)
    {
        if (input_shape[i] <= 0)
        {
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "input_shape[%d] must be positive, got %lld", i,
                            static_cast<long long>(input_shape[i]));
        }
    }
}

size_t outputElementCount(int64_t num_rois, int64_t channels, int pooled_height, int pooled_width)
{
    size_t count = irt::checkedInt64ToSize(num_rois, "RoIAlign ROI count");
    count = irt::checkedSizeMul(count, irt::checkedInt64ToSize(channels, "RoIAlign channel count"),
                                "RoIAlign output");
    count = irt::checkedSizeMul(count, static_cast<size_t>(pooled_height), "RoIAlign output");
    count = irt::checkedSizeMul(count, static_cast<size_t>(pooled_width), "RoIAlign output");
    return count;
}

struct YSample
{
    size_t row_low;
    size_t row_high;
    float  hy;
    float  ly;
};

struct XSample
{
    size_t x_low;
    size_t x_high;
    float  hx;
    float  lx;
};

int adaptiveGridSize(float roi_size, int pooled_size)
{
    const double grid = std::ceil(static_cast<double>(roi_size) / static_cast<double>(pooled_size));
    if (!std::isfinite(grid) || grid > static_cast<double>(std::numeric_limits<int>::max()))
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "RoIAlign sampling grid exceeds int range");
    }
    return static_cast<int>(grid);
}

} // namespace

RoIAlign::RoIAlign(int pooled_height, int pooled_width, float spatial_scale, int sampling_ratio, bool aligned)
    : pooled_height_(pooled_height)
    , pooled_width_(pooled_width)
    , spatial_scale_(spatial_scale)
    , sampling_ratio_(sampling_ratio)
    , aligned_(aligned)
{
    validateConstructorArgs(pooled_height_, pooled_width_, spatial_scale_);
}

RoIAlign::RoIAlign(std::pair<int, int> output_size, float spatial_scale, int sampling_ratio, bool aligned)
    : RoIAlign(output_size.first, output_size.second, spatial_scale, sampling_ratio, aligned)
{
}

int RoIAlign::pooledHeight() const noexcept
{
    return pooled_height_;
}

int RoIAlign::pooledWidth() const noexcept
{
    return pooled_width_;
}

float RoIAlign::spatialScale() const noexcept
{
    return spatial_scale_;
}

int RoIAlign::samplingRatio() const noexcept
{
    return sampling_ratio_;
}

bool RoIAlign::aligned() const noexcept
{
    return aligned_;
}

std::pair<int, int> RoIAlign::outputSize() const noexcept
{
    return {pooled_height_, pooled_width_};
}

void RoIAlign::forward(const float *input, const int64_t input_shape[4], const float *rois, int64_t num_rois,
                       float *output) const
{
    validateInputShape(input_shape);
    if (num_rois < 0)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "num_rois must be non-negative, got %lld",
                        static_cast<long long>(num_rois));
    }

    const int64_t batches  = input_shape[0];
    const int64_t channels = input_shape[1];
    const int64_t height   = input_shape[2];
    const int64_t width    = input_shape[3];

    const size_t output_count = outputElementCount(num_rois, channels, pooled_height_, pooled_width_);
    if (output_count > 0 && input == nullptr)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "input must not be null");
    }
    if (num_rois > 0 && rois == nullptr)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "rois must not be null");
    }
    if (output_count > 0 && output == nullptr)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "output must not be null");
    }
    if (output_count == 0)
    {
        return;
    }

    const size_t height_sz = irt::checkedInt64ToSize(height, "RoIAlign height");
    const size_t width_sz  = irt::checkedInt64ToSize(width, "RoIAlign width");
    const size_t spatial   = irt::checkedSizeMul(height_sz, width_sz, "RoIAlign input plane");
    const size_t channels_sz = irt::checkedInt64ToSize(channels, "RoIAlign channels");
    const size_t batch_stride = irt::checkedSizeMul(channels_sz, spatial, "RoIAlign input batch offset");
    (void)irt::checkedSizeMul(irt::checkedInt64ToSize(batches, "RoIAlign batches"), batch_stride,
                              "RoIAlign input buffer");
    (void)irt::checkedSizeMul(irt::checkedInt64ToSize(num_rois, "RoIAlign ROI count"), 5U, "RoIAlign ROI buffer");
    const size_t pooled_plane = irt::checkedSizeMul(static_cast<size_t>(pooled_height_),
                                                    static_cast<size_t>(pooled_width_), "RoIAlign pooled plane");

    const bool  exact_sampling = sampling_ratio_ > 0;
    const float offset         = aligned_ ? 0.5f : 0.0f;

    std::vector<YSample> y_samples;
    std::vector<XSample> x_samples;

    for (int64_t roi_index = 0; roi_index < num_rois; ++roi_index)
    {
        const float *roi = rois + static_cast<size_t>(roi_index) * 5U;
        for (int i = 0; i < 5; ++i)
        {
            if (!std::isfinite(roi[i]))
            {
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "rois[%lld, %d] must be finite",
                                static_cast<long long>(roi_index), i);
            }
        }

        const int64_t roi_batch_ind = static_cast<int64_t>(roi[0]);
        if (roi_batch_ind < 0 || roi_batch_ind >= batches)
        {
            throw Exception(Status::ERROR_INVALID_ARGUMENT,
                            "ROI batch index out of range: roi=%lld batch=%lld valid=[0,%lld)",
                            static_cast<long long>(roi_index), static_cast<long long>(roi_batch_ind),
                            static_cast<long long>(batches));
        }

        const float roi_start_w = roi[1] * spatial_scale_ - offset;
        const float roi_start_h = roi[2] * spatial_scale_ - offset;
        const float roi_end_w   = roi[3] * spatial_scale_ - offset;
        const float roi_end_h   = roi[4] * spatial_scale_ - offset;

        float roi_width  = roi_end_w - roi_start_w;
        float roi_height = roi_end_h - roi_start_h;
        if (!aligned_)
        {
            roi_width  = std::max(roi_width, 1.0f);
            roi_height = std::max(roi_height, 1.0f);
        }

        const float bin_size_h = roi_height / static_cast<float>(pooled_height_);
        const float bin_size_w = roi_width / static_cast<float>(pooled_width_);

        const int grid_h = exact_sampling ? sampling_ratio_ : adaptiveGridSize(roi_height, pooled_height_);
        const int grid_w = exact_sampling ? sampling_ratio_ : adaptiveGridSize(roi_width, pooled_width_);
        const size_t grid_count = irt::checkedSizeProduct({static_cast<size_t>(std::max(grid_h, 0)),
                                                           static_cast<size_t>(std::max(grid_w, 0))},
                                                          "RoIAlign sampling grid");
        const size_t count     = std::max(grid_count, static_cast<size_t>(1));
        const float  inv_count = 1.0f / static_cast<float>(count);

        const int loop_grid_h = std::max(grid_h, 0);
        const int loop_grid_w = std::max(grid_w, 0);

        float *const roi_out_base = output + static_cast<size_t>(roi_index) * channels_sz * pooled_plane;
        if (loop_grid_h == 0 || loop_grid_w == 0)
        {
            std::fill_n(roi_out_base, channels_sz * pooled_plane, 0.0f);
            continue;
        }

        y_samples.resize(static_cast<size_t>(pooled_height_) * static_cast<size_t>(loop_grid_h));
        x_samples.resize(static_cast<size_t>(pooled_width_) * static_cast<size_t>(loop_grid_w));

        const float bin_step_h = bin_size_h / static_cast<float>(grid_h);
        const float bin_step_w = bin_size_w / static_cast<float>(grid_w);

        for (int ph = 0; ph < pooled_height_; ++ph)
        {
            const float ph_base = roi_start_h + static_cast<float>(ph) * bin_size_h;
            for (int iy = 0; iy < loop_grid_h; ++iy)
            {
                const float y_raw = std::max(ph_base + (static_cast<float>(iy) + 0.5f) * bin_step_h, 0.0f);
                size_t      y_low{};
                size_t      y_high{};
                float       ly{};
                if (y_raw >= static_cast<float>(height - 1))
                {
                    y_low  = height_sz - 1U;
                    y_high = height_sz - 1U;
                    ly     = y_raw - static_cast<float>(height - 1);
                }
                else
                {
                    const auto yi = static_cast<size_t>(y_raw);
                    y_low         = yi;
                    y_high        = yi + 1U;
                    ly            = y_raw - static_cast<float>(yi);
                }
                y_samples[static_cast<size_t>(ph) * static_cast<size_t>(loop_grid_h) + static_cast<size_t>(iy)]
                    = YSample{y_low * width_sz, y_high * width_sz, 1.0f - ly, ly};
            }
        }

        for (int pw = 0; pw < pooled_width_; ++pw)
        {
            const float pw_base = roi_start_w + static_cast<float>(pw) * bin_size_w;
            for (int ix = 0; ix < loop_grid_w; ++ix)
            {
                const float x_raw = std::max(pw_base + (static_cast<float>(ix) + 0.5f) * bin_step_w, 0.0f);
                size_t      x_low{};
                size_t      x_high{};
                float       lx{};
                if (x_raw >= static_cast<float>(width - 1))
                {
                    x_low  = width_sz - 1U;
                    x_high = width_sz - 1U;
                    lx     = x_raw - static_cast<float>(width - 1);
                }
                else
                {
                    const auto xi = static_cast<size_t>(x_raw);
                    x_low         = xi;
                    x_high        = xi + 1U;
                    lx            = x_raw - static_cast<float>(xi);
                }
                x_samples[static_cast<size_t>(pw) * static_cast<size_t>(loop_grid_w) + static_cast<size_t>(ix)]
                    = XSample{x_low, x_high, 1.0f - lx, lx};
            }
        }

        const float *const batch_ptr = input + static_cast<size_t>(roi_batch_ind) * batch_stride;
        for (size_t channel = 0; channel < channels_sz; ++channel)
        {
            const float *const channel_ptr = batch_ptr + channel * spatial;
            float             *out_ptr     = roi_out_base + channel * pooled_plane;
            for (int ph = 0; ph < pooled_height_; ++ph)
            {
                const YSample *const y_bin = y_samples.data() + static_cast<size_t>(ph) * static_cast<size_t>(loop_grid_h);
                for (int pw = 0; pw < pooled_width_; ++pw)
                {
                    const XSample *const x_bin
                        = x_samples.data() + static_cast<size_t>(pw) * static_cast<size_t>(loop_grid_w);
                    float sum = 0.0f;
                    for (int iy = 0; iy < loop_grid_h; ++iy)
                    {
                        const YSample ys     = y_bin[iy];
                        const float  *row_lo = channel_ptr + ys.row_low;
                        const float  *row_hi = channel_ptr + ys.row_high;
                        for (int ix = 0; ix < loop_grid_w; ++ix)
                        {
                            const XSample xs = x_bin[ix];
                            const float   v1 = row_lo[xs.x_low];
                            const float   v2 = row_lo[xs.x_high];
                            const float   v3 = row_hi[xs.x_low];
                            const float   v4 = row_hi[xs.x_high];
                            sum += ys.hy * xs.hx * v1 + ys.hy * xs.lx * v2 + ys.ly * xs.hx * v3 + ys.ly * xs.lx * v4;
                        }
                    }
                    *out_ptr++ = sum * inv_count;
                }
            }
        }
    }
}

std::vector<float> RoIAlign::forward(const float *input, const int64_t input_shape[4], const float *rois,
                                     int64_t num_rois) const
{
    validateInputShape(input_shape);
    if (num_rois < 0)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "num_rois must be non-negative, got %lld",
                        static_cast<long long>(num_rois));
    }
    const size_t       count = outputElementCount(num_rois, input_shape[1], pooled_height_, pooled_width_);
    std::vector<float> output(count);
    forward(input, input_shape, rois, num_rois, output.data());
    return output;
}

} // namespace irt::ops
