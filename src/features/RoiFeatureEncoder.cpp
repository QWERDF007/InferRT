#include "FeatureImage.hpp"
#include "priv/ImageFeatureExtractor.hpp"
#include "priv/RoiEmbeddingCore.hpp"

#include <CudaDeviceScope.hpp>
#include <inferrt/core/Exception.hpp>
#include <inferrt/features/RoiFeatureEncoder.hpp>
#include <inferrt/util/FileManifest.hpp>
#if INFERRT_BUILD_TENSORRT
#    include <inferrt/model/ModelFactory.hpp>
#endif
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <fstream>
#include <locale>
#include <map>
#include <numeric>
#include <ranges>
#include <sstream>
#include <utility>

namespace irt::features {
using irt::model::internal::CudaDeviceScope;

namespace {
embedding::Shape shapeOf(const RoiFeatureBox &box, const std::vector<RoiFeaturePoint> &polygon)
{
    embedding::Shape s{
        {box.x1, box.y1, box.x2, box.y2},
        {}
    };
    s.polygon.reserve(polygon.size());
    for (auto p : polygon) s.polygon.push_back({p.x, p.y});
    return s;
}

cv::Mat decodeImage(const std::filesystem::path &path, std::string_view checksum)
{
    cv::Mat image = internal::decodeFile(path, cv::IMREAD_COLOR, checksum);
    if (image.empty())
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Cannot decode ROI image");
    return image;
}

int interpolation(irt::Interpolation value)
{
    switch (value)
    {
    case irt::Interpolation::Nearest:
        return cv::INTER_NEAREST;
    case irt::Interpolation::Cubic:
        return cv::INTER_CUBIC;
    case irt::Interpolation::Area:
        return cv::INTER_AREA;
    default:
        return cv::INTER_LINEAR;
    }
}

void appendRaster(const cv::Mat &image, const embedding::View &v, const std::vector<float> &mask,
                  const irt::PreprocessSpec &pre, float background_keep, std::vector<float> &input)
{
    cv::Mat resized;
    cv::resize(image(cv::Rect(v.x, v.y, v.width, v.height)), resized, cv::Size(v.resized_width, v.resized_height), 0, 0,
               interpolation(pre.interpolation));
    size_t plane = size_t(v.output_width) * v.output_height, begin = input.size();
    input.resize(begin + 3 * plane, 0.f); // zero after normalization = channel mean before normalization
    for (int y = 0; y < v.resized_height; ++y)
    {
        const auto *row = resized.ptr<cv::Vec3b>(y);
        for (int x = 0; x < v.resized_width; ++x)
        {
            size_t dst   = size_t(y + v.top) * v.output_width + x + v.left;
            float  alpha = background_keep + (1 - background_keep) * mask[dst];
            for (int c = 0; c < 3; ++c)
            {
                int src = pre.dst_color == irt::ColorFormat::RGB ? 2 - c : c;
                // Blending with the model mean in raw space is alpha * normalized value.
                input[begin + size_t(c) * plane + dst]
                    = alpha * (float(row[x][src]) * pre.scale - pre.mean[c]) / pre.stddev[c];
            }
        }
    }
}
} // namespace

class RoiFeatureEncoder::Impl
{
public:
    Impl(const RoiFeatureConfig &config, const std::filesystem::path &weights)
        : config_(config)
    {
        embedding::require(config_.norm == FeatureNorm::L2, "Semantic ROI features require L2 norm");
        embedding::require(
            std::isfinite(config_.background_keep) && config_.background_keep >= 0 && config_.background_keep <= 1,
            "background_keep must be in [0,1]");
        embedding::require(
            std::isfinite(config_.spatial_weight) && config_.spatial_weight >= 0 && config_.spatial_weight < 1,
            "spatial_weight must be in [0,1)");
        embedding::require(
            std::isfinite(config_.detail_weight) && config_.detail_weight >= 0 && config_.detail_weight < 1,
            "detail_weight must be in [0,1)");
        embedding::require(
            config_.max_detail_views == 0 || config_.max_detail_views == 2 || config_.max_detail_views == 3,
            "max_detail_views must be 0, 2 or 3");
        embedding::require(config_.feature_name == "x_norm_patchtokens",
                           "Semantic mode requires DINO patch tokens only");
        embedding::require(config_.crop_margin >= 0 && config_.crop_margin <= .5, "Crop margin must be in [0, .5]");
        CudaDeviceScope scope(device());
        stats_.available                     = true;
        FeatureExtractionConfig base         = config_;
#if INFERRT_BUILD_TENSORRT
        const int               default_edge = config_.patch_size == 14 ? 518 : 512;
        if (base.preprocess.input_width == 0 && base.preprocess.input_height == 0 && model::isModelWeightsFile(weights))
        {
            base.preprocess.input_width  = default_edge;
            base.preprocess.input_height = default_edge;
        }
#endif
        const auto digest = util::fileChecksum(weights);
        image_            = std::make_unique<priv::ImageFeatureExtractor>(std::move(base), weights, true);
        if (digest != util::fileChecksum(weights))
            throw Exception(Status::INVALID_OPERATION, "Weights changed during ROI feature encoder construction");
        w_        = image_->inputWidth();
        h_        = image_->inputHeight();
        const auto &dims = image_->featureTensorShape();
        embedding::require(config_.patch_size > 0 && w_ % config_.patch_size == 0 && h_ % config_.patch_size == 0,
                           "Model input must be divisible by DINO patch_size");
        gh_ = h_ / config_.patch_size;
        gw_ = w_ / config_.patch_size;
        embedding::require(dims.rank() == 3 && dims[1] == gh_ * gw_ && dims[2] > 0,
                           "Expected B x (H/patch * W/patch) x D; exclude CLS/register tokens");
        d_              = int(dims[2]);
        const auto &pre = image_->preprocessSpec();
        embedding::require(pre.input_channels == 3
                               && (pre.dst_color == irt::ColorFormat::RGB || pre.dst_color == irt::ColorFormat::BGR),
                           "Semantic crop path requires three-channel RGB or BGR model input");

#if INFERRT_BUILD_TENSORRT
        const bool is_native_weights = model::isModelWeightsFile(weights);
#else
        const bool is_native_weights = false;
#endif
        const auto plan             = image_->executionPlan();
        const auto input_ports      = plan->inputs();
        summary_.model_name         = image_->modelName();
        summary_.runtime            = image_->runtime().toString();
        summary_.device             = model::modelRuntimeDeviceString(image_->runtime());
        summary_.requested_precision = model::modelPrecisionName(config_.model_precision);
        summary_.verified_precision = model::resolveVerifiedComputePrecision(
            image_->runtime().backend(), is_native_weights, config_.model_precision);
        summary_.preprocess_backend = preprocessBackendName(config_.preprocess_backend);
        summary_.input_memory =
            (!input_ports.empty() && input_ports.front().desc.memory_kind == MemoryKind::DEVICE) ? "device" : "host";
        summary_.input_width     = w_;
        summary_.input_height    = h_;
        summary_.max_batch       = checkedSizeToInt(maxBatchSize(), "ROI feature encoder max batch");
        summary_.cache_identity  = digest.substr(0, 12);
        summary_.workspace_bytes = plan->capabilities().session_device_memory_bytes;
    }

    ~Impl()
    {
        CudaDeviceScope scope(device(), CudaDeviceScope::Cleanup{});
        image_.reset();
    }

    int featureDim() const
    {
        return d_ * (config_.spatial_weight > 0 ? 5 : 1);
    }

    RoiFeatureWorkStats workStats() const noexcept
    {
        return stats_;
    }

    size_t maxBatchSize() const noexcept
    {
        return image_->maxBatchSize();
    }

    const ExecutionSummary &executionSummary() const noexcept
    {
        return summary_;
    }

    std::vector<float> extract(const RoiFeatureItem &item)
    {
        return extractItems({item});
    }

    std::vector<float> extractBatch(const std::vector<RoiFeatureItem> &items, size_t begin, size_t count)
    {
        embedding::require(begin <= items.size() && count <= items.size() - begin, "Invalid ROI batch range");
        return extractItems(std::vector<RoiFeatureItem>(items.begin() + begin, items.begin() + begin + count));
    }

    std::vector<float> extractItems(const std::vector<RoiFeatureItem> &items)
    {
        return extractAll(items, {}, {});
    }

    std::vector<float> extractAll(const std::vector<RoiFeatureItem>                         &items,
                                  const std::function<void(size_t, size_t, size_t, size_t)> &progress,
                   std::span<const std::string> checksums)
    {
        const size_t       dim = size_t(featureDim());
        std::vector<float> result(irt::checkedSizeMul(items.size(), dim, "ROI output elements"));
        extractTo(
            items, [&](const std::vector<size_t> &rows, const std::vector<float> &values)
            { embedding::scatterRows(rows, values, dim, result.data(), items.size()); }, progress, checksums);
        return result;
    }

    void extractTo(const std::vector<RoiFeatureItem> &items, const RoiFeatureEncoder::BatchConsumer &consume,
                   const std::function<void(size_t, size_t, size_t, size_t)> &progress,
                   std::span<const std::string> checksums)
    {
        if (!checksums.empty() && checksums.size() != items.size())
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected one checksum per ROI");
        std::map<std::filesystem::path, std::vector<size_t>> groups;
        for (size_t i = 0; i < items.size(); ++i) groups[items[i].image_path].push_back(i);
        encode(
            [&](auto submit)
            {
                for (const auto &[path, rows] : groups)
                {
                    std::string_view expected;
                    if (!checksums.empty())
                    {
                        expected = checksums[rows.front()];
                        for (size_t row : rows)
                            if (expected.empty() || expected != checksums[row])
                                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Inconsistent ROI image identity");
                    }
                    const auto image = decodeImage(path, expected);
                    ++stats_.decoded_images;
                    submit(image, rows, [&](size_t i) { return shapeOf(items[i].roi, items[i].polygon); }, nullptr);
                }
            },
            consume, progress);
    }

    std::string explain() const
    {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << image_->modelName() << " / " << image_->runtime().toString()
            << " / preprocess=" << preprocessBackendName(config_.preprocess_backend)
            << " / input=" << w_ << 'x' << h_ << " max_batch=" << maxBatchSize()
            << " / " << image_->featureName() << " grid=" << gw_ << 'x' << gh_ << " channels=" << d_
            << " / max_detail_views=" << config_.max_detail_views << " spatial_weight=" << config_.spatial_weight
            << " / L2 dimension=" << featureDim();
        return out.str();
    }

    std::vector<RoiFrameFeatures> extractFrames(std::span<const RoiFrame> frames, RoiEncodingTrace *trace = nullptr)
    {
        std::vector<RoiFrameFeatures> results(frames.size());
        for (size_t f = 0; f < frames.size(); ++f)
        {
            const auto &image = frames[f].image;
            if (image.empty() || image.dims != 2 || image.type() != CV_8UC3)
                throw std::invalid_argument("frame " + std::to_string(f) + ": expected a nonempty BGR uint8 image");
        }
        encode(
            [&](auto submit)
            {
                for (size_t f = 0; f < frames.size(); ++f)
                {
                    const auto &frame = frames[f];
                    submit(
                        frame.image, std::views::iota(size_t{0}, frame.regions.size()),
                        [&](size_t i) { return shapeOf(frame.regions[i].box, frame.regions[i].polygon); }, &results[f], f);
                }
            },
            {}, {}, trace);
        return results;
    }

private:
    struct Job
    {
        embedding::View    view;
        std::vector<float> mask, weights;
        double             area;
    };

    std::vector<Job> plan(const embedding::Shape &shape, cv::Size size) const
    {
        auto             views = embedding::planViews(shape, size.width, size.height, w_, h_, config_.patch_size,
                                                      config_.crop_margin, config_.max_detail_views);
        std::vector<Job> jobs;
        for (const auto &view : views)
        {
            auto         mask    = embedding::rasterMask(shape, view);
            auto         weights = embedding::patchWeights(mask, w_, h_, config_.patch_size);
            const double mass    = std::accumulate(weights.begin(), weights.end(), 0.);
            if (mass <= 1e-8)
            {
                embedding::require(!jobs.empty(), "ROI has no rasterized support inside the image");
                continue;
            }
            const double area = mass * config_.patch_size * config_.patch_size / (view.sx * view.sy);
            jobs.push_back({view, std::move(mask), std::move(weights), area});
        }
        return jobs;
    }

    struct Pending
    {
        RoiFrameFeatures  *frame;
        size_t             roi;
        bool               last;
        double             area;
        std::vector<float> weights;
    };

    // A region's views are consecutive, even when they straddle two forwards.
    struct Fusion
    {
        std::vector<std::vector<float>> descriptors;
        std::vector<double>             areas;

        void clear()
        {
            descriptors.clear();
            areas.clear();
        }
    };

    void collect(const Pending &job, const float *tokens, Fusion &fusion, RoiFrameFeatures &ready) const
    {
        auto &out = job.frame ? *job.frame : ready;
        if (out.errors.contains(job.roi))
            return;
        try
        {
            fusion.descriptors.push_back(embedding::pool(tokens, gh_, gw_, d_, job.weights, config_.spatial_weight));
            fusion.areas.push_back(job.area);
            if (!job.last)
                return;
            auto descriptor = embedding::fuse(fusion.descriptors, fusion.areas, config_.detail_weight);
            out.indices.push_back(job.roi);
            out.features.insert(out.features.end(), descriptor.begin(), descriptor.end());
        }
        catch (const std::invalid_argument &e)
        {
            if (!job.frame)
                throw;
            out.errors.emplace(job.roi, e.what());
        }
        fusion.clear();
    }

    // File groups supply original row numbers. Frames supply local row numbers and a stable result address.
    template<class Visit>
    void encode(Visit visit, const BatchConsumer &consume,
                const std::function<void(size_t, size_t, size_t, size_t)> &progress, RoiEncodingTrace *trace = nullptr)
    {
        CudaDeviceScope scope(device());

        std::vector<Pending> pending;
        std::vector<float>   input;
        const bool           gpu = config_.preprocess_backend == PreprocessBackend::CUDA;

        Fusion fusion;
        size_t processed = 0, batch_index = 0;
        auto   flush = [&]
        {
            if (pending.empty())
                return;
            auto tensor =
#if INFERRT_BUILD_TENSORRT
                gpu ? image_->extractDeviceBatch(pending.size()) :
#endif
                image_->extractPreparedTensorBatch(input, pending.size());
            ++stats_.forward_batches;
            stats_.encoded_views += pending.size();
            input.clear();
            embedding::require(tensor.dims.rank() == 3 && tensor.dims[0] == int64_t(pending.size())
                                   && tensor.dims[1] == gh_ * gw_ && tensor.dims[2] == d_,
                               "Runtime patch tensor shape changed");
            RoiFrameFeatures ready;
            const size_t     stride = size_t(gh_) * gw_ * d_;
            for (size_t i = 0; i < pending.size(); ++i)
                collect(pending[i], tensor.data.data() + i * stride, fusion, ready);
            if (!ready.indices.empty())
            {
                consume(ready.indices, ready.features);
                processed += ready.indices.size();
                if (progress)
                    progress(batch_index++, ready.indices.front(), ready.indices.size(), processed);
            }
            pending.clear();
        };
        visit(
            [&](const cv::Mat &image, const auto &rows, auto shapeAt, RoiFrameFeatures *frame, size_t frame_index = 0)
            {
#if INFERRT_BUILD_TENSORRT
                bool uploaded = false;
#endif
                for (size_t index : rows)
                {
                    std::vector<Job> jobs;
                    try
                    {
                        jobs = plan(shapeAt(index), image.size());
                    }
                    catch (const std::invalid_argument &e)
                    {
                        if (!frame)
                            throw;
                        frame->errors.emplace(index, e.what());
                        continue;
                    }
                    if (!gpu && input.capacity() == 0)
                        input.reserve(irt::checkedSizeMul(maxBatchSize(), size_t(3) * w_ * h_, "ROI input elements"));
#if INFERRT_BUILD_TENSORRT
                    if (gpu && !uploaded)
                    {
                        image_->uploadSource(image);
                        if (trace)
                            trace->uploaded_frames.push_back(frame_index);
                        uploaded = true;
                    }
#endif
                    for (size_t j = 0; j < jobs.size(); ++j)
                    {
                        auto       &job = jobs[j];
                        const auto &v   = job.view;
#if INFERRT_BUILD_TENSORRT
                        if (gpu)
                            image_->renderDeviceView({v.x, v.y, v.width, v.height},
                                                     {v.left, v.top, v.resized_width, v.resized_height}, job.mask,
                                                     config_.background_keep, pending.size());
                        else
#endif
                            appendRaster(image, v, job.mask, image_->preprocessSpec(), config_.background_keep, input);
                        if (trace)
                        {
                            if (pending.empty())
                                trace->batches.emplace_back();
                            trace->batches.back().push_back({frame_index, index, j, {v.x, v.y, v.width, v.height},
                                                             {v.left, v.top, v.resized_width, v.resized_height}});
                        }
                        pending.push_back({frame, index, j + 1 == jobs.size(), job.area, std::move(job.weights)});
                        if (pending.size() == maxBatchSize())
                            flush();
                    }
                }
            });
        flush();
    }

    int device() const
    {
        return config_.model_runtime.isGpu() || config_.preprocess_backend == PreprocessBackend::CUDA
                 ? config_.model_runtime.deviceId()
                 : -1;
    }

    RoiFeatureConfig                             config_;
    RoiFeatureWorkStats                          stats_;
    ExecutionSummary                             summary_;
    std::unique_ptr<priv::ImageFeatureExtractor> image_;
    int                                          w_{}, h_{}, gh_{}, gw_{}, d_{};
};

RoiFeatureEncoder::RoiFeatureEncoder(const RoiFeatureConfig &config, const std::filesystem::path &weights)
    : impl_(std::make_unique<Impl>(config, weights))
{
}

RoiFeatureEncoder::~RoiFeatureEncoder()                                        = default;
RoiFeatureEncoder::RoiFeatureEncoder(RoiFeatureEncoder &&) noexcept            = default;
RoiFeatureEncoder &RoiFeatureEncoder::operator=(RoiFeatureEncoder &&) noexcept = default;

std::vector<RoiFrameFeatures> RoiFeatureEncoder::extractFrames(std::span<const RoiFrame> frames)
{
    return impl_->extractFrames(frames);
}

std::string RoiFeatureEncoder::explain() const
{
    return impl_->explain();
}

ExecutionSummary RoiFeatureEncoder::executionSummary() const
{
    return impl_->executionSummary();
}

RoiEncodingTrace RoiFeatureEncoder::trace(std::span<const RoiFrame> frames)
{
    RoiEncodingTrace trace;
    trace.plan = explain();
    trace.frames = impl_->extractFrames(frames, &trace);
    return trace;
}

RoiFeatureWorkStats RoiFeatureEncoder::workStats() const noexcept
{
    return impl_->workStats();
}

int RoiFeatureEncoder::featureDim() const
{
    return impl_->featureDim();
}

size_t RoiFeatureEncoder::maxBatchSize() const noexcept
{
    return impl_->maxBatchSize();
}

std::vector<float> RoiFeatureEncoder::extract(const RoiFeatureItem &item)
{
    return impl_->extract(item);
}

std::vector<float> RoiFeatureEncoder::extract(const std::vector<RoiFeatureItem> &items)
{
    return impl_->extractAll(items, {}, {});
}

std::vector<float> RoiFeatureEncoder::extractBatch(const std::vector<RoiFeatureItem> &items, size_t begin, size_t count)
{
    return impl_->extractBatch(items, begin, count);
}

std::vector<float> RoiFeatureEncoder::extractAll(const std::vector<RoiFeatureItem>                         &items,
                                                 const std::function<void(size_t, size_t, size_t, size_t)> &progress,
                   std::span<const std::string> checksums)
{
    return impl_->extractAll(items, progress, checksums);
}

void RoiFeatureEncoder::extractTo(const std::vector<RoiFeatureItem> &items, const BatchConsumer &consume,
                                  const std::function<void(size_t, size_t, size_t, size_t)> &progress,
                   std::span<const std::string> checksums)
{
    impl_->extractTo(items, consume, progress, checksums);
}
} // namespace irt::features
