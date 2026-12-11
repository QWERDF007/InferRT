#include "PatchIndex.hpp"

#include "Crop.cuh"
#include "Vectors.cuh"

#include <NvInfer.h>
#include <cublas_v2.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/features/RoiPatchLibrary.hpp>
#include <inferrt/model/Buffers.hpp>
#include <inferrt/model/IModel.h>
#include <inferrt/model/ModelFactory.h>
#include <inferrt/util/FileManifest.hpp>
#include <opencv2/imgproc.hpp>

#include <cctype>
#include <climits>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <set>

namespace irt::features {
using namespace patch;
namespace fs = std::filesystem;

namespace {
using namespace nvinfer1;

void check(bool ok, Status code, const std::string &message)
{
    if (!ok)
        throw Exception(code, "%s", message.c_str());
}

constexpr auto LoadFailed = Status::ERROR_INVALID_ARGUMENT, Unsupported = Status::ERROR_NOT_IMPLEMENTED,
               Param = Status::ERROR_INVALID_ARGUMENT, Device = Status::ERROR_DEVICE,
               Inference = Status::INVALID_OPERATION;

struct Log : ILogger
{
    std::string error;

    void log(Severity s, const char *msg) noexcept override
    {
        if (s <= Severity::kERROR)
        {
            try
            {
                error = msg;
            }
            catch (...)
            {
            }
        }
    }
};

void gpu(cudaError_t e)
{
    if (e != cudaSuccess)
        throw Exception(Status::ERROR_DEVICE, "%s", cudaGetErrorString(e));
}

struct Buffer
{
    void  *data                       = nullptr;
    size_t cap                        = 0;
    Buffer()                          = default;
    Buffer(const Buffer &)            = delete;
    Buffer &operator=(const Buffer &) = delete;

    ~Buffer()
    {
        if (data)
            cudaFree(data);
    }

    void swap(Buffer &b) noexcept
    {
        std::swap(data, b.data);
        std::swap(cap, b.cap);
    }

    void *need(size_t n)
    {
        if (n > cap)
        {
            if (data)
                gpu(cudaFree(data));
            data = nullptr;
            cap  = 0;
            gpu(cudaMalloc(&data, n));
            cap = n;
        }
        return data;
    }

    template<class T>
    T *as(size_t n)
    {
        return static_cast<T *>(need(sizeof(T) * n));
    }
};

std::vector<char> read(const fs::path &p)
{
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    check(bool(f), LoadFailed, p.string());
    auto n = f.tellg();
    check(n > 0, LoadFailed, "空模型");
    std::vector<char> buf(static_cast<size_t>(n));
    f.seekg(0);
    f.read(buf.data(), n);
    check(bool(f), LoadFailed, "读取模型失败");
    return buf;
}


struct Stream
{
    cudaStream_t s = nullptr;

    ~Stream()
    {
        if (s)
            cudaStreamDestroy(s);
    }
};

Meta geometry(const RoiFeatureItem &roi, cv::Size img, cv::Size dst, std::vector<uint8_t> &masks)
{
    Meta        m{};
    float       w, h;
    cv::Point2f center;
    const auto  coord = [](float x)
    {
        return std::isfinite(x) && std::abs(x) < 1e8f;
    };
    if (roi.polygon.empty())
    {
        auto b = roi.roi;
        check(coord(b.x1) && coord(b.x2) && coord(b.y1) && coord(b.y2) && b.x2 > b.x1 && b.y2 > b.y1 && b.x2 > 0
                  && b.y2 > 0 && b.x1 < img.width && b.y1 < img.height,
              Param, "Invalid ROI rectangle");
        w      = b.x2 - b.x1;
        h      = b.y2 - b.y1;
        center = {b.x1 + w * .5f, b.y1 + h * .5f};
    }
    else
    {
        check(roi.polygon.size() >= 3, Param, "ROI polygon needs three vertices");
        std::vector<cv::Point> poly;
        for (auto point : roi.polygon)
        {
            check(coord(point.x) && coord(point.y), Param, "Invalid polygon coordinate");
            poly.emplace_back(cvRound(point.x), cvRound(point.y));
        }
        auto rect = cv::boundingRect(poly) & cv::Rect(0, 0, img.width, img.height);
        check(!rect.empty() && cv::contourArea(poly) > 0, Param, "Empty ROI polygon");
        cv::Mat mask(rect.size(), CV_8U, cv::Scalar(0));
        for (auto &p : poly) p -= rect.tl();
        cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{poly}, 255);
        check(cv::countNonZero(mask) > 0 && masks.size() + mask.total() <= INT_MAX, Param, "Invalid ROI mask");
        m.offset = int(masks.size());
        m.left   = rect.x;
        m.top    = rect.y;
        m.maskW  = rect.width;
        m.maskH  = rect.height;
        masks.insert(masks.end(), mask.data, mask.data + mask.total());
        w      = float(rect.width);
        h      = float(rect.height);
        center = {rect.x + w * .5f, rect.y + h * .5f};
    }
    m.roiW   = w;
    m.roiH   = h;
    float sx = dst.width / w, sy = dst.height / h;
    m.x0   = (dst.width - w * sx) * .5f;
    m.y0   = (dst.height - h * sy) * .5f;
    m.x1   = dst.width - m.x0;
    m.y1   = dst.height - m.y0;
    m.m[0] = 1 / sx;
    m.m[4] = 1 / sy;
    m.m[2] = center.x - .5f - .5f * dst.width * m.m[0];
    m.m[5] = center.y - .5f - .5f * dst.height * m.m[4];
    return m;
}
} // namespace

struct RoiPatchLibrary::Impl
{
    Log                                log;
    int                                device = 0, w = 0, h = 0, d = 0, grid = 0, minBatch = 1, maxBatch = 1;
    bool                               dynamic = false, packed = false;
    int                                boundBatch = 0;
    std::string                        input, cls, patch;
    std::unique_ptr<IRuntime>          runtime;
    std::unique_ptr<ICudaEngine>       engine;
    Buffer                             activation;
    std::unique_ptr<IExecutionContext> ctx;

    struct Frozen
    {
        std::unique_ptr<IExecutionContext> ctx;
        cudaGraphExec_t                    graph = nullptr;

        ~Frozen()
        {
            if (graph)
                cudaGraphExecDestroy(graph);
        }
    };

    std::map<int, std::unique_ptr<Frozen>> frozen;
    Stream                                 stream;
    uint64_t                               engineHash{};
    cublasHandle_t                         blas{};
    Buffer                                 finalHits, tileRows;
    model::PinnedHostBuffer download;
    size_t                                 capacity = 0;
    std::vector<int64_t>                   ids;
    std::set<int64_t>                      known;
    Buffer                                 bankCls, bankPatch, bankValid, scores, best, indices, pairs;
    Vectors                                bank;
    model::PinnedHostBuffer upload;
    irt::PreprocessBackend                 preprocess_backend{irt::PreprocessBackend::CUDA};
    std::vector<float>                     host_pixels, host_weights;
    Buffer                                 src, weights, coarse, quant, valid;
    std::map<std::string, Buffer>          bindings, floats;

    ~Impl()
    {
        releaseDeviceResources();
    }

    void releaseDeviceResources()
    {
        cudaSetDevice(device);
        if (stream.s)
        {
            cudaStreamSynchronize(stream.s);
            cudaStreamDestroy(stream.s);
            stream.s = nullptr;
        }
        if (blas)
        {
            cublasDestroy(blas);
            blas = nullptr;
        }
        frozen.clear();
        ctx.reset();
        engine.reset();
        runtime.reset();
        input.clear();
        cls.clear();
        patch.clear();
        boundBatch = 0;
        dynamic    = false;
        packed     = false;
    }

    static std::string sanitizeToken(const std::string &value)
    {
        std::string out;
        out.reserve(value.size());
        for (unsigned char ch : value)
        {
            if (std::isalnum(ch) || ch == '_' || ch == '-')
                out.push_back(static_cast<char>(ch));
            else
                out.push_back('_');
        }
        return out;
    }

    static void validateWeightsConfig(const fs::path &weights, const RoiPatchConfig &config)
    {
        check(fs::is_regular_file(weights), LoadFailed, "Weights file not found: " + weights.string());
        check(model::isSupportedModel(config.model_name), Param, "Unsupported model: " + config.model_name);
        check(config.input_size > 0, Param, "RoiPatchConfig input_size must be positive");
        check(config.max_batch >= 1 && config.max_batch <= 50, Param, "RoiPatchConfig max_batch must be in [1, 50]");
    }

    static fs::path cacheEnginePath(const fs::path &weights, const RoiPatchConfig &config)
    {
        const fs::path    dir  = config.cache_dir.empty() ? weights.parent_path() : config.cache_dir;
        const std::string tail = ".roi_patch_" + sanitizeToken(config.model_name) + "_"
                               + std::to_string(config.input_size) + "_" + model::modelPrecisionName(config.precision)
                               + ".engine";
        fs::path file = dir / weights.stem();
        file += fs::path(tail);
        return file;
    }

    static util::ManifestEntries cacheManifestEntries(const fs::path &weights, const RoiPatchConfig &config,
                                                      int gpuId)
    {
        std::error_code ec;
        const auto      file_size = fs::file_size(weights, ec);
        const auto      mtime     = fs::last_write_time(weights, ec);
        return {
            {        "version",                                             "1"},
            {           "kind",                              "roi_patch_engine"},
            {     "model_name",                               config.model_name},
            {    "source_file",         fs::absolute(weights).generic_string()},
            {    "source_size",                         std::to_string(file_size)},
            {   "source_mtime",      std::to_string(mtime.time_since_epoch().count())},
            {     "input_size",                 std::to_string(config.input_size)},
            {      "precision",        model::modelPrecisionName(config.precision)},
            {      "max_batch",                  std::to_string(config.max_batch)},
            {         "device",                           std::to_string(gpuId)},
            {"feature_tensors",                           "cls,x_norm_patchtokens"},
        };
    }

    static void buildCachedEngine(const fs::path &weights, const RoiPatchConfig &config, int gpuId,
                                  const fs::path &cached_engine, const util::ManifestEntries &entries)
    {
        auto model_cfg = std::make_unique<model::IModelConfig>();
        model_cfg->setInputShape({1, 3, config.input_size, config.input_size});
        model_cfg->setFeatureOnly(true);
        model_cfg->setFeatureTensorNames({"cls", "x_norm_patchtokens"});
        model_cfg->setOutputTensorNames({"cls", "x_norm_patchtokens"});
        model_cfg->setRuntime(model::ModelRuntime::parse("tensorrt:" + std::to_string(gpuId)));
        model_cfg->setPrecision(config.precision);
        model_cfg->setDynamicBatchRange(1, std::min(16, config.max_batch), config.max_batch);

        auto model = model::CreateModel(config.model_name, std::move(model_cfg));
        check(bool(model), Param, "Failed to create model for RoiPatchLibrary: " + config.model_name);
        model->setLogLevel(model::LogLevel::Warning);
        model->build(weights.string());
        if (cached_engine.has_parent_path())
            fs::create_directories(cached_engine.parent_path());
        model->save(cached_engine.string());
        util::writeJsonManifest(util::manifestPathForDataFile(cached_engine), entries);
    }

    void loadOrBuild(const fs::path &model_file, const RoiPatchConfig &config, int gpuId)
    {
        if (!model::isModelWeightsFile(model_file))
        {
            load(model_file, gpuId);
            return;
        }
        validateWeightsConfig(model_file, config);
        const fs::path cached_engine = cacheEnginePath(model_file, config);
        const fs::path manifest_path = util::manifestPathForDataFile(cached_engine);
        const auto     entries       = cacheManifestEntries(model_file, config, gpuId);

        if (fs::is_regular_file(cached_engine) && fs::is_regular_file(manifest_path)
            && util::manifestMatches(util::loadJsonManifest(manifest_path), entries))
        {
            try
            {
                load(cached_engine, gpuId);
                return;
            }
            catch (const std::exception &)
            {
                releaseDeviceResources();
            }
        }
        buildCachedEngine(model_file, config, gpuId, cached_engine, entries);
        load(cached_engine, gpuId);
    }

    void load(const fs::path &p, int gpuId)
    {
        device    = gpuId;
        int count = 0;
        gpu(cudaGetDeviceCount(&count));
        check(device >= 0 && device < count, Device, "无效 GPU 序号");
        gpu(cudaSetDevice(device));
        gpu(cudaStreamCreateWithFlags(&stream.s, cudaStreamNonBlocking));
        auto blob  = read(p);
        engineHash = fingerprint(blob);
        check(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS && cublasSetStream(blas, stream.s) == CUBLAS_STATUS_SUCCESS,
              Device, "Cannot initialize GPU similarity search");
        runtime.reset(createInferRuntime(log));
        check(bool(runtime), LoadFailed, "创建推理运行时失败");
        engine.reset(runtime->deserializeCudaEngine(blob.data(), blob.size()));
        check(bool(engine), LoadFailed,
              "无法加载引擎；请使用与平台匹配的 TensorRT 引擎，或选择原始 ONNX 重新构建。" + log.error);
        ctx.reset(engine->createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED));
        if (ctx)
        {
            size_t bytes = engine->getDeviceMemorySizeV2();
            ctx->setDeviceMemoryV2(activation.need(bytes), bytes);
            ctx->setNvtxVerbosity(ProfilingVerbosity::kNONE);
        }
        check(bool(ctx), LoadFailed, "创建推理上下文失败");
        for (int i = 0; i < engine->getNbIOTensors(); ++i)
        {
            std::string n  = engine->getIOTensorName(i);
            auto        sh = engine->getTensorShape(n.c_str());
            if (engine->getTensorIOMode(n.c_str()) == nvinfer1::TensorIOMode::kINPUT)
            {
                const int tiles = sh.nbDims == 3 && sh.d[1] > 0 ? int(std::sqrt(double(sh.d[1]))) : 0;
                packed          = n == "roi_p16" && tiles > 0 && tiles * tiles == sh.d[1] && sh.d[2] == 768;
                check(input.empty() && (packed || (sh.nbDims == 4 && sh.d[1] == 3 && sh.d[2] > 0 && sh.d[3] > 0)),
                      Unsupported, "仅支持静态空间尺寸的 NCHW RGB 输入");
                check(!packed || engine->getTensorDataType(n.c_str()) == DataType::kFP8, Unsupported,
                      "Packed input must be E4M3");
                input     = n;
                h         = packed ? tiles * 16 : int(sh.d[2]);
                w         = packed ? tiles * 16 : int(sh.d[3]);
                dynamic   = sh.d[0] < 0;
                auto prof = [&](OptProfileSelector sel)
                {
                    return dynamic ? int(engine->getProfileShape(n.c_str(), 0, sel).d[0]) : int(sh.d[0]);
                };
                minBatch = prof(OptProfileSelector::kMIN);
                check(minBatch <= 50, Unsupported, "Engine minimum batch exceeds 50");
                maxBatch = std::max(minBatch, std::min(50, prof(OptProfileSelector::kMAX)));
            }
            else if (sh.nbDims == 3 && n.find("patch") != std::string::npos)
                patch = n;
            else if (sh.nbDims == 2 && (cls.empty() || n.find("cls") != std::string::npos))
                cls = n;
        }
        check(!input.empty() && (!cls.empty() && !patch.empty()) && minBatch > 0, Unsupported, "未识别模型张量");
        shape(minBatch);
        if (!cls.empty())
            d = int(ctx->getTensorShape(cls.c_str()).d[1]);
        if (!patch.empty())
        {
            auto sh = ctx->getTensorShape(patch.c_str());
            grid    = int(std::sqrt(double(sh.d[1])));
            check(grid > 0 && grid * grid == sh.d[1] && (!d || sh.d[2] == d), Unsupported,
                  "Patch 网格或特征维度不匹配");
            d = int(sh.d[2]);
        }
        check(d > 0 && d <= 8192, Unsupported, "不支持的特征维度");
    }

    void shape(int b)
    {
        if (dynamic)
            check(ctx->setInputShape(input.c_str(),
                                     packed ? Dims(Dims3{b, (h / 16) * (w / 16), 768}) : Dims(Dims4{b, 3, h, w})),
                  Inference, "设置 batch 失败");
    }

    float *fp(const std::string &name)
    {
        if (name.empty())
            return nullptr;
        return static_cast<float *>(
            (engine->getTensorDataType(name.c_str()) == DataType::kHALF ? floats : bindings)[name].data);
    }

    void bind(int b)
    {
        if (boundBatch == b)
            return;
        shape(b);
        for (int i = 0; i < engine->getNbIOTensors(); ++i)
        {
            std::string n   = engine->getIOTensorName(i);
            auto        sh  = ctx->getTensorShape(n.c_str());
            size_t      vol = 1;
            for (int k = 0; k < sh.nbDims; ++k)
            {
                check(sh.d[k] > 0, Unsupported, "模型张量形状未确定");
                vol *= size_t(sh.d[k]);
            }
            auto type = engine->getTensorDataType(n.c_str());
            check((type == DataType::kHALF || type == DataType::kFLOAT
                   || (packed && n == input && type == DataType::kFP8))
                      && engine->getTensorFormat(n.c_str()) == TensorFormat::kLINEAR,
                  Unsupported, "需要线性 FP16、FP32 或约定的 E4M3 打包输入");
            check(ctx->setTensorAddress(n.c_str(), bindings[n].need(vol
                                                                    * (type == DataType::kHALF  ? 2
                                                                       : type == DataType::kFP8 ? 1
                                                                                                : 4))),
                  Inference, "绑定张量失败");
        }
        boundBatch = b;
    }

    // Each captured graph has its own immutable shape/context. All execute serially on this stream,
    // so their activation arena and max-profile I/O bindings can safely be shared.
    void inferFrozen(int b)
    {
        auto &slot = frozen[b];
        if (slot)
        {
            if (slot->graph)
                gpu(cudaGraphLaunch(slot->graph, stream.s));
            else
                check(slot->ctx->enqueueV3(stream.s), Inference, log.error);
            return;
        }
        auto next = std::make_unique<Frozen>();
        next->ctx.reset(engine->createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED));
        check(bool(next->ctx), Inference, "创建固定批量上下文失败");
        auto &cx = *next->ctx;
        cx.setDeviceMemoryV2(activation.data, activation.cap);
        cx.setNvtxVerbosity(ProfilingVerbosity::kNONE);
        if (dynamic)
            check(cx.setInputShape(input.c_str(),
                                   packed ? Dims(Dims3{b, (h / 16) * (w / 16), 768}) : Dims(Dims4{b, 3, h, w})),
                  Inference, "设置查询批量失败");
        for (auto &kv : bindings)
            check(cx.setTensorAddress(kv.first.c_str(), kv.second.data), Inference, "绑定查询缓冲失败");
        check(cx.enqueueV3(stream.s), Inference, "TensorRT 推理失败: " + log.error);
        if (cudaStreamBeginCapture(stream.s, cudaStreamCaptureModeThreadLocal) == cudaSuccess)
        {
            cudaGraph_t graph = nullptr;
            bool        ok    = cx.enqueueV3(stream.s);
            auto        end   = cudaStreamEndCapture(stream.s, &graph);
            if (ok && end == cudaSuccess && graph)
                cudaGraphInstantiate(&next->graph, graph, nullptr, nullptr, 0);
            if (graph)
                cudaGraphDestroy(graph);
        }
        cudaGetLastError();
        slot = std::move(next);
    }

    void cast(const std::string &n, size_t size, bool toHalf)
    {
        if (!n.empty() && engine->getTensorDataType(n.c_str()) == DataType::kHALF)
            gpu(model::convertHalf(bindings[n].data, floats[n].as<float>(size), size, toHalf, stream.s));
    }

    using Consume = std::function<void(Vectors, size_t, int, cudaStream_t)>;

    void batches(const cv::Mat &im, const std::vector<RoiFeatureItem> &items, const Consume &consume)
    {
        gpu(cudaSetDevice(device));
        if (items.empty())
            return;
        check(!im.empty() && im.depth() == CV_8U && (im.channels() == 1 || im.channels() == 3 || im.channels() == 4),
              Param, "Expected 8-bit ROI image");
        std::vector<Meta>    descriptors;
        std::vector<uint8_t> mask;
        descriptors.reserve(items.size());
        for (auto &item : items) descriptors.push_back(geometry(item, im.size(), {w, h}, mask));
        const size_t metaBytes = descriptors.size() * sizeof(Meta), offset = metaBytes + mask.size(),
                     pitch = size_t(im.cols) * im.channels(), bytes = offset + pitch * im.rows;
        auto                 s = stream.s;

        struct Fence
        {
            cudaStream_t s;

            bool pending = true;

            ~Fence()
            {
                if (pending)
                    cudaStreamSynchronize(s);
            }
        } fence{s};

        uint8_t *base = nullptr;
        if (preprocess_backend == irt::PreprocessBackend::CUDA)
        {
            upload.resize(bytes, TensorDataType::U8);
            auto *host = static_cast<uint8_t *>(upload.data());
            memcpy(host, descriptors.data(), metaBytes);
            if (!mask.empty())
                memcpy(host + metaBytes, mask.data(), mask.size());
            if (im.isContinuous())
                memcpy(host + offset, im.data, bytes - offset);
            else
                for (int y = 0; y < im.rows; ++y) memcpy(host + offset + y * pitch, im.ptr(y), pitch);
            base = src.as<uint8_t>(bytes);
            gpu(cudaMemcpyAsync(base, host, bytes, cudaMemcpyHostToDevice, s));
        }
        const auto ty   = engine->getTensorDataType(input.c_str());
        int        kind = ty == DataType::kHALF ? 1 : ty == DataType::kFP8 ? 2 : 0;
        bind(maxBatch);
        size_t plane = size_t(w) * h * 3 * (kind == 2 ? 1 : kind == 1 ? 2 : 4);
        for (size_t start = 0; start < items.size();)
        {
            int   n          = int(std::min<size_t>(maxBatch, items.size() - start));
            int   b          = std::max(n, minBatch);
            auto *in         = static_cast<uint8_t *>(bindings[input].data);
            auto *weightsGpu = weights.as<float>(size_t(n) * grid * grid);
            if (preprocess_backend == irt::PreprocessBackend::CPU)
            {
                if (start)
                    gpu(cudaStreamSynchronize(s));
                host_pixels.resize((n * plane + sizeof(float) - 1) / sizeof(float));
                host_weights.resize(size_t(n) * grid * grid);
                cropHost(im.data, im.cols, im.rows, im.step, im.channels(), descriptors.data() + start, mask.data(), n,
                         w, h, host_pixels.data(), kind, packed, grid, host_weights.data());
                gpu(cudaMemcpyAsync(in, host_pixels.data(), n * plane, cudaMemcpyHostToDevice, s));
                gpu(cudaMemcpyAsync(weightsGpu, host_weights.data(), host_weights.size() * sizeof(float),
                                    cudaMemcpyHostToDevice, s));
            }
            else
                cropDirect(base + offset, im.cols, im.rows, int(pitch), im.channels(),
                           reinterpret_cast<Meta *>(base) + start, base + metaBytes, n, w, h, in, kind, packed, grid,
                           weightsGpu, s);
            if (b > n)
                gpu(cudaMemsetAsync(in + n * plane, 0, (b - n) * plane, s));
            inferFrozen(b);
            cast(cls, size_t(n) * d, false);
            cast(patch, size_t(n) * grid * grid * d, false);
            int     stride = bank.stride, cells = bank.cells;
            size_t  row = size_t(stride) * 2;
            Vectors out{coarse.need(n * row), quant.need(n * row * cells), valid.as<uint8_t>(size_t(n) * cells), stride,
                        cells};
            poolNative(fp(cls), fp(patch), weightsGpu, n, grid, d, 4, out, s);
            gpu(cudaPeekAtLastError());
            consume(out, start, n, s);
            start += n;
        }
        gpu(cudaStreamSynchronize(s));
        fence.pending = false;
    }

    void replaceBank(size_t cap, const PatchIndex *index = nullptr)
    {
        gpu(cudaSetDevice(device));
        int     stride = (d + 15) / 16 * 16;
        size_t  n      = index ? index->ids.size() : ids.size();
        Buffer  a, b, c;
        Vectors next{a.need(cap * stride * 2), b.need(cap * stride * 32), c.as<uint8_t>(cap * 16), stride, 16};
        if (n)
        {
            auto kind = index ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
            gpu(cudaMemcpyAsync(next.cls, index ? static_cast<const void *>(index->cls.data()) : bank.cls,
                                n * stride * 2, kind, stream.s));
            gpu(cudaMemcpyAsync(next.patch, index ? static_cast<const void *>(index->patch.data()) : bank.patch,
                                n * stride * 32, kind, stream.s));
            gpu(cudaMemcpyAsync(next.valid, index ? static_cast<const void *>(index->valid.data()) : bank.valid, n * 16,
                                kind, stream.s));
            gpu(cudaStreamSynchronize(stream.s));
        }
        a.swap(bankCls);
        b.swap(bankPatch);
        c.swap(bankValid);
        bank     = next;
        capacity = cap;
    }
};

RoiPatchLibrary::RoiPatchLibrary(const fs::path &model_file, int device)
    : RoiPatchLibrary(model_file, RoiPatchConfig{}, device)
{
}

RoiPatchLibrary::RoiPatchLibrary(const fs::path &weights_file, RoiPatchConfig config, int device)
    : impl_(std::make_unique<Impl>())
{
    impl_->preprocess_backend = config.preprocess_backend;
    impl_->loadOrBuild(weights_file, config, device);
}

void RoiPatchLibrary::saveIndex(const fs::path &path) const
{
    auto &p = *impl_;
    check(!p.ids.empty(), Param, "Empty ROI gallery");
    gpu(cudaSetDevice(p.device));
    PatchIndex i;
    i.engine = p.engineHash;
    i.stride = p.bank.stride;
    i.resize(p.ids.size());
    i.ids = p.ids;
    gpu(cudaMemcpy(i.cls.data(), p.bank.cls, i.cls.size(), cudaMemcpyDeviceToHost));
    gpu(cudaMemcpy(i.patch.data(), p.bank.patch, i.patch.size(), cudaMemcpyDeviceToHost));
    gpu(cudaMemcpy(i.valid.data(), p.bank.valid, i.valid.size(), cudaMemcpyDeviceToHost));
    i.save(path);
}

void RoiPatchLibrary::loadIndex(const fs::path &path)
{
    auto      &p = *impl_;
    PatchIndex i;
    i.engine = p.engineHash;
    i.stride = (p.d + 15) / 16 * 16;
    i.read(path);
    std::set<int64_t> ids(i.ids.begin(), i.ids.end());
    check(ids.size() == i.ids.size(), Param, "Duplicate index IDs");
    p.replaceBank(i.ids.size(), &i);
    p.ids.swap(i.ids);
    p.known.swap(ids);
}

RoiPatchLibrary::~RoiPatchLibrary() = default;

void RoiPatchLibrary::append(const cv::Mat &image, const std::vector<RoiFeatureItem> &items)
{
    auto &p = *impl_;
    check(items.size() <= INT_MAX - p.ids.size(), Param, "Too many ROI rows");
    std::set<int64_t> incoming;
    for (auto &item : items)
        check(!p.known.contains(item.roi_id) && incoming.insert(item.roi_id).second, Param, "Duplicate ROI identity");
    if (p.ids.size() + items.size() > p.capacity)
        p.replaceBank(
            std::max(p.ids.size() + items.size(), std::min<size_t>(INT_MAX, std::max<size_t>(64, p.capacity * 2))));
    p.batches(image, items,
              [&](Vectors src, size_t start, int n, cudaStream_t stream)
              {
                  auto   dst   = p.bank.at(int(p.ids.size() + start));
                  size_t bytes = size_t(n) * src.stride * 2;
                  gpu(cudaMemcpyAsync(dst.cls, src.cls, bytes, cudaMemcpyDeviceToDevice, stream));
                  gpu(cudaMemcpyAsync(dst.patch, src.patch, bytes * src.cells, cudaMemcpyDeviceToDevice, stream));
                  gpu(cudaMemcpyAsync(dst.valid, src.valid, size_t(n) * src.cells, cudaMemcpyDeviceToDevice, stream));
              });
    for (auto &item : items) p.ids.push_back(item.roi_id);
    p.known.merge(incoming);
}

std::vector<std::vector<RoiPatchHit>> RoiPatchLibrary::search(const cv::Mat                     &image,
                                                              const std::vector<RoiFeatureItem> &queries, int top_k)
{
    auto &p    = *impl_;
    int   rows = int(p.ids.size());
    check(rows > 0 && top_k > 0 && top_k <= 50, Param, "Empty gallery or invalid top_k");
    int                                   k = std::min(rows, std::max(5, top_k));
    std::vector<std::vector<RoiPatchHit>> result(queries.size());
    int                                   take = std::min(k, top_k);
    size_t                                count = checkedSizeMul(queries.size(), size_t(take), "Search hits");
    p.download.resize(checkedSizeMul(count, sizeof(Hit), "Search hit bytes"), TensorDataType::U8);
    auto *host = static_cast<Hit *>(p.download.data());
    p.batches(image, queries,
              [&](Vectors query, size_t start, int n, cudaStream_t stream)
              {
                  auto *scores = p.scores.as<float>(size_t(n) * std::min(rows, 4096));
                  auto *best   = p.best.as<float>(size_t(n) * k);
                  auto *ids    = p.indices.as<int>(size_t(n) * k);
                  auto *pairs  = p.pairs.as<Hit>(size_t(n) * k);
                  for (int off = 0; off < rows;)
                  {
                      int  m    = std::min(4096, rows - off);
                      auto tile = p.bank.at(off);
                      // cuBLAS can choose a different reduction for a short tail. Use the same GEMM shape
                      // for every tile so identical rows on opposite sides of the boundary stay tied.
                      int  ld = std::min(rows, 4096);
                      if (m < ld)
                      {
                          auto rowBytes = size_t(tile.stride) * 2;
                          auto data     = p.tileRows.as<uint8_t>(ld * rowBytes);
                          gpu(cudaMemcpyAsync(data, tile.cls, m * rowBytes, cudaMemcpyDeviceToDevice, stream));
                          gpu(cudaMemsetAsync(data + m * rowBytes, 0, (ld - m) * rowBytes, stream));
                          tile.cls = data;
                      }
                      const float one = 1, zero = 0;
                      check(cublasGemmEx(p.blas, CUBLAS_OP_T, CUBLAS_OP_N, ld, n, tile.stride, &one, tile.cls,
                                         CUDA_R_16F, tile.stride, query.cls, CUDA_R_16F, query.stride, &zero, scores,
                                         CUDA_R_32F, ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)
                                == CUBLAS_STATUS_SUCCESS,
                            Device, "GPU coarse search failed");
                      mergeCandidates(scores, ld, nullptr, n, m, off, k, best, ids, off == 0, stream);
                      off += m;
                  }
                  rankPatches(query, p.bank, n, p.d, 4, k, ids, best, 0, .4f, pairs, stream);
                  auto *out = p.finalHits.as<Hit>(size_t(n) * take);
                  selectRanked(pairs, n, k, take, out, stream);
                  gpu(cudaPeekAtLastError());
                  gpu(cudaMemcpyAsync(host + start * take, out, size_t(n) * take * sizeof(Hit), cudaMemcpyDeviceToHost,
                                      stream));
              });
    for (size_t i = 0; i < result.size(); ++i)
    {
        result[i].reserve(take);
        for (int j = 0; j < take; ++j)
        {
            auto h = host[i * take + j];
            result[i].push_back({p.ids[h.id], h.score});
        }
    }
    return result;
}

ops::HDBSCANResult RoiPatchLibrary::cluster(const ops::HDBSCANConfig &config)
{
    auto &p = *impl_;
    gpu(cudaSetDevice(p.device));
    const size_t n = p.ids.size();
    check(n >= 2, Param, "Clustering needs at least two ROIs");
    auto               pairs = checkedSizeMul(n, n - 1, "ROI pairs") / 2;
    std::vector<float> distances(pairs);
    const size_t       block  = std::min<size_t>(32, n);
    auto              *device = p.pairs.as<Hit>(block * n);
    std::vector<Hit>   host(block * n);
    for (size_t start = 0; start < n; start += block)
    {
        int rows = int(std::min(block, n - start));
        rankPatches(p.bank.at(int(start)), p.bank, rows, p.d, 4, int(n), nullptr, nullptr, 0, .4f, device, p.stream.s);
        gpu(cudaMemcpyAsync(host.data(), device, rows * n * sizeof(Hit), cudaMemcpyDeviceToHost, p.stream.s));
        gpu(cudaStreamSynchronize(p.stream.s));
        for (int b = 0; b < rows; ++b)
            for (size_t j = 0; j < n; ++j)
            {
                size_t i = start + b;
                if (i == j)
                    continue;
                auto lo = std::min(i, j), hi = std::max(i, j);
                auto at = pairs - (n - lo) * (n - lo - 1) / 2 + hi - lo - 1;
                distances[at] += .5f * (1 - std::clamp(host[b * n + j].score, -1.f, 1.f));
            }
    }
    return ops::hdbscanPrecomputed(distances, int64_t(n), config);
}
} // namespace irt::features
