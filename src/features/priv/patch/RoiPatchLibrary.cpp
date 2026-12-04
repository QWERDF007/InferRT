#include "Crop.cuh"
#include "Vectors.cuh"

#include <NvInfer.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/features/RoiPatchLibrary.hpp>
#include <opencv2/imgproc.hpp>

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

// One frame is consumed before Process returns, so one pinned transfer buffer is sufficient.
struct PinnedFrame
{
    uint8_t *data     = nullptr;
    size_t   capacity = 0;

    ~PinnedFrame()
    {
        if (data)
            cudaFreeHost(data);
    }

    uint8_t *reserve(size_t bytes)
    {
        if (bytes > (32u << 20))
            return nullptr;
        if (bytes > capacity)
        {
            uint8_t *next = nullptr;
            if (cudaMallocHost(reinterpret_cast<void **>(&next), bytes) != cudaSuccess)
            {
                cudaGetLastError();
                return nullptr;
            }
            if (data)
                cudaFreeHost(data);
            capacity = bytes;
            data     = next;
        }
        return data;
    }
};

struct Stream
{
    cudaStream_t s = nullptr;

    ~Stream()
    {
        if (s)
            cudaStreamDestroy(s);
    }
};

Meta geometry(const RoiFeatureItem &roi, cv::Size img, cv::Size dst, bool letterbox, std::vector<uint8_t> &masks)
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
    if (letterbox)
        sx = sy = std::min(sx, sy);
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
    RoiPatchConfig                         config;
    size_t                                 capacity;
    std::vector<int64_t>                   ids;
    std::set<int64_t>                      known;
    Buffer                                 bankCls, bankPatch, bankValid, scores, best, indices, pairs;
    Vectors                                bank;
    PinnedFrame                            upload;
    Buffer                                 src, meta, masks, weights, coarse, quant, scales, valid;
    std::map<std::string, Buffer>          bindings, floats;

    ~Impl()
    {
        cudaSetDevice(device);
        if (stream.s)
            cudaStreamSynchronize(stream.s);
    }

    void load(const fs::path &p, const RoiPatchConfig &c)
    {
        device    = c.device;
        int count = 0;
        gpu(cudaGetDeviceCount(&count));
        check(device >= 0 && device < count, Device, "无效 GPU 序号");
        gpu(cudaSetDevice(device));
        gpu(cudaStreamCreateWithFlags(&stream.s, cudaStreamNonBlocking));
        auto blob = read(p);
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
            if (engine->getTensorIOMode(n.c_str()) == TensorIOMode::kINPUT)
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
                maxBatch = std::max(minBatch, std::min(c.batch, prof(OptProfileSelector::kMAX)));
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
            gpu(convertHalf(bindings[n].data, floats[n].as<float>(size), size, toHalf, stream.s));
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
        for (auto &item : items) descriptors.push_back(geometry(item, im.size(), {w, h}, config.letterbox, mask));
        const size_t metaBytes = descriptors.size() * sizeof(Meta), offset = metaBytes + mask.size(),
                     pitch = size_t(im.cols) * im.channels(), bytes = offset + pitch * im.rows;
        std::vector<uint8_t> pageable;
        auto                 s = stream.s;

        struct Fence
        {
            cudaStream_t s;

            ~Fence()
            {
                cudaStreamSynchronize(s);
            }
        } fence{s};

        auto *host = upload.reserve(bytes);
        if (!host)
        {
            pageable.resize(bytes);
            host = pageable.data();
        }
        memcpy(host, descriptors.data(), metaBytes);
        if (!mask.empty())
            memcpy(host + metaBytes, mask.data(), mask.size());
        if (im.isContinuous())
            memcpy(host + offset, im.data, bytes - offset);
        else
            for (int y = 0; y < im.rows; ++y) memcpy(host + offset + y * pitch, im.ptr(y), pitch);
        auto *base = src.as<uint8_t>(bytes);
        gpu(cudaMemcpyAsync(base, host, bytes, cudaMemcpyHostToDevice, s));
        const auto ty   = engine->getTensorDataType(input.c_str());
        int        kind = ty == DataType::kHALF ? 1 : ty == DataType::kFP8 ? 2 : 0;
        bind(maxBatch);
        size_t plane = size_t(w) * h * 3 * (kind == 2 ? 1 : kind == 1 ? 2 : 4);
        for (size_t start = 0; start < items.size();)
        {
            int n      = int(std::min<size_t>(maxBatch, items.size() - start));
            int bucket = 1;
            while (bucket < n) bucket *= 2;
            int   b          = std::clamp(bucket, minBatch, maxBatch);
            auto *in         = static_cast<uint8_t *>(bindings[input].data);
            auto *weightsGpu = weights.as<float>(size_t(n) * grid * grid);
            cropDirect(base + offset, im.cols, im.rows, int(pitch), im.channels(),
                       reinterpret_cast<Meta *>(base) + start, base + metaBytes, n, w, h, in, kind, packed, grid,
                       weightsGpu, s);
            if (b > n)
                gpu(cudaMemsetAsync(in + n * plane, 0, (b - n) * plane, s));
            inferFrozen(b);
            cast(cls, size_t(n) * d, false);
            cast(patch, size_t(n) * grid * grid * d, false);
            int     stride = bank.stride, cells = bank.cells;
            size_t  row = size_t(stride) * (bank.fp8 ? 1 : 2);
            Vectors out{coarse.need(n * row),
                        quant.need(n * row * cells),
                        valid.as<uint8_t>(size_t(n) * cells),
                        stride,
                        cells,
                        bank.fp8};
            poolNative(fp(cls), fp(patch), weightsGpu, n, grid, d, config.grid, out, s);
            gpu(cudaPeekAtLastError());
            consume(out, start, n, s);
            start += n;
        }
        gpu(cudaStreamSynchronize(s));
    }
};

RoiPatchLibrary::RoiPatchLibrary(const fs::path &engine, size_t capacity, RoiPatchConfig c)
    : impl_(std::make_unique<Impl>())
{
    check(capacity > 0 && capacity <= INT_MAX && c.batch > 0 && c.batch <= 65535 && c.grid >= 1 && c.grid <= 14
              && c.candidates >= 1 && c.candidates <= 50 && std::isfinite(c.worst_quarter_weight)
              && c.worst_quarter_weight >= 0 && c.worst_quarter_weight <= 1,
          Param, "Invalid ROI patch gallery configuration");
    auto &p    = *impl_;
    p.config   = c;
    p.capacity = capacity;
    p.load(engine, c);
    int    stride = (p.d + 15) / 16 * 16, cells = c.grid * c.grid;
    bool   f8    = c.storage == PatchStorage::E4M3;
    size_t bytes = checkedSizeMul(capacity, size_t(stride) * (f8 ? 1 : 2), "ROI bank");
    p.bank       = {p.bankCls.need(bytes),
                    p.bankPatch.need(checkedSizeMul(bytes, size_t(cells), "ROI patches")),
                    p.bankValid.as<uint8_t>(capacity * cells),
                    stride,
                    cells,
                    f8};
    p.ids.reserve(capacity);
}

RoiPatchLibrary::~RoiPatchLibrary() = default;

void RoiPatchLibrary::append(const cv::Mat &image, const std::vector<RoiFeatureItem> &items)
{
    auto &p = *impl_;
    check(items.size() <= p.capacity - p.ids.size(), Param, "ROI gallery capacity exceeded");
    std::set<int64_t> incoming;
    for (auto &item : items)
        check(!p.known.contains(item.roi_id) && incoming.insert(item.roi_id).second, Param, "Duplicate ROI identity");
    p.batches(image, items,
              [&](Vectors src, size_t start, int n, cudaStream_t stream)
              {
                  auto   dst   = p.bank.at(int(p.ids.size() + start));
                  size_t bytes = size_t(n) * src.stride * (src.fp8 ? 1 : 2);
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
    check(rows > 0 && top_k > 0 && top_k <= p.config.candidates, Param, "Empty gallery or invalid top_k");
    int                                   k = std::min(rows, p.config.candidates);
    std::vector<std::vector<RoiPatchHit>> result(queries.size());
    p.batches(image, queries,
              [&](Vectors query, size_t start, int n, cudaStream_t stream)
              {
                  auto *scores = p.scores.as<float>(size_t(n) * rows);
                  auto *best   = p.best.as<float>(size_t(n) * k);
                  auto *ids    = p.indices.as<int>(size_t(n) * k);
                  auto *pairs  = p.pairs.as<Hit>(size_t(n) * k);
                  coarseScores(query, p.bank, n, rows, p.d, scores, stream);
                  mergeCandidates(scores, rows, nullptr, n, rows, 0, k, best, ids, true, stream);
                  rankPatches(query, p.bank, n, p.d, p.config.grid, k, ids, best, 0, p.config.worst_quarter_weight,
                              pairs, stream);
                  std::vector<Hit> hits(size_t(n) * k);
                  gpu(cudaMemcpyAsync(hits.data(), pairs, hits.size() * sizeof(Hit), cudaMemcpyDeviceToHost, stream));
                  gpu(cudaStreamSynchronize(stream));
                  for (int i = 0; i < n; ++i)
                  {
                      auto begin = hits.begin() + i * k;
                      std::sort(begin, begin + k,
                                [](Hit a, Hit b) { return a.score != b.score ? a.score > b.score : a.id < b.id; });
                      for (int j = 0; j < std::min(k, top_k); ++j)
                          result[start + i].push_back({p.ids[begin[j].id], begin[j].score});
                  }
              });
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
        rankPatches(p.bank.at(int(start)), p.bank, rows, p.d, p.config.grid, int(n), nullptr, nullptr, 0,
                    p.config.worst_quarter_weight, device, p.stream.s);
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
