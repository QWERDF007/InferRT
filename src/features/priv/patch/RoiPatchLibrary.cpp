#include "Crop.cuh"
#include "DinoWeightsAccess.hpp"
#include "Fp8Block.cuh"
#include "HalfEncoder.cuh"
#include "PatchBank.hpp"
#include "PatchBuffers.hpp"
#include "PatchEngineBuilder.hpp"
#include "PatchIndex.hpp"
#include "StageFrame.hpp"
#include "Vectors.cuh"

#include <NvInfer.h>
#include <cuda_fp16.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/core/Tensor.hpp>
#include <inferrt/features/RoiPatchLibrary.hpp>
#include <inferrt/model/ModelFactory.hpp>
#include <inferrt/util/FileManifest.hpp>
#include <inferrt/util/String.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace irt::features {
namespace {

using namespace nvinfer1;
using namespace patch;
namespace fs = std::filesystem;

constexpr const char *kCacheVersion = "roi-patch-v2";

class TrtLogger final : public ILogger
{
public:
    std::string error;

    void log(Severity s, const char *msg) noexcept override
    {
        if (s <= Severity::kERROR)
        {
            try
            {
                error = msg ? msg : "";
            }
            catch (...)
            {
            }
        }
    }
};

struct StreamSyncGuard
{
    cudaStream_t stream;
    bool         done = false;

    ~StreamSyncGuard()
    {
        if (!done && stream)
            cudaStreamSynchronize(stream);
    }
};

std::vector<char> readBinaryFile(const fs::path &path)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed to open file: %s", path.string().c_str());
    const auto sz = in.tellg();
    if (sz <= 0)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Empty file: %s", path.string().c_str());
    std::vector<char> buf(static_cast<size_t>(sz));
    in.seekg(0);
    in.read(buf.data(), sz);
    if (!in)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed to read file: %s", path.string().c_str());
    return buf;
}

void writeBinaryFileAtomic(const fs::path &path, const std::vector<char> &bytes)
{
    if (!path.parent_path().empty())
        fs::create_directories(path.parent_path());
    const auto tmp = path.parent_path() / (path.filename().string() + ".tmp");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed to create file: %s", tmp.string().c_str());
        out.write(bytes.data(), std::streamsize(bytes.size()));
        if (!out)
        {
            std::error_code ec;
            fs::remove(tmp, ec);
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed writing file: %s", path.string().c_str());
        }
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec)
    {
        fs::remove(tmp, ec);
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed finalizing file %s: %s", path.string().c_str(),
                        ec.message().c_str());
    }
}

void validateImageMat(const cv::Mat &im)
{
    const int ch = im.channels();
    if (im.empty() || im.depth() != CV_8U || (ch != 1 && ch != 3 && ch != 4))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected non-empty 8-bit 1/3/4-channel image");
}

float resolveShapeWeight(const RoiPatchConfig &cfg)
{
    if (cfg.shape_weight == -1.0f)
        return defaultRoiPatchShapeWeight(cfg.method);
    if (!std::isfinite(cfg.shape_weight) || cfg.shape_weight < 0.0f || cfg.shape_weight > 1.0f)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "RoiPatchConfig::shape_weight must be -1 or in [0, 1]");
    return cfg.shape_weight;
}

std::string serializePeaksHex(const std::vector<float> &peaks)
{
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (float v : peaks)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        oss << std::setw(8) << bits;
    }
    return oss.str();
}

bool parsePeaksHex(const std::string &hex, std::vector<float> &peaks)
{
    if (hex.size() != 48u * 8u)
        return false;
    peaks.resize(48);
    for (size_t i = 0; i < 48; ++i)
    {
        uint32_t bits = 0;
        try
        {
            bits = static_cast<uint32_t>(std::stoul(hex.substr(i * 8, 8), nullptr, 16));
        }
        catch (...)
        {
            return false;
        }
        std::memcpy(&peaks[i], &bits, sizeof(float));
        if (!std::isfinite(peaks[i]))
            return false;
    }
    return true;
}

uint64_t computeWeightsIdentity(const fs::path &weights_file, const RoiPatchConfig &cfg)
{
    const auto bytes = readBinaryFile(weights_file);
    uint64_t   h     = fingerprint(std::span<const char>(bytes.data(), bytes.size()));
    auto       mix   = [&](const std::string &s)
    {
        h = fingerprint(std::span<const char>(s.data(), s.size()), h);
    };
    mix("|");
    mix(cfg.model_name);
    mix("|");
    mix(roiPatchMethodName(cfg.method));
    mix("|");
    mix(std::to_string(cfg.input_size));
    mix("|");
    mix(model::modelPrecisionName(cfg.precision));
    return h;
}

fs::path cachedEnginePath(const fs::path &weights_file, const RoiPatchConfig &cfg)
{
    const fs::path dir = cfg.cache_dir.empty() ? weights_file.parent_path() : cfg.cache_dir;
    std::string    prec = model::modelPrecisionName(cfg.precision);
    for (char &ch : prec) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    const std::string name = ".roi_patch_" + util::sanitizeFileStem(cfg.model_name) + "_" + prec + "_s"
                           + std::to_string(cfg.input_size) + "_b" + std::to_string(cfg.max_batch) + ".engine";
    return dir / name;
}

util::ManifestEntries buildEngineManifest(const fs::path &weights_file, const RoiPatchConfig &cfg,
                                          const std::string &peaks_hex = "")
{
    const auto            stamp = util::readFileStamp(weights_file);
    util::ManifestEntries entries{
        {"cache_version", kCacheVersion},
        {"weights_file", weights_file.filename().string()},
        {"weights_size", std::to_string(stamp.size)},
        {"weights_mtime_ns", std::to_string(stamp.modified.time_since_epoch().count())},
        {"model_name", cfg.model_name},
        {"precision", model::modelPrecisionName(cfg.precision)},
        {"input_size", std::to_string(cfg.input_size)},
        {"max_batch", std::to_string(cfg.max_batch)},
    };
    if (!peaks_hex.empty())
        entries.emplace_back("calibration_peaks", peaks_hex);
    return entries;
}

struct FrozenBatch
{
    std::unique_ptr<IExecutionContext> ctx;
    cudaGraphExec_t                    graph{nullptr};

    FrozenBatch()                               = default;
    FrozenBatch(const FrozenBatch &)            = delete;
    FrozenBatch &operator=(const FrozenBatch &) = delete;

    ~FrozenBatch()
    {
        if (graph)
            cudaGraphExecDestroy(graph);
    }
};

struct Fp8LocalEncoder
{
    int                         dim{0};
    float                       patch_scale{0.0f};
    float                       eps{1e-5f};
    PatchDeviceBuffer           patch_w, patch_b, special, norm, cos, sin;
    std::array<Fp8BlockParams, 12>    params{};
    std::array<PatchDeviceBuffer, 12> layer_w{};
    std::array<PatchDeviceBuffer, 12> layer_v{};

    void load(const Fp8LocalWeights &w, cudaStream_t stream)
    {
        dim         = w.dim;
        patch_scale = w.patch_scale;
        eps         = w.norm_epsilon;
        auto upload = [&](PatchDeviceBuffer &dst, const void *src, size_t bytes)
        {
            checkGpu(cudaMemcpyAsync(dst.need(bytes), src, bytes, cudaMemcpyHostToDevice, stream));
        };
        upload(patch_w, w.patch_w.data(), w.patch_w.size());
        upload(patch_b, w.patch_b.data(), w.patch_b.size() * sizeof(uint16_t));
        upload(special, w.special.data(), w.special.size() * sizeof(uint16_t));
        upload(norm, w.norm.data(), w.norm.size() * sizeof(float));
        upload(cos, w.rope_cos.data(), w.rope_cos.size() * sizeof(uint16_t));
        upload(sin, w.rope_sin.data(), w.rope_sin.size() * sizeof(uint16_t));
        for (int j = 0; j < 12; ++j)
        {
            params[size_t(j)] = w.params[size_t(j)];
            upload(layer_w[size_t(j)], w.layer_w[size_t(j)].data(), w.layer_w[size_t(j)].size());
            upload(layer_v[size_t(j)], w.layer_v[size_t(j)].data(), w.layer_v[size_t(j)].size() * sizeof(float));
        }
        checkGpu(cudaStreamSynchronize(stream));
    }
};

} // namespace

struct RoiPatchLibrary::Impl
{
    RoiPatchConfig config;
    float          shape_weight{0.0f};
    int            device{0};
    bool           from_weights{false};
    fs::path       source_path;
    uint64_t       engine_fp{0};

    PatchStream stream;
    PatchBank   bank;
    TrtLogger   trt_log;

    // Model specs
    int  d{0};
    int  grid{0};
    int  w{0};
    int  h{0};
    int  min_batch{1};
    int  max_batch{1};
    bool dynamic{false};
    bool packed{false};
    bool fp8_ready{false};

    // Loaded weights & FP8 calibration state
    bool                               has_dino_weights{false};
    irt::model::internal::DinoV3Weights dino_weights;
    std::vector<float>                 calibration_peaks;

    // TensorRT runtime (Stretch / Letterbox)
    std::unique_ptr<IRuntime>          runtime;
    std::unique_ptr<ICudaEngine>       engine;
    std::unique_ptr<IExecutionContext> first_context;
    std::string                        input_name, cls_name, patch_name;
    int                                full_batch_profile{-1};
    PatchDeviceBuffer                  activation;
    std::map<std::string, PatchDeviceBuffer> bindings, float_casts;
    std::map<int, std::unique_ptr<FrozenBatch>> frozen;

    // Native local Crop encoders
    std::unique_ptr<HalfEncoder, decltype(&destroyHalfEncoder)> half_encoder{nullptr, destroyHalfEncoder};
    std::unique_ptr<Fp8LocalEncoder>                            fp8_local;

    // Reusable staging & batch scratch buffers (all GPU/pinned allocations inside PatchBuffers owners)
    PatchPinnedBuffer upload, segment_upload, area_upload, crop_host_upload;
    PatchDeviceBuffer src_dev, tiles_dev, area_dev, mask_weights_dev, acc_dev;
    PatchDeviceBuffer crop_px_dev, emb_dev, a_dev, b_dev, ws_dev, seg_dev, out_cls_dev, out_patch_dev;
    PatchDeviceBuffer coarse_dev, quant_dev, valid_dev;
    std::vector<uint8_t>  host_pixels, host_area;
    std::vector<float>    host_weights;
    std::vector<Hit>      host_hits;

    ~Impl()
    {
        cudaSetDevice(device);
        if (stream.s)
            cudaStreamSynchronize(stream.s);
        frozen.clear();
        first_context.reset();
        engine.reset();
        runtime.reset();
        half_encoder.reset();
        fp8_local.reset();
    }

    void validateConfig(const fs::path &model_file, const RoiPatchConfig &cfg, int dev)
    {
        if (!fs::is_regular_file(model_file))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Model or weights file not found: %s",
                            model_file.string().c_str());

        if (cfg.method != RoiPatchMethod::Stretch && cfg.method != RoiPatchMethod::Letterbox
            && cfg.method != RoiPatchMethod::Crop)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid RoiPatchMethod");

        shape_weight = resolveShapeWeight(cfg);

        if (cfg.max_batch < 1 || cfg.max_batch > 50)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "RoiPatchConfig::max_batch must be in [1, 50]");

        if (cfg.max_calibration_samples < 1)
            throw Exception(Status::ERROR_INVALID_ARGUMENT,
                            "RoiPatchConfig::max_calibration_samples must be >= 1");

        if (cfg.preprocess_backend != PreprocessBackend::CPU && cfg.preprocess_backend != PreprocessBackend::CUDA)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "RoiPatchLibrary supports CPU or CUDA preprocess");

        if (cfg.calibration_mode != RoiPatchCalibrationMode::Sampled
            && cfg.calibration_mode != RoiPatchCalibrationMode::All)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid RoiPatchCalibrationMode");

        from_weights = model::isModelWeightsFile(model_file);
        if (!from_weights)
        {
            if (cfg.method == RoiPatchMethod::Crop)
                throw Exception(Status::ERROR_INVALID_ARGUMENT,
                                "RoiPatchMethod::Crop requires weights file (.wts/.safetensors/.pt/.pth)");
            return;
        }

        if (cfg.method == RoiPatchMethod::Crop)
        {
            if (cfg.precision == model::ModelPrecision::FP32)
                throw Exception(Status::ERROR_INVALID_ARGUMENT,
                                "RoiPatchMethod::Crop supports FP16 or FP8 only (FP32 is unsupported)");
            if (!model::internal::isDinoV3PatchBackbone(cfg.model_name))
                throw Exception(Status::ERROR_NOT_IMPLEMENTED,
                                "RoiPatchMethod::Crop requires dinov3_vits16 or dinov3_vitb16, got: %s",
                                cfg.model_name.c_str());
        }
        else
        {
            if (cfg.input_size <= 0 || cfg.input_size % 16 != 0)
                throw Exception(Status::ERROR_INVALID_ARGUMENT,
                                "RoiPatchConfig::input_size must be a positive multiple of 16, got %d",
                                cfg.input_size);
        }

        if (cfg.precision == model::ModelPrecision::FP8)
        {
            if (!fp8FusedSupported())
                throw Exception(Status::ERROR_NOT_IMPLEMENTED,
                                "FP8 ROI inference requires CUDA >= 12.8 and CUTLASS SM89+ fused blocks");
            if (!model::internal::isDinoV3PatchBackbone(cfg.model_name))
                throw Exception(Status::ERROR_NOT_IMPLEMENTED,
                                "FP8 ROI inference requires dinov3_vits16 or dinov3_vitb16, got: %s",
                                cfg.model_name.c_str());
            if (cfg.method != RoiPatchMethod::Crop)
            {
                const int patches = (cfg.input_size / 16) * (cfg.input_size / 16);
                if (patches + 5 > 77)
                    throw Exception(Status::ERROR_INVALID_ARGUMENT,
                                    "FP8 fused square engine requires (input_size/16)^2 + 5 <= 77, got input_size=%d",
                                    cfg.input_size);
            }
            checkGpu(cudaSetDevice(dev));
            cudaDeviceProp prop{};
            checkGpu(cudaGetDeviceProperties(&prop, dev));
            if (prop.major * 10 + prop.minor < 89)
                throw Exception(Status::ERROR_NOT_IMPLEMENTED, "FP8 ROI inference requires SM89+ GPU");
        }
        else if (cfg.precision != model::ModelPrecision::FP16 && cfg.precision != model::ModelPrecision::FP32)
        {
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Unsupported RoiPatchConfig::precision");
        }
        else if (!model::internal::isDinoV3PatchBackbone(cfg.model_name)
                 && !model::isSupportedModel(cfg.model_name))
        {
            throw Exception(Status::ERROR_NOT_IMPLEMENTED, "Unsupported ROI patch model: %s", cfg.model_name.c_str());
        }
    }

    void checkInputTensorContract(const std::string &name, const Dims &sh, DataType dt) const
    {
        if (config.precision == model::ModelPrecision::FP8 || (!from_weights && dt == DataType::kFP8))
        {
            const int side = from_weights ? config.input_size : int(std::sqrt(double(sh.d[1]))) * 16;
            const int expected_p = (side / 16) * (side / 16);
            if (name != "roi_p16" || dt != DataType::kFP8 || sh.nbDims != 3 || sh.d[1] != expected_p
                || sh.d[2] != 768)
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected FP8 packed engine input roi_p16");
        }
        else if (name == "roi_halfpatch")
        {
            if (dt != DataType::kHALF || sh.nbDims != 3 || sh.d[1] <= 0 || sh.d[2] != 768)
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid roi_halfpatch tensor contract");
        }
        else
        {
            if (sh.nbDims != 4 || sh.d[1] != 3 || sh.d[2] != sh.d[3] || sh.d[2] <= 0 || sh.d[2] % 16 != 0)
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected square NCHW patch input divisible by 16");
        }
    }

    void deserializeSquareEngine(const std::vector<char> &blob)
    {
        frozen.clear();
        first_context.reset();
        engine.reset();
        runtime.reset();
        bindings.clear();
        float_casts.clear();
        input_name.clear();
        cls_name.clear();
        patch_name.clear();
        full_batch_profile = -1;

        runtime.reset(createInferRuntime(trt_log));
        if (!runtime)
            throw Exception(Status::ERROR_DEVICE, "Failed to create TensorRT runtime");
        if (fp8FusedSupported())
            registerFp8Blocks(runtime->getPluginRegistry());

        engine.reset(runtime->deserializeCudaEngine(blob.data(), blob.size()));
        if (!engine)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed to deserialize TensorRT engine: %s",
                            trt_log.error.c_str());

        const size_t act_bytes = engine->getDeviceMemorySizeV2();
        activation.need(act_bytes);
        std::unique_ptr<IExecutionContext> probe(
            engine->createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED));
        if (!probe)
            throw Exception(Status::ERROR_DEVICE, "Failed to create TensorRT execution context");

        min_batch = 1;
        max_batch = 1;
        dynamic   = false;
        packed    = false;

        for (int i = 0; i < engine->getNbIOTensors(); ++i)
        {
            const std::string n  = engine->getIOTensorName(i);
            const Dims        sh = engine->getTensorShape(n.c_str());
            if (engine->getTensorIOMode(n.c_str()) == nvinfer1::TensorIOMode::kINPUT)
            {
                if (!input_name.empty())
                    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Engine must have a single input");
                const DataType dt = engine->getTensorDataType(n.c_str());
                checkInputTensorContract(n, sh, dt);
                packed          = (dt == DataType::kFP8) || (n == "roi_halfpatch");
                const int tiles = packed ? int(std::sqrt(double(sh.d[1]))) : 0;
                if (packed && tiles * tiles != sh.d[1])
                    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Packed input patches must form a square grid");
                input_name = n;
                h          = packed ? tiles * 16 : int(sh.d[2]);
                w          = packed ? tiles * 16 : int(sh.d[3]);
                dynamic    = sh.d[0] < 0;
                auto prof  = [&](OptProfileSelector sel)
                {
                    return dynamic ? int(engine->getProfileShape(n.c_str(), 0, sel).d[0]) : int(sh.d[0]);
                };
                min_batch = prof(OptProfileSelector::kMIN);
                max_batch = std::max(min_batch, std::min(config.max_batch, prof(OptProfileSelector::kMAX)));
            }
            else if (sh.nbDims == 3 && n.find("patch") != std::string::npos)
            {
                patch_name = n;
            }
            else if (sh.nbDims == 2 && (cls_name.empty() || n.find("cls") != std::string::npos))
            {
                cls_name = n;
            }
        }

        if (input_name.empty() || cls_name.empty() || patch_name.empty() || min_batch <= 0)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Unrecognized patch engine I/O tensors");

        if (dynamic && config.method == RoiPatchMethod::Letterbox
            && config.precision == model::ModelPrecision::FP16 && max_batch == 50 && !packed)
        {
            for (int p = 1; p < engine->getNbOptimizationProfiles(); ++p)
            {
                const auto lo = engine->getProfileShape(input_name.c_str(), p, OptProfileSelector::kMIN);
                const auto hi = engine->getProfileShape(input_name.c_str(), p, OptProfileSelector::kMAX);
                if (lo.nbDims == 4 && hi.nbDims == 4 && lo.d[0] == 50 && hi.d[0] == 50 && lo.d[1] == 3
                    && hi.d[1] == 3 && lo.d[2] == h && hi.d[2] == h && lo.d[3] == w && hi.d[3] == w)
                {
                    full_batch_profile = p;
                    break;
                }
            }
        }

        if (dynamic)
        {
            const Dims shape = packed ? Dims(Dims3{max_batch, (h / 16) * (w / 16), 768}) : Dims(Dims4{max_batch, 3, h, w});
            if (!probe->setInputShape(input_name.c_str(), shape))
                throw Exception(Status::ERROR_DEVICE, "Failed to bind max_batch shape on engine");
        }

        d          = int(probe->getTensorShape(cls_name.c_str()).d[1]);
        const auto psh = probe->getTensorShape(patch_name.c_str());
        grid       = int(std::sqrt(double(psh.d[1])));
        if (d <= 0 || grid <= 0 || grid * grid != psh.d[1] || psh.d[2] != d)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid CLS / patch output dimensions");

        for (int i = 0; i < engine->getNbIOTensors(); ++i)
        {
            const std::string n  = engine->getIOTensorName(i);
            const Dims        sh = probe->getTensorShape(n.c_str());
            size_t            vol = 1;
            for (int k = 0; k < sh.nbDims; ++k)
            {
                if (sh.d[k] <= 0)
                    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Unresolved engine tensor dim");
                vol *= size_t(sh.d[k]);
            }
            const DataType type = engine->getTensorDataType(n.c_str());
            if (!((type == DataType::kHALF || type == DataType::kFLOAT
                   || (packed && n == input_name && type == DataType::kFP8))
                  && engine->getTensorFormat(n.c_str()) == TensorFormat::kLINEAR))
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Unsupported tensor type/format in engine");
            const size_t elem = (type == DataType::kHALF) ? 2u : (type == DataType::kFP8 ? 1u : 4u);
            bindings[n].need(vol * elem);
        }

        first_context = std::move(probe);
    }

    void loadOrBuild(const fs::path &model_file, const RoiPatchConfig &cfg, int dev)
    {
        config = cfg;
        device = dev;
        source_path = model_file;
        checkGpu(cudaSetDevice(device));
        validateConfig(model_file, cfg, dev);

        if (!from_weights)
        {
            const auto blob = readBinaryFile(model_file);
            deserializeSquareEngine(blob);
            engine_fp = fingerprint(std::span<const char>(blob.data(), blob.size()));
            fp8_ready = true;
            bank.configure(device, d, config.precision == model::ModelPrecision::FP8, shape_weight > 0.0f);
            return;
        }

        if (config.precision == model::ModelPrecision::FP8 || config.method == RoiPatchMethod::Crop
            || (model::internal::isDinoV3PatchBackbone(config.model_name)
                && config.precision == model::ModelPrecision::FP16))
        {
            dino_weights     = model::internal::loadDinoV3Weights(model_file, config.model_name);
            has_dino_weights = true;
            d                = dino_weights.embed_dim;
        }

        if (config.precision == model::ModelPrecision::FP8)
        {
            engine_fp = computeWeightsIdentity(model_file, config);
            bank.configure(device, d, true, shape_weight > 0.0f);
            if (config.method == RoiPatchMethod::Crop)
            {
                w         = 1;
                h         = 1;
                max_batch = config.max_batch;
                fp8_ready = false;
                return;
            }
            const auto eng_path = cachedEnginePath(model_file, config);
            const auto man_path = util::manifestPathForDataFile(eng_path);
            if (fs::is_regular_file(eng_path) && fs::is_regular_file(man_path))
            {
                const auto manifest = util::loadJsonManifest(man_path);
                if (util::manifestMatches(manifest, buildEngineManifest(model_file, config)))
                {
                    auto it = manifest.find("calibration_peaks");
                    std::vector<float> cached_peaks;
                    if (it != manifest.end() && parsePeaksHex(it->second, cached_peaks))
                    {
                        const auto blob = readBinaryFile(eng_path);
                        deserializeSquareEngine(blob);
                        calibration_peaks = std::move(cached_peaks);
                        fp8_ready         = true;
                        return;
                    }
                }
            }
            w         = config.input_size;
            h         = config.input_size;
            max_batch = config.max_batch;
            fp8_ready = false;
            return;
        }

        if (config.method == RoiPatchMethod::Crop)
        {
            w            = 1;
            h            = 1;
            max_batch    = config.max_batch;
            packed       = false;
            engine_fp    = computeWeightsIdentity(model_file, config);
            half_encoder.reset(createHalfEncoder(d, stream.s, packHalfEncoderWeights(dino_weights, 0)));
            fp8_ready    = true;
            bank.configure(device, d, false, shape_weight > 0.0f);
            return;
        }

        // Stretch / Letterbox with FP16 or FP32
        const auto        eng_path = cachedEnginePath(model_file, config);
        const auto        man_path = util::manifestPathForDataFile(eng_path);
        const auto        expected = buildEngineManifest(model_file, config);
        std::vector<char> blob;
        bool              hit = false;
        if (fs::is_regular_file(eng_path) && fs::is_regular_file(man_path))
        {
            const auto manifest = util::loadJsonManifest(man_path);
            if (util::manifestMatches(manifest, expected))
            {
                blob = readBinaryFile(eng_path);
                hit  = true;
            }
        }
        if (!hit)
        {
            blob = has_dino_weights
                     ? buildFp16PackedEngine(dino_weights, config.input_size, config.max_batch, device)
                     : buildStandardEngine(model_file, config, device);
            writeBinaryFileAtomic(eng_path, blob);
            util::writeJsonManifest(man_path, expected);
        }
        deserializeSquareEngine(blob);
        engine_fp = fingerprint(std::span<const char>(blob.data(), blob.size()));
        fp8_ready = true;
        bank.configure(device, d, false, shape_weight > 0.0f);
    }

    void materializeFp8FromPeaks(const std::vector<float> &peaks)
    {
        if (peaks.size() != 48)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "FP8 calibration requires 48 peak floats");
        if (!has_dino_weights)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Loaded DINOv3 weights required to materialize FP8 engine");

        Fp8CalibrationData cal{};
        std::copy_n(peaks.data(), 48, cal.peaks.data());

        if (config.method == RoiPatchMethod::Crop)
        {
            auto enc = std::make_unique<Fp8LocalEncoder>();
            enc->load(packFp8LocalWeights(dino_weights, cal), stream.s);
            fp8_local         = std::move(enc);
            calibration_peaks = peaks;
            fp8_ready         = true;
            return;
        }

        const auto        eng_path  = cachedEnginePath(source_path, config);
        const auto        man_path  = util::manifestPathForDataFile(eng_path);
        const std::string peaks_hex = serializePeaksHex(peaks);
        const auto        expected  = buildEngineManifest(source_path, config, peaks_hex);
        std::vector<char> blob;
        bool              hit = false;
        if (fs::is_regular_file(eng_path) && fs::is_regular_file(man_path))
        {
            const auto manifest = util::loadJsonManifest(man_path);
            if (util::manifestMatches(manifest, expected))
            {
                blob = readBinaryFile(eng_path);
                hit  = true;
            }
        }
        if (!hit)
        {
            blob = buildFp8FusedEngine(dino_weights, cal, config.input_size, config.max_batch, device);
            writeBinaryFileAtomic(eng_path, blob);
            util::writeJsonManifest(man_path, expected);
        }
        deserializeSquareEngine(blob);
        calibration_peaks = peaks;
        fp8_ready         = true;
    }

    void calibrate(const std::vector<RoiPatchCalibrationFrame> &frames)
    {
        if (config.precision != model::ModelPrecision::FP8 || fp8_ready)
            return;
        if (!has_dino_weights)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "FP8 calibration requires weights file initialization");

        struct CalEntry
        {
            size_t frame_idx;
            Meta   meta;
        };
        struct FrameData
        {
            std::vector<Meta>    metas;
            std::vector<uint8_t> masks;
        };

        std::vector<FrameData> frame_data(frames.size());
        std::vector<CalEntry>  all;
        const cv::Size         dst_sz = (config.method == RoiPatchMethod::Crop)
                                            ? cv::Size{1, 1}
                                            : cv::Size{config.input_size, config.input_size};
        for (size_t fi = 0; fi < frames.size(); ++fi)
        {
            validateImageMat(frames[fi].image);
            for (const auto &item : frames[fi].items)
            {
                Meta m{};
                if (buildGeometry(item, frames[fi].image.size(), dst_sz, m, frame_data[fi].masks))
                {
                    if (config.method == RoiPatchMethod::Letterbox)
                        applyLetterbox(m, config.input_size);
                    all.push_back({fi, m});
                }
            }
        }

        if (all.empty())
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "FP8 calibration requires at least one valid ROI");

        std::vector<CalEntry> selected;
        if (config.calibration_mode == RoiPatchCalibrationMode::Sampled
            && all.size() > size_t(config.max_calibration_samples))
        {
            const size_t target = size_t(config.max_calibration_samples);
            selected.reserve(target);
            for (size_t i = 0; i < target; ++i)
                selected.push_back(all[(i * all.size()) / target]);
        }
        else
        {
            selected = std::move(all);
        }

        checkGpu(cudaSetDevice(device));
        const int fixed_grid = (config.method == RoiPatchMethod::Crop) ? 0 : (config.input_size / 16);
        std::unique_ptr<HalfEncoder, decltype(&destroyHalfEncoder)> probe_enc(
            createHalfEncoder(d, stream.s, packHalfEncoderWeights(dino_weights, fixed_grid)), destroyHalfEncoder);

        PatchDeviceBuffer peaks_dev;
        auto             *d_peaks = peaks_dev.as<float>(48);
        checkGpu(cudaMemsetAsync(d_peaks, 0, 48 * sizeof(float), stream.s));

        // Regroup selected ROIs per frame to reuse source uploads.
        std::vector<std::vector<Meta>> per_frame_metas(frames.size());
        for (const auto &e : selected) per_frame_metas[e.frame_idx].push_back(e.meta);

        StreamSyncGuard sync{stream.s};
        for (size_t fi = 0; fi < frames.size(); ++fi)
        {
            auto &ms = per_frame_metas[fi];
            if (ms.empty())
                continue;
            const auto &im    = frames[fi].image;
            const auto &polys = frame_data[fi].masks;
            const size_t mb   = ms.size() * sizeof(Meta);
            const size_t off  = mb + polys.size();
            auto        *dev  = stageFrame(im, ms, polys, dst_sz.width, dst_sz.height, upload, src_dev, stream.s);
            auto        *dm   = reinterpret_cast<Meta *>(dev);
            auto        *mask_ptr = polys.empty() ? nullptr : (dev + mb);
            auto        *px_src   = dev + off;
            const int    pitch    = im.cols * im.channels();

            if (config.method != RoiPatchMethod::Crop)
            {
                const int np        = fixed_grid * fixed_grid;
                const int seq       = np + 5;
                const int chunk_cap = std::max(1, 4096 / seq);
                for (size_t start = 0; start < ms.size(); start += size_t(chunk_cap))
                {
                    const int n = int(std::min(size_t(chunk_cap), ms.size() - start));
                    std::vector<int2> host_segs(size_t(n), int2{});
                    for (int j = 0; j < n; ++j) host_segs[size_t(j)] = make_int2(j * seq, seq);
                    auto *d_seg = seg_dev.as<int2>(size_t(n));
                    checkGpu(cudaMemcpyAsync(d_seg, host_segs.data(), size_t(n) * sizeof(int2), cudaMemcpyHostToDevice,
                                             stream.s));
                    auto *d_px = crop_px_dev.need(size_t(n) * np * 768 * 2);
                    cropDirect(px_src, im.cols, im.rows, pitch, im.channels(), dm + start, mask_ptr, n,
                               config.input_size, config.input_size, d_px, 1, true, fixed_grid, nullptr,
                               config.method == RoiPatchMethod::Letterbox, stream.s);
                    auto *d_emb = emb_dev.need(size_t(n) * np * d * 2);
                    const int n32 = seq <= 32 ? n : 0;
                    const int n64 = (seq > 32 && seq <= 64) ? n : 0;
                    measureHalfPeaks(probe_enc.get(), n * seq, n, n * np, n32, n64, d_seg, d_px, d_emb, d_peaks, true);
                    checkGpu(cudaStreamSynchronize(stream.s));
                }
            }
            else
            {
                std::map<int, std::vector<CropTile>> buckets;
                for (int j = 0; j < int(ms.size()); ++j)
                {
                    const auto layout = computeTileLayout(ms[size_t(j)]);
                    for (int k = 0; k < layout.parts; ++k) buckets[layout.width].push_back({j, k, layout.parts});
                }
                std::vector<CropTile> list;
                std::vector<int>      widths;
                for (const auto &grp : buckets)
                {
                    list.insert(list.end(), grp.second.begin(), grp.second.end());
                    widths.insert(widths.end(), grp.second.size(), grp.first);
                }
                auto *d_tiles = tiles_dev.as<CropTile>(list.size());
                checkGpu(cudaMemcpyAsync(d_tiles, list.data(), list.size() * sizeof(CropTile), cudaMemcpyHostToDevice,
                                         stream.s));
                auto *host_segs = reinterpret_cast<int2 *>(segment_upload.reserve(list.size() * sizeof(int2)));
                int   row       = 0;
                for (size_t idx = 0; idx < list.size(); ++idx)
                {
                    const int seq = 3 * widths[idx] / 16 + 5;
                    if (row + seq > 4096)
                        row = 0;
                    host_segs[idx] = make_int2(row, seq);
                    row += seq;
                }
                auto *d_segs = seg_dev.as<int2>(list.size());
                checkGpu(cudaMemcpyAsync(d_segs, host_segs, list.size() * sizeof(int2), cudaMemcpyHostToDevice, stream.s));
                for (size_t first = 0; first < list.size();)
                {
                    size_t end = first;
                    int    rows = 0, patches = 0, n32 = 0, n64 = 0;
                    while (end < list.size())
                    {
                        const int np  = widths[end] / 16 * 3;
                        const int seq = np + 5;
                        if (rows + seq > 4096)
                            break;
                        rows += seq;
                        patches += np;
                        n32 += seq <= 32 ? 1 : 0;
                        n64 += (seq > 32 && seq <= 64) ? 1 : 0;
                        ++end;
                    }
                    auto *d_px = crop_px_dev.need(size_t(patches) * 768 * 2);
                    auto *d_mw = mask_weights_dev.as<float>(size_t(patches));
                    int   pi   = 0;
                    for (size_t j = first; j < end;)
                    {
                        size_t k = j + 1;
                        while (k < end && widths[k] == widths[j]) ++k;
                        localInput(px_src, im.cols, im.rows, pitch, im.channels(), dm, mask_ptr, d_tiles + j, int(k - j),
                                   widths[j], static_cast<char *>(d_px) + size_t(pi) * 768 * 2, false, d_mw + pi,
                                   stream.s);
                        pi += int(k - j) * widths[j] / 16 * 3;
                        j = k;
                    }
                    auto *d_emb = emb_dev.need(size_t(patches) * d * 2);
                    measureHalfPeaks(probe_enc.get(), rows, int(end - first), patches, n32, n64, d_segs + first, d_px,
                                     d_emb, d_peaks, false);
                    first = end;
                }
                checkGpu(cudaStreamSynchronize(stream.s));
            }
        }
        std::vector<float> host_peaks(48, 0.0f);
        checkGpu(cudaMemcpyAsync(host_peaks.data(), d_peaks, 48 * sizeof(float), cudaMemcpyDeviceToHost, stream.s));
        checkGpu(cudaStreamSynchronize(stream.s));
        sync.done = true;

        materializeFp8FromPeaks(host_peaks);
    }

    float *fpOutput(const std::string &name)
    {
        return static_cast<float *>(
            (engine->getTensorDataType(name.c_str()) == DataType::kHALF ? float_casts : bindings)[name].data());
    }

    void castOutputToFloat(const std::string &name, size_t count)
    {
        if (engine->getTensorDataType(name.c_str()) == DataType::kHALF)
            halfToFloat(bindings[name].data(), float_casts[name].as<float>(count), count, stream.s);
    }

    void inferFrozen(int b)
    {
        auto it = frozen.find(b);
        if (it != frozen.end())
        {
            const cudaError_t err = cudaGraphLaunch(it->second->graph, stream.s);
            if (err != cudaSuccess)
            {
                cudaStreamSynchronize(stream.s);
                frozen.erase(it);
                checkGpu(err);
            }
            return;
        }

        auto next = std::make_unique<FrozenBatch>();
        next->ctx = std::move(first_context);
        if (!next->ctx)
            next->ctx.reset(engine->createExecutionContext(ExecutionContextAllocationStrategy::kUSER_MANAGED));
        if (!next->ctx)
            throw Exception(Status::ERROR_DEVICE, "Failed to create TensorRT execution context");

        auto &cx = *next->ctx;
        if (b == 50 && full_batch_profile >= 0)
        {
            if (!cx.setOptimizationProfileAsync(full_batch_profile, stream.s))
                throw Exception(Status::ERROR_DEVICE, "Failed setting full-batch Letterbox profile");
        }
        cx.setDeviceMemoryV2(activation.data(), activation.capacity());
        cx.setNvtxVerbosity(ProfilingVerbosity::kNONE);
        if (dynamic)
        {
            const Dims shape = packed ? Dims(Dims3{b, (h / 16) * (w / 16), 768}) : Dims(Dims4{b, 3, h, w});
            if (!cx.setInputShape(input_name.c_str(), shape))
                throw Exception(Status::ERROR_DEVICE, "Failed to set dynamic batch shape");
        }
        for (const auto &kv : bindings)
        {
            if (!cx.setTensorAddress(kv.first.c_str(), kv.second.data()))
                throw Exception(Status::ERROR_DEVICE, "Failed to bind TensorRT I/O address");
        }
        if (!cx.enqueueV3(stream.s))
            throw Exception(Status::ERROR_DEVICE, "TensorRT enqueueV3 failed: %s", trt_log.error.c_str());

        const cudaError_t begin = cudaStreamBeginCapture(stream.s, cudaStreamCaptureModeThreadLocal);
        cudaGraph_t       graph = nullptr;
        if (begin != cudaSuccess)
        {
            cudaStreamSynchronize(stream.s);
            checkGpu(begin);
        }
        const bool        ok   = cx.enqueueV3(stream.s);
        const cudaError_t end  = cudaStreamEndCapture(stream.s, &graph);
        const cudaError_t inst = (ok && end == cudaSuccess && graph)
                                   ? cudaGraphInstantiate(&next->graph, graph, nullptr, nullptr, 0)
                                   : cudaErrorInvalidValue;
        if (graph)
            cudaGraphDestroy(graph);
        if (!ok || end != cudaSuccess || inst != cudaSuccess)
        {
            cudaStreamSynchronize(stream.s);
            if (!ok)
                throw Exception(Status::ERROR_DEVICE, "TensorRT CUDA Graph capture failed: %s", trt_log.error.c_str());
            checkGpu(end);
            checkGpu(inst);
        }
        frozen.emplace(b, std::move(next));
    }

    template<class ConsumeFn>
    void runCropBatches(const cv::Mat &im, const std::vector<RoiFeatureItem> &items, ConsumeFn &&consume)
    {
        const bool is_fp8    = (config.precision == model::ModelPrecision::FP8);
        const bool has_area  = shape_weight > 0.0f;
        const int  stride    = bank.stride();
        const size_t elem    = is_fp8 ? 1u : 2u;

        std::vector<Meta>    ms;
        std::vector<uint8_t> masks;
        ms.reserve(items.size());
        for (const auto &item : items)
        {
            Meta m{};
            buildGeometry(item, im.size(), {1, 1}, m, masks);
            ms.push_back(m);
        }
        if (ms.empty())
            return;

        const size_t mb       = ms.size() * sizeof(Meta);
        const size_t offset   = mb + masks.size();
        const int    pitch    = (config.preprocess_backend == PreprocessBackend::CUDA) ? (im.cols * im.channels()) : 0;
        uint8_t     *staged_dev = nullptr;
        Meta        *dm_base    = nullptr;
        uint8_t     *mask_dev   = nullptr;
        uint8_t     *pix_dev    = nullptr;

        StreamSyncGuard sync{stream.s};
        if (config.preprocess_backend == PreprocessBackend::CUDA)
        {
            staged_dev = stageFrame(im, ms, masks, 1, 1, upload, src_dev, stream.s);
            dm_base    = reinterpret_cast<Meta *>(staged_dev);
            mask_dev   = masks.empty() ? nullptr : (staged_dev + mb);
            pix_dev    = staged_dev + offset;
        }
        else
        {
            dm_base = src_dev.as<Meta>(ms.size());
            checkGpu(cudaMemcpyAsync(dm_base, ms.data(), mb, cudaMemcpyHostToDevice, stream.s));
        }

        for (size_t first = 0; first < ms.size(); first += size_t(max_batch))
        {
            const int n = int(std::min(size_t(max_batch), ms.size() - first));
            std::map<int, std::vector<CropTile>> buckets;
            for (int j = 0; j < n; ++j)
            {
                const auto layout = computeTileLayout(ms[first + size_t(j)]);
                for (int k = 0; k < layout.parts; ++k) buckets[layout.width].push_back({j, k, layout.parts});
            }
            std::vector<CropTile> list;
            std::vector<int>      widths;
            for (const auto &grp : buckets)
            {
                list.insert(list.end(), grp.second.begin(), grp.second.end());
                widths.insert(widths.end(), grp.second.size(), grp.first);
            }

            auto *d_tiles = tiles_dev.as<CropTile>(list.size());
            checkGpu(cudaMemcpyAsync(d_tiles, list.data(), list.size() * sizeof(CropTile), cudaMemcpyHostToDevice, stream.s));
            auto *acc = acc_dev.as<float>(size_t(n) * 17 * d);
            checkGpu(cudaMemsetAsync(acc, 0, size_t(n) * 17 * d * sizeof(float), stream.s));

            uint8_t *area_ptr = nullptr;
            if (has_area)
            {
                area_ptr = area_dev.as<uint8_t>(size_t(n) * 16);
                if (config.preprocess_backend == PreprocessBackend::CUDA)
                {
                    shapeCoverage(dm_base + first, mask_dev, n, im.cols, im.rows, 1, 1, area_ptr, stream.s);
                }
                else
                {
                    host_area.resize(size_t(n) * 16);
                    shapeCoverageHost(ms.data() + first, masks.data(), n, im.cols, im.rows, 1, 1, host_area.data());
                    auto *staged_area = area_upload.reserve(host_area.size());
                    std::memcpy(staged_area, host_area.data(), host_area.size());
                    checkGpu(cudaMemcpyAsync(area_ptr, staged_area, host_area.size(), cudaMemcpyHostToDevice, stream.s));
                }
            }

            auto *host_segs = reinterpret_cast<int2 *>(segment_upload.reserve(list.size() * sizeof(int2)));
            int   row       = 0;
            for (size_t idx = 0; idx < list.size(); ++idx)
            {
                const int seq = 3 * widths[idx] / 16 + 5;
                if (row + seq > 4096)
                    row = 0;
                host_segs[idx] = make_int2(row, seq);
                row += seq;
            }
            auto *d_segs = seg_dev.as<int2>(list.size());
            checkGpu(cudaMemcpyAsync(d_segs, host_segs, list.size() * sizeof(int2), cudaMemcpyHostToDevice, stream.s));

            for (size_t c_first = 0; c_first < list.size();)
            {
                size_t c_end = c_first;
                int    rows = 0, patches = 0, n32 = 0, n64 = 0;
                while (c_end < list.size())
                {
                    const int np  = widths[c_end] / 16 * 3;
                    const int seq = np + 5;
                    if (rows + seq > 4096)
                        break;
                    rows += seq;
                    patches += np;
                    n32 += seq <= 32 ? 1 : 0;
                    n64 += (seq > 32 && seq <= 64) ? 1 : 0;
                    ++c_end;
                }
                const int nt = int(c_end - c_first);
                auto     *px = crop_px_dev.need(size_t(patches) * 768 * elem);
                auto     *mw = mask_weights_dev.as<float>(size_t(patches));

                if (config.preprocess_backend == PreprocessBackend::CPU)
                {
                    if (c_first > 0)
                        checkGpu(cudaStreamSynchronize(stream.s));
                    host_pixels.resize(size_t(patches) * 768 * elem);
                    host_weights.resize(size_t(patches));
                    int pi = 0;
                    for (size_t j = c_first; j < c_end;)
                    {
                        size_t k = j + 1;
                        while (k < c_end && widths[k] == widths[j]) ++k;
                        localInputHost(im.data, im.cols, im.rows, im.step, im.channels(), ms.data() + first, masks.data(),
                                       list.data() + j, int(k - j), widths[j],
                                       host_pixels.data() + size_t(pi) * 768 * elem, is_fp8, host_weights.data() + pi);
                        pi += int(k - j) * widths[j] / 16 * 3;
                        j = k;
                    }
                    checkGpu(cudaMemcpyAsync(px, host_pixels.data(), host_pixels.size(), cudaMemcpyHostToDevice,
                                             stream.s));
                    checkGpu(cudaMemcpyAsync(mw, host_weights.data(), host_weights.size() * sizeof(float),
                                             cudaMemcpyHostToDevice, stream.s));
                }
                else
                {
                    int pi = 0;
                    for (size_t j = c_first; j < c_end;)
                    {
                        size_t k = j + 1;
                        while (k < c_end && widths[k] == widths[j]) ++k;
                        localInput(pix_dev, im.cols, im.rows, pitch, im.channels(), dm_base + first, mask_dev,
                                   d_tiles + j, int(k - j), widths[j],
                                   static_cast<char *>(px) + size_t(pi) * 768 * elem, is_fp8, mw + pi, stream.s);
                        pi += int(k - j) * widths[j] / 16 * 3;
                        j = k;
                    }
                }

                auto *ep = emb_dev.need(size_t(patches) * d * 2);
                auto *co = out_cls_dev.as<float>(size_t(nt) * d);
                auto *po = out_patch_dev.as<float>(size_t(patches) * d);
                if (is_fp8)
                {
                    const auto &le  = *fp8_local;
                    const void *pp[] = {px, le.patch_w.data(), le.patch_b.data()};
                    if (runFp8Patch(le.patch_scale, patches, d, pp, ep, stream.s))
                        throw Exception(Status::ERROR_DEVICE, "Local FP8 patch projection failed");
                    void *x  = a_dev.need(size_t(rows) * d * 2);
                    void *y  = b_dev.need(size_t(rows) * d * 2);
                    void *ws = ws_dev.need(fp8BlockScratchBytes(rows, d));
                    tokensJoin(ep, le.special.data(), d_segs + c_first, nt, d, x, stream.s);
                    for (int layer = 0; layer < 12; ++layer)
                    {
                        const void *in[] = {x, le.cos.data(), le.sin.data(), le.layer_w[size_t(layer)].data(),
                                            le.layer_v[size_t(layer)].data()};
                        if (runFp8LocalRows(le.params[size_t(layer)], nt, rows, d, in, y, ws, stream.s,
                                            d_segs + c_first, n32, n64))
                            throw Exception(Status::ERROR_DEVICE, "Local FP8 fused block failed");
                        std::swap(x, y);
                    }
                    tokensSplit(x, d_segs + c_first, nt, d, static_cast<const float *>(le.norm.data()), le.eps, co, po,
                                stream.s);
                }
                else
                {
                    encodeHalf(half_encoder.get(), rows, nt, patches, n32, n64, d_segs + c_first, px, ep, co, po);
                }

                const auto *dm_batch = dm_base + first;
                int         pi       = 0;
                for (size_t j = c_first; j < c_end;)
                {
                    size_t k = j + 1;
                    while (k < c_end && widths[k] == widths[j]) ++k;
                    localPool(co + (j - c_first) * d, po + size_t(pi) * d, mw + pi, dm_batch, d_tiles + j,
                              int(k - j), widths[j], d, acc, stream.s);
                    pi += int(k - j) * widths[j] / 16 * 3;
                    j = k;
                }
                c_first = c_end;
            }

            const size_t row_bytes = size_t(stride) * elem;
            Vectors      out{coarse_dev.need(size_t(n) * row_bytes),
                        quant_dev.need(size_t(n) * 16u * row_bytes),
                        valid_dev.as<uint8_t>(size_t(n) * 16u),
                        stride,
                        16,
                        is_fp8,
                        area_ptr};
            localFinish(acc, n, d, out, stream.s);
            checkGpu(cudaPeekAtLastError());
            consume(out, first, n, stream.s);
            checkGpu(cudaStreamSynchronize(stream.s));
        }
        sync.done = true;
    }

    template<class ConsumeFn>
    void runSquareBatches(const cv::Mat &im, const std::vector<RoiFeatureItem> &items, ConsumeFn &&consume)
    {
        const bool is_fp8   = (config.precision == model::ModelPrecision::FP8);
        const bool has_area = shape_weight > 0.0f;
        const int  stride   = bank.stride();

        std::vector<Meta>    ms;
        std::vector<uint8_t> masks;
        ms.reserve(items.size());
        for (const auto &item : items)
        {
            Meta m{};
            buildGeometry(item, im.size(), {w, h}, m, masks);
            if (config.method == RoiPatchMethod::Letterbox)
                applyLetterbox(m, w);
            ms.push_back(m);
        }
        if (ms.empty())
            return;

        const size_t mb     = ms.size() * sizeof(Meta);
        const size_t offset = mb + masks.size();
        const int    pitch  = im.cols * im.channels();
        uint8_t     *staged_dev = nullptr;
        Meta        *dm         = nullptr;
        uint8_t     *mask_d     = nullptr;
        uint8_t     *pix_d      = nullptr;

        StreamSyncGuard sync{stream.s};
        if (config.preprocess_backend == PreprocessBackend::CUDA)
        {
            staged_dev = stageFrame(im, ms, masks, w, h, upload, src_dev, stream.s);
            dm         = reinterpret_cast<Meta *>(staged_dev);
            mask_d     = masks.empty() ? nullptr : (staged_dev + mb);
            pix_d      = staged_dev + offset;
        }

        const DataType ty   = engine->getTensorDataType(input_name.c_str());
        const int      kind = (ty == DataType::kHALF) ? 1 : (ty == DataType::kFP8 ? 2 : 0);
        const size_t   sz   = (kind == 2) ? 1u : (kind == 1 ? 2u : 4u);
        const size_t   plane = size_t(w) * h * 3 * sz;
        auto          *in   = static_cast<uint8_t *>(bindings[input_name].data());

        for (size_t start = 0; start < ms.size();)
        {
            const int n = int(std::min<size_t>(max_batch, ms.size() - start));
            int       bucket = (d == 384) ? 8 : 1;
            while (bucket < std::max(n, min_batch)) bucket *= 2;
            const int b = std::max(min_batch, std::min(max_batch, bucket));

            auto    *weights_gpu = mask_weights_dev.as<float>(size_t(n) * grid * grid);
            uint8_t *area_ptr    = has_area ? area_dev.as<uint8_t>(size_t(n) * 16) : nullptr;

            if (config.preprocess_backend == PreprocessBackend::CPU)
            {
                if (start > 0)
                    checkGpu(cudaStreamSynchronize(stream.s));
                host_pixels.resize(size_t(n) * plane);
                host_weights.resize(size_t(n) * grid * grid);
                cropHost(im.data, im.cols, im.rows, im.step, im.channels(), ms.data() + start, masks.data(), n, w, h,
                         host_pixels.data(), kind, packed, grid, host_weights.data(),
                         config.method == RoiPatchMethod::Letterbox);
                auto *staged_px = crop_host_upload.reserve(host_pixels.size());
                std::memcpy(staged_px, host_pixels.data(), host_pixels.size());
                checkGpu(cudaMemcpyAsync(in, staged_px, host_pixels.size(), cudaMemcpyHostToDevice, stream.s));
                checkGpu(cudaMemcpyAsync(weights_gpu, host_weights.data(), host_weights.size() * sizeof(float),
                                         cudaMemcpyHostToDevice, stream.s));
                if (area_ptr)
                {
                    host_area.resize(size_t(n) * 16);
                    shapeCoverageHost(ms.data() + start, masks.data(), n, im.cols, im.rows, w, h, host_area.data());
                    auto *staged_area = area_upload.reserve(host_area.size());
                    std::memcpy(staged_area, host_area.data(), host_area.size());
                    checkGpu(cudaMemcpyAsync(area_ptr, staged_area, host_area.size(), cudaMemcpyHostToDevice, stream.s));
                }
            }
            else
            {
                if (area_ptr)
                    shapeCoverage(dm + start, mask_d, n, im.cols, im.rows, w, h, area_ptr, stream.s);
                cropDirect(pix_d, im.cols, im.rows, pitch, im.channels(), dm + start, mask_d, n, w, h, in, kind, packed,
                           grid, weights_gpu, config.method == RoiPatchMethod::Letterbox, stream.s);
            }

            if (b > n)
                checkGpu(cudaMemsetAsync(in + size_t(n) * plane, 0, size_t(b - n) * plane, stream.s));

            inferFrozen(b);
            castOutputToFloat(cls_name, size_t(n) * d);
            castOutputToFloat(patch_name, size_t(n) * grid * grid * d);

            const size_t elem_bytes = is_fp8 ? 1u : 2u;
            const size_t row_bytes  = size_t(stride) * elem_bytes;
            Vectors      out{coarse_dev.need(size_t(n) * row_bytes),
                        quant_dev.need(size_t(n) * 16u * row_bytes),
                        valid_dev.as<uint8_t>(size_t(n) * 16u),
                        stride,
                        16,
                        is_fp8,
                        area_ptr};
            poolNative(fpOutput(cls_name), fpOutput(patch_name), weights_gpu, n, grid, d, 4, out, stream.s);
            checkGpu(cudaPeekAtLastError());
            consume(out, start, n, stream.s);
            start += size_t(n);
        }
        checkGpu(cudaStreamSynchronize(stream.s));
        sync.done = true;
    }

    template<class ConsumeFn>
    void extractBatches(const cv::Mat &im, const std::vector<RoiFeatureItem> &items, ConsumeFn &&consume)
    {
        validateImageMat(im);
        if (config.precision == model::ModelPrecision::FP8 && !fp8_ready)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "FP8 model is not calibrated yet");
        checkGpu(cudaSetDevice(device));
        if (config.method == RoiPatchMethod::Crop)
            runCropBatches(im, items, std::forward<ConsumeFn>(consume));
        else
            runSquareBatches(im, items, std::forward<ConsumeFn>(consume));
    }
};

RoiPatchLibrary::RoiPatchLibrary(const fs::path &model_file, int device)
    : RoiPatchLibrary(model_file, RoiPatchConfig{}, device)
{
}

RoiPatchLibrary::RoiPatchLibrary(const fs::path &weights_file, RoiPatchConfig config, int device)
    : impl_(std::make_unique<Impl>())
{
    impl_->loadOrBuild(weights_file, config, device);
}

RoiPatchLibrary::~RoiPatchLibrary() = default;

void RoiPatchLibrary::calibrate(const std::vector<RoiPatchCalibrationFrame> &frames)
{
    impl_->calibrate(frames);
}

void RoiPatchLibrary::append(const cv::Mat &image, const std::vector<RoiFeatureItem> &items)
{
    auto &p = *impl_;
    validateImageMat(image);
    std::set<int64_t> incoming;
    p.bank.validateAppendIds(items, incoming);
    if (items.empty())
        return;

    if (p.config.precision == model::ModelPrecision::FP8 && !p.fp8_ready)
        p.calibrate({{image, items}});

    p.bank.reserveForAppend(items.size(), p.stream.s);
    p.extractBatches(image, items,
                     [&](Vectors src, size_t start, int n, cudaStream_t s)
                     { p.bank.appendSlice(src, start, n, s); });
    p.bank.commitAppendIds(items, incoming, p.stream.s);
}

std::vector<std::vector<RoiPatchHit>> RoiPatchLibrary::search(const cv::Mat                     &image,
                                                              const std::vector<RoiFeatureItem> &queries, int top_k)
{
    auto     &p    = *impl_;
    const int rows = int(p.bank.size());
    if (rows <= 0 || top_k <= 0 || top_k > 50)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Empty gallery or invalid top_k");
    const int take  = std::min(rows, top_k);
    const size_t total = checkedSizeMul(queries.size(), size_t(take), "Search hits");
    p.host_hits.resize(total);

    std::vector<std::vector<RoiPatchHit>> result(queries.size());
    if (queries.empty())
        return result;

    // Validate all query IDs / image before allocating, then execute.
    p.extractBatches(image, queries,
                     [&](Vectors query, size_t start, int n, cudaStream_t s)
                     {
                         p.bank.searchBatch(query, n, top_k, p.shape_weight, p.host_hits.data() + start * size_t(take),
                                            s);
                     });

    const auto &bank_ids = p.bank.ids();
    for (size_t i = 0; i < result.size(); ++i)
    {
        result[i].reserve(size_t(take));
        for (int j = 0; j < take; ++j)
        {
            const Hit h = p.host_hits[i * size_t(take) + size_t(j)];
            result[i].push_back({bank_ids.at(size_t(h.id)), h.score});
        }
    }
    return result;
}

ops::HDBSCANResult RoiPatchLibrary::cluster(const ops::HDBSCANConfig &config)
{
    auto &p = *impl_;
    return p.bank.cluster(config, p.shape_weight, p.stream.s);
}

void RoiPatchLibrary::saveIndex(const fs::path &path) const
{
    auto      &p = *impl_;
    PatchIndex idx;
    p.bank.exportIndex(idx, p.engine_fp, static_cast<uint32_t>(p.config.method), p.shape_weight, p.calibration_peaks,
                       p.stream.s);
    idx.save(path);
}

void RoiPatchLibrary::loadIndex(const fs::path &path)
{
    auto      &p = *impl_;
    PatchIndex idx;
    idx.engine       = p.engine_fp;
    idx.stride       = uint64_t(p.bank.stride());
    idx.method       = static_cast<uint32_t>(p.config.method);
    idx.flags        = (p.config.precision == model::ModelPrecision::FP8 ? PatchIndex::kFlagFp8 : 0u)
                     | (p.shape_weight > 0.0f ? PatchIndex::kFlagHasArea : 0u);
    idx.shape_weight = p.shape_weight;
    idx.read(path);

    if (p.config.precision == model::ModelPrecision::FP8)
    {
        if (idx.calibration_peaks.size() != 48)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "FP8 patch index missing calibration peaks");
        if (!p.fp8_ready || p.calibration_peaks != idx.calibration_peaks)
            p.materializeFp8FromPeaks(idx.calibration_peaks);
    }

    p.bank.importIndex(idx, p.stream.s);
}

} // namespace irt::features
