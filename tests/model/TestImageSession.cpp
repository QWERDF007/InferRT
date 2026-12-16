#include "priv/BackendRuntime.hpp"

#include <gtest/gtest.h>
#include <inferrt/model/Classifier.hpp>
#include <inferrt/model/ModelFactory.h>
#include <inferrt/util/FileManifest.hpp>
#include <opencv2/core.hpp>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <string>
#include <string_view>

namespace {

struct TempDirGuard
{
    std::filesystem::path dir;
    explicit TempDirGuard(std::string name)
        : dir(std::filesystem::temp_directory_path() / std::move(name))
    {
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
    }
    ~TempDirGuard()
    {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

namespace onnxpb {
void writeVarint(std::string &out, uint64_t v)
{
    while (v >= 0x80)
    {
        out.push_back(static_cast<char>((v & 0x7Fu) | 0x80u));
        v >>= 7;
    }
    out.push_back(static_cast<char>(v));
}

void writeKey(std::string &out, uint32_t field, uint32_t wire)
{
    writeVarint(out, (static_cast<uint64_t>(field) << 3) | wire);
}

void writeBytes(std::string &out, uint32_t field, std::string_view data)
{
    writeKey(out, field, 2);
    writeVarint(out, data.size());
    out.append(data);
}

void writeIntField(std::string &out, uint32_t field, uint64_t val)
{
    writeKey(out, field, 0);
    writeVarint(out, val);
}

std::string makeAttrInt(std::string_view name, int64_t val)
{
    std::string a;
    writeBytes(a, 1, name);
    writeIntField(a, 3, static_cast<uint64_t>(val));
    writeIntField(a, 20, 2); // INT
    return a;
}

std::string makeFloatTensor(std::string_view name, std::initializer_list<int64_t> dims, std::initializer_list<float> vals)
{
    std::string t;
    for (int64_t d : dims)
        writeIntField(t, 1, static_cast<uint64_t>(d));
    writeIntField(t, 2, 1); // FLOAT
    writeBytes(t, 8, name);
    std::string raw(vals.size() * sizeof(float), '\0');
    std::memcpy(raw.data(), std::data(vals), raw.size());
    writeBytes(t, 9, raw);
    return t;
}

std::string makeValueInfo(std::string_view name, std::initializer_list<int64_t> dims, bool dyn_batch, int elem_type)
{
    std::string shape;
    bool        first = true;
    for (int64_t d : dims)
    {
        std::string dim;
        if (first && dyn_batch)
            writeBytes(dim, 2, "N");
        else
            writeIntField(dim, 1, static_cast<uint64_t>(d));
        writeBytes(shape, 1, dim);
        first = false;
    }
    std::string tensor_type;
    writeIntField(tensor_type, 1, static_cast<uint64_t>(elem_type)); // 1=FLOAT, 10=FLOAT16
    writeBytes(tensor_type, 2, shape);
    std::string type_proto;
    writeBytes(type_proto, 1, tensor_type);
    std::string vi;
    writeBytes(vi, 1, name);
    writeBytes(vi, 2, type_proto);
    return vi;
}

std::string makeNode(std::initializer_list<std::string_view> ins, std::initializer_list<std::string_view> outs,
                     std::string_view op_type, std::initializer_list<std::string> attrs = {})
{
    std::string n;
    for (auto i : ins)
        writeBytes(n, 1, i);
    for (auto o : outs)
        writeBytes(n, 2, o);
    writeBytes(n, 4, op_type);
    for (const auto &a : attrs)
        writeBytes(n, 5, a);
    return n;
}

void writeClassifierOnnx(const std::filesystem::path &path, int channels, bool io_fp16, bool dyn_batch)
{
    std::string graph;
    writeBytes(graph, 2, "cls_test");

    const std::string input_fp32 = io_fp16 ? "input_fp32" : "images";
    const std::string output_fp32 = io_fp16 ? "logits_fp32" : "logits";
    if (io_fp16)
        writeBytes(graph, 1, makeNode({"images"}, {"input_fp32"}, "Cast", {makeAttrInt("to", 1)}));

    writeBytes(graph, 1, makeNode({input_fp32}, {"gap"}, "GlobalAveragePool"));
    writeBytes(graph, 1, makeNode({"gap"}, {"flat"}, "Flatten", {makeAttrInt("axis", 1)}));
    writeBytes(graph, 1, makeNode({"flat", "w"}, {"mm"}, "MatMul"));
    writeBytes(graph, 1, makeNode({"mm", "b"}, {output_fp32}, "Add"));

    if (io_fp16)
        writeBytes(graph, 1, makeNode({"logits_fp32"}, {"logits"}, "Cast", {makeAttrInt("to", 10)}));

    if (channels == 1)
    {
        writeBytes(graph, 5, makeFloatTensor("w", {1, 2}, {-10.0f, 10.0f}));
    }
    else
    {
        writeBytes(graph, 5, makeFloatTensor("w", {3, 2}, {-10.0f, 10.0f, 0.f, 0.f, 0.f, 0.f}));
    }
    writeBytes(graph, 5, makeFloatTensor("b", {1, 2}, {2.0f, -2.0f}));

    const int elem_type = io_fp16 ? 10 : 1;
    const int64_t batch_dim = dyn_batch ? -1 : 1;
    writeBytes(graph, 11, makeValueInfo("images", {batch_dim, channels, 16, 16}, dyn_batch, elem_type));
    writeBytes(graph, 12, makeValueInfo("logits", {batch_dim, 2}, dyn_batch, elem_type));

    std::string model;
    writeIntField(model, 1, 7);
    std::string opset;
    writeBytes(opset, 1, "");
    writeIntField(opset, 2, 13);
    writeBytes(model, 8, opset);
    writeBytes(model, 7, graph);

    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(model.data(), static_cast<std::streamsize>(model.size()));
    file.close();
}
} // namespace onnxpb

} // namespace

TEST(ImageSessionTest, SupportsGrayscaleSingleChannelInputOnTensorRT)
{
    TempDirGuard tmp("inferrt_test_image_session_gray");
    const auto   onnx_path = tmp.dir / "gray.onnx";
    onnxpb::writeClassifierOnnx(onnx_path, 1, false, false);

    irt::ClassifierConfig cfg;
    cfg.runtime = "tensorrt:0";
    cfg.labels  = {"dark", "bright"};
    auto cls    = irt::Classifier::load(onnx_path.string(), cfg);

    const cv::Mat bgr(32, 32, CV_8UC3, cv::Scalar(200, 200, 200));
    EXPECT_THROW((void)cls.classify(bgr), irt::Exception);

    const cv::Mat dark(32, 32, CV_8UC1, cv::Scalar(0));
    const cv::Mat bright(32, 32, CV_8UC1, cv::Scalar(255));
    const auto    dark_hits   = cls.classify(dark, 1);
    const auto    bright_hits = cls.classify(bright, 1);
    ASSERT_EQ(dark_hits.size(), 1U);
    ASSERT_EQ(bright_hits.size(), 1U);
    EXPECT_EQ(dark_hits[0].label, "dark");
    EXPECT_EQ(bright_hits[0].label, "bright");
}

TEST(ImageSessionTest, SupportsOnnxDynamicBatchGreaterThanOneOnTensorRT)
{
    TempDirGuard tmp("inferrt_test_image_session_batch");
    const auto   onnx_path = tmp.dir / "rgb_batch.onnx";
    onnxpb::writeClassifierOnnx(onnx_path, 3, false, true);

    irt::ClassifierConfig cfg;
    cfg.runtime   = "tensorrt:0";
    cfg.max_batch = 4;
    cfg.labels    = {"dark", "bright"};
    auto cls      = irt::Classifier::load(onnx_path.string(), cfg);

    const cv::Mat dark(24, 24, CV_8UC3, cv::Scalar(0, 0, 0));
    const cv::Mat bright(24, 24, CV_8UC3, cv::Scalar(255, 255, 255));
    const std::vector<cv::Mat> batch{dark, bright, dark};
    const auto results = cls.classifyBatch(batch, 1);
    ASSERT_EQ(results.size(), 3U);
    EXPECT_EQ(results[0][0].label, "dark");
    EXPECT_EQ(results[1][0].label, "bright");
    EXPECT_EQ(results[2][0].label, "dark");
}

TEST(ImageSessionTest, SupportsFloat16IoPortsOnTensorRT)
{
    TempDirGuard tmp("inferrt_test_image_session_fp16");
    const auto   onnx_path = tmp.dir / "rgb_fp16.onnx";
    onnxpb::writeClassifierOnnx(onnx_path, 3, true, false);

    irt::ClassifierConfig cfg;
    cfg.runtime = "tensorrt:0";
    cfg.labels  = {"dark", "bright"};
    auto cls    = irt::Classifier::load(onnx_path.string(), cfg);

    const cv::Mat dark(24, 24, CV_8UC3, cv::Scalar(0, 0, 0));
    const cv::Mat bright(24, 24, CV_8UC3, cv::Scalar(255, 255, 255));
    EXPECT_EQ(cls.classify(dark, 1).at(0).label, "dark");
    EXPECT_EQ(cls.classify(bright, 1).at(0).label, "bright");
}

TEST(ModelFactoryTest, RejectsDuplicateRegistrationWithoutOverwriting)
{
    const std::string key = "test_duplicate_model_key_p2_23";
    EXPECT_TRUE(irt::model::RegisterModel(
        key, +[]() -> std::unique_ptr<irt::model::IModel> { return irt::model::CreateModel("resnet18"); }));
    EXPECT_FALSE(irt::model::RegisterModel(
        "  TEST_DUPLICATE_MODEL_KEY_P2_23 ",
        +[]() -> std::unique_ptr<irt::model::IModel> { return std::make_unique<irt::model::IModel>(); }));

    auto created = irt::model::CreateModel(key);
    ASSERT_NE(created, nullptr);
    EXPECT_TRUE(created->isValid());
}

namespace {
struct FactoryOverrideGuard
{
    explicit FactoryOverrideGuard(
        std::unique_ptr<irt::model::IBackendRuntime> (*factory)(irt::model::ModelRuntime::Backend)) noexcept
    {
        irt::model::SetBackendRuntimeFactoryOverride(factory);
    }
    ~FactoryOverrideGuard() noexcept
    {
        irt::model::SetBackendRuntimeFactoryOverride(nullptr);
    }
};

struct FileMutatingLoadState
{
    std::filesystem::path replacement_source;
    bool                  mutate_on_load{false};
};

FileMutatingLoadState *g_mutating_load_state = nullptr;

class StubClassifierBackend final : public irt::model::IBackendRuntime
{
public:
    irt::model::ModelRuntime::Backend backend() const noexcept override
    {
        return irt::model::ModelRuntime::Backend::ONNXRuntime;
    }
    void load(const std::string &path, const irt::model::IModelConfig &, const std::string &) override
    {
        if (g_mutating_load_state && g_mutating_load_state->mutate_on_load)
        {
            std::filesystem::copy_file(g_mutating_load_state->replacement_source, path,
                                       std::filesystem::copy_options::overwrite_existing);
        }
    }
    std::vector<std::string> ioTensorNames(irt::TensorIOMode mode) const override
    {
        return mode == irt::TensorIOMode::Input ? std::vector<std::string>{"images"}
                                                : std::vector<std::string>{"logits"};
    }
    irt::Shape tensorShape(const std::string &name) const override
    {
        return name == "images" ? irt::Shape{1, 3, 16, 16} : irt::Shape{1, 2};
    }
    irt::TensorDataType tensorDataType(const std::string &) const override { return irt::TensorDataType::F32; }
    irt::MemoryKind     ioMemoryKind(irt::TensorIOMode) const noexcept override { return irt::MemoryKind::HOST; }
    void                setTensorShape(const std::string &, const irt::Shape &) override {}

protected:
    void executeNormalized(std::span<const irt::BufferView>, irt::ExecuteOptions) override {}
};
} // namespace

TEST(ImageSessionTest, RejectsModelFileReplacementDuringConstruction)
{
    TempDirGuard tmp("inferrt_test_image_session_digest_guard");
    const auto   model_a = tmp.dir / "a.onnx";
    const auto   model_b = tmp.dir / "b.onnx";
    const auto   target  = tmp.dir / "target.onnx";
    onnxpb::writeClassifierOnnx(model_a, 3, false, false);
    onnxpb::writeClassifierOnnx(model_b, 1, false, false);
    ASSERT_NE(irt::util::fileChecksum(model_a), irt::util::fileChecksum(model_b));

    FileMutatingLoadState state{model_b, false};
    g_mutating_load_state = &state;
    FactoryOverrideGuard guard(
        +[](irt::model::ModelRuntime::Backend) -> std::unique_ptr<irt::model::IBackendRuntime>
        { return std::make_unique<StubClassifierBackend>(); });

    irt::ClassifierConfig cfg;
    cfg.runtime = "onnxruntime:cpu";
    cfg.labels  = {"dark", "bright"};

    std::filesystem::copy_file(model_a, target, std::filesystem::copy_options::overwrite_existing);
    const auto expected_prefix = "target.onnx#" + irt::util::fileChecksum(model_a).substr(0, 12);
    auto       ok_cls          = irt::Classifier::load(target.string(), cfg);
    EXPECT_EQ(ok_cls.executionSummary().cache_identity, expected_prefix);

    state.mutate_on_load = true;
    try
    {
        (void)irt::Classifier::load(target.string(), cfg);
        g_mutating_load_state = nullptr;
        FAIL() << "Expected Classifier::load to reject model file replacement during construction";
    }
    catch (const irt::Exception &e)
    {
        g_mutating_load_state = nullptr;
        EXPECT_EQ(e.code(), irt::Status::INVALID_OPERATION);
        EXPECT_NE(std::string(e.what()).find("changed"), std::string::npos);
    }
}
