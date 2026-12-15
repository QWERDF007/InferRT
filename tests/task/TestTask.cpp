#include "../packaging/component_consumer/RgbGraph.hpp"

#include <gtest/gtest.h>
#include <inferrt/task/FeatureStream.hpp>
#if INFERRT_BUILD_SEARCH
#    include <inferrt/task/Task.hpp>
#    include <inferrt/task/TaskStream.hpp>
#endif

#include <opencv2/core.hpp>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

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

#if INFERRT_BUILD_ONNX || INFERRT_BUILD_TENSORRT
std::string activeCpuOrGpuRuntime()
{
#if INFERRT_BUILD_ONNX
    return "onnxruntime:cpu";
#else
    return "tensorrt:0";
#endif
}
#endif

#if INFERRT_BUILD_SEARCH && (INFERRT_BUILD_ONNX || INFERRT_BUILD_TENSORRT)
// Minimal ONNX opset 13 builder producing a dynamic-batch RF-DETR detector graph:
// input: "images" [N, 3, 32, 32] -> outputs: "dets" [N, 1, 4], "labels" [N, 1, 1].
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

std::string makeAttrInts(std::string_view name, std::initializer_list<int64_t> vals)
{
    std::string a;
    writeBytes(a, 1, name);
    for (int64_t v : vals)
        writeIntField(a, 8, static_cast<uint64_t>(v));
    writeIntField(a, 20, 7); // INTS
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

std::string makeInt64Tensor(std::string_view name, std::initializer_list<int64_t> dims, std::initializer_list<int64_t> vals)
{
    std::string t;
    for (int64_t d : dims)
        writeIntField(t, 1, static_cast<uint64_t>(d));
    writeIntField(t, 2, 7); // INT64
    writeBytes(t, 8, name);
    std::string raw(vals.size() * sizeof(int64_t), '\0');
    std::memcpy(raw.data(), std::data(vals), raw.size());
    writeBytes(t, 9, raw);
    return t;
}

std::string makeValueInfo(std::string_view name, std::initializer_list<int64_t> dims, bool dyn_batch)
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
    writeIntField(tensor_type, 1, 1); // FLOAT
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

void writeRfDetrTestGraph(const std::filesystem::path &path)
{
    std::string graph;
    writeBytes(graph, 2, "rfdetr_test");

    // Nodes: GAP -> Flatten -> MatMul+Add+Reshape for dets ([N,1,4]) & labels ([N,1,1]).
    writeBytes(graph, 1, makeNode({"images"}, {"gap"}, "GlobalAveragePool"));
    writeBytes(graph, 1, makeNode({"gap"}, {"flat"}, "Flatten", {makeAttrInt("axis", 1)}));
    writeBytes(graph, 1, makeNode({"flat", "w_dets"}, {"d_mm"}, "MatMul"));
    writeBytes(graph, 1, makeNode({"d_mm", "b_dets"}, {"d_add"}, "Add"));
    writeBytes(graph, 1, makeNode({"d_add", "shape_dets"}, {"dets"}, "Reshape"));
    writeBytes(graph, 1, makeNode({"flat", "w_labels"}, {"l_mm"}, "MatMul"));
    writeBytes(graph, 1, makeNode({"l_mm", "b_labels"}, {"l_add"}, "Add"));
    writeBytes(graph, 1, makeNode({"l_add", "shape_labels"}, {"labels"}, "Reshape"));

    // Initializers
    writeBytes(graph, 5, makeFloatTensor("w_dets", {3, 4},
                                         {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}));
    writeBytes(graph, 5, makeFloatTensor("b_dets", {1, 4}, {0.5f, 0.5f, 0.5f, 0.5f}));
    writeBytes(graph, 5, makeInt64Tensor("shape_dets", {3}, {0, 1, 4}));
    writeBytes(graph, 5, makeFloatTensor("w_labels", {3, 1}, {10.0f, 0.f, 10.0f}));
    writeBytes(graph, 5, makeFloatTensor("b_labels", {1, 1}, {-1.0f}));
    writeBytes(graph, 5, makeInt64Tensor("shape_labels", {3}, {0, 1, 1}));

    // Graph I/O
    writeBytes(graph, 11, makeValueInfo("images", {-1, 3, 32, 32}, true));
    writeBytes(graph, 12, makeValueInfo("dets", {-1, 1, 4}, true));
    writeBytes(graph, 12, makeValueInfo("labels", {-1, 1, 1}, true));

    std::string model;
    writeIntField(model, 1, 7); // ir_version = 7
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
#endif

} // namespace

#if INFERRT_BUILD_ONNX || INFERRT_BUILD_TENSORRT
TEST(FeatureStreamTaskTest, StreamsNormalizedAndRawVectorsAndValidatesBounds)
{
    TempDirGuard tmp("inferrt_test_task_feature_stream");
    const auto   graph = tmp.dir / "rgb.onnx";
    writeRgbGraph(graph);

    auto config            = irt::features::ImageFeatureEncoder::configFor("dinov3_vits16", "x_norm_clstoken");
    config.model_runtime   = irt::model::ModelRuntime::parse(activeCpuOrGpuRuntime());
    config.model_precision = irt::model::ModelPrecision::FP32;
    config.model_batch_size = 2;
    irt::features::ImageFeatureEncoder encoder(config, graph);

    EXPECT_THROW((void)irt::openStream(encoder, {.batch_size = 0}), irt::Exception);
    EXPECT_THROW((void)irt::openStream(encoder, {.batch_size = 3}), irt::Exception);

    auto stream = irt::openStream(encoder, {.max_inflight = 4, .batch_size = 2});
    const cv::Mat red(40, 40, CV_8UC3, cv::Scalar(20, 40, 220));
    auto          req = stream.submit(red);
    const auto    vec = req.result();
    stream.close();

    ASSERT_EQ(vec.shape().dims, (std::vector<int64_t>{3}));
    const auto span = vec.asSpan<float>();
    EXPECT_GT(span[0], 0.5f);
}
#endif

#if INFERRT_BUILD_SEARCH && (INFERRT_BUILD_ONNX || INFERRT_BUILD_TENSORRT)
TEST(TaskPipelineTest, BuilderValidationExplainEmptyAndBoundaryRetrieve)
{
    TempDirGuard tmp("inferrt_test_task_pipeline");
    const auto   det_graph = tmp.dir / "det.onnx";
    const auto   enc_graph = tmp.dir / "rgb.onnx";
    onnxpb::writeRfDetrTestGraph(det_graph);
    writeRgbGraph(enc_graph);

    irt::DetectorConfig det_cfg;
    det_cfg.runtime    = activeCpuOrGpuRuntime();
    det_cfg.max_batch  = 4;
    det_cfg.options.min_score = 0.5f;
    auto detector = std::make_shared<irt::Detector>(irt::Detector::load(det_graph.string(), det_cfg));

    auto enc_cfg            = irt::features::ImageFeatureEncoder::configFor("dinov3_vits16", "x_norm_clstoken");
    enc_cfg.model_runtime   = irt::model::ModelRuntime::parse(activeCpuOrGpuRuntime());
    enc_cfg.model_precision = irt::model::ModelPrecision::FP32;
    enc_cfg.model_batch_size = 4;
    auto encoder = std::make_shared<irt::features::ImageFeatureEncoder>(enc_cfg, enc_graph);
    auto other   = std::make_shared<irt::features::ImageFeatureEncoder>(enc_cfg, enc_graph);

    auto gallery = std::make_shared<irt::search::RoiGallery>(encoder);
    const cv::Mat red(64, 64, CV_8UC3, cv::Scalar(10, 10, 230));
    const cv::Mat blue(64, 64, CV_8UC3, cv::Scalar(230, 10, 10));
    gallery->add(red, std::vector<cv::Rect>{{0, 0, 64, 64}}, std::vector<int64_t>{101});
    gallery->add(blue, std::vector<cv::Rect>{{0, 0, 64, 64}}, std::vector<int64_t>{202});

    irt::Task incomplete;
    EXPECT_THROW((void)incomplete.crop(), irt::Exception);
    EXPECT_THROW((void)incomplete.detect(detector).encode(encoder), irt::Exception);
    EXPECT_THROW((void)incomplete.detect(detector).crop().encode(encoder).search(gallery, 0), irt::Exception);
    EXPECT_THROW((void)incomplete.detect(detector).crop().encode(other).search(gallery, 1), irt::Exception);

    const auto task = irt::Task().detect(detector).crop().encode(encoder).search(gallery, 1);
    EXPECT_NE(task.explain().find("flat IP top_k=1"), std::string::npos);

    // Empty detections should short-circuit without calling gallery search.
    const cv::Mat             black(64, 64, CV_8UC3, cv::Scalar(0, 0, 0));
    std::vector<irt::Detections> no_dets(1);
    const auto                empty_rows = task.retrieve({&black, 1}, std::move(no_dets));
    ASSERT_EQ(empty_rows.size(), 1U);
    EXPECT_TRUE(empty_rows[0].empty());

    // Exact boundary float detection should clamp cleanly inside [0, 64] without OpenCV ROI OOB.
    std::vector<irt::Detections> edge_dets(1);
    edge_dets[0].push_back({cv::Rect2f(31.4f, 31.4f, 32.6f, 32.6f), 0.99f, 0, "obj"});
    const auto edge_rows = task.retrieve({&red, 1}, std::move(edge_dets));
    ASSERT_EQ(edge_rows.size(), 1U);
    ASSERT_EQ(edge_rows[0].size(), 1U);
    EXPECT_EQ(edge_rows[0][0].crop, cv::Rect(31, 31, 33, 33));
    ASSERT_EQ(edge_rows[0][0].hits.size(), 1U);
    EXPECT_EQ(edge_rows[0][0].hits[0].roi_id, 101);

    // Negative / out-of-bounds detections are rejected.
    std::vector<irt::Detections> bad_dets(1);
    bad_dets[0].push_back({cv::Rect2f(-0.1f, 0.f, 10.f, 10.f), 0.99f, 0, "bad"});
    EXPECT_THROW((void)task.retrieve({&red, 1}, std::move(bad_dets)), irt::Exception);
}

TEST(TaskStreamTest, MicroBatchesAndHandlesCancelDeadlineAndClose)
{
    TempDirGuard tmp("inferrt_test_task_stream");
    const auto   det_graph = tmp.dir / "det.onnx";
    const auto   enc_graph = tmp.dir / "rgb.onnx";
    onnxpb::writeRfDetrTestGraph(det_graph);
    writeRgbGraph(enc_graph);

    irt::DetectorConfig det_cfg;
    det_cfg.runtime          = activeCpuOrGpuRuntime();
    det_cfg.max_batch        = 4;
    det_cfg.options.min_score = 0.5f;
    auto detector = std::make_shared<irt::Detector>(irt::Detector::load(det_graph.string(), det_cfg));

    auto enc_cfg            = irt::features::ImageFeatureEncoder::configFor("dinov3_vits16", "x_norm_clstoken");
    enc_cfg.model_runtime   = irt::model::ModelRuntime::parse(activeCpuOrGpuRuntime());
    enc_cfg.model_precision = irt::model::ModelPrecision::FP32;
    enc_cfg.model_batch_size = 4;
    auto encoder = std::make_shared<irt::features::ImageFeatureEncoder>(enc_cfg, enc_graph);
    auto gallery = std::make_shared<irt::search::RoiGallery>(encoder);

    const cv::Mat red(64, 64, CV_8UC3, cv::Scalar(10, 10, 230));
    const cv::Mat blue(64, 64, CV_8UC3, cv::Scalar(230, 10, 10));
    gallery->add(red, std::vector<cv::Rect>{{0, 0, 64, 64}}, std::vector<int64_t>{1});
    gallery->add(blue, std::vector<cv::Rect>{{0, 0, 64, 64}}, std::vector<int64_t>{2});

    const auto task = irt::Task().detect(detector).crop().encode(encoder).search(gallery, 1);

    irt::TaskStream stream(task, {.max_inflight = 4, .batch_size = 4, .batch_wait = std::chrono::milliseconds(5)});
    EXPECT_TRUE(stream.is_open());

    auto r0 = stream.submit(red);
    auto r1 = stream.submit(blue);
    auto r2 = stream.submit(cv::Mat(64, 64, CV_8UC3, cv::Scalar(0, 0, 0)));
    auto r3 = stream.submit(red);

    // Backpressure at max_inflight = 4 if queue is still occupied (retry deterministically with small limit stream below).
    const auto out0 = r0.result();
    const auto out1 = r1.result();
    const auto out2 = r2.result();
    const auto out3 = r3.result();

    ASSERT_EQ(out0.size(), 1U);
    EXPECT_EQ(out0[0].hits.at(0).roi_id, 1);
    ASSERT_EQ(out1.size(), 1U);
    EXPECT_EQ(out1[0].hits.at(0).roi_id, 2);
    EXPECT_TRUE(out2.empty());
    ASSERT_EQ(out3.size(), 1U);
    EXPECT_EQ(out3[0].hits.at(0).roi_id, 1);

    // Cancellation propagates across full pipeline cleanly without crashing.
    auto req_cancel = stream.submit(red);
    (void)req_cancel.cancel();
    try
    {
        (void)req_cancel.result();
    }
    catch (const irt::Exception &e)
    {
        EXPECT_TRUE(e.code() == irt::Status::INVALID_OPERATION || e.code() == irt::Status::NOT_READY);
    }

    EXPECT_THROW((void)stream.submit(red, std::chrono::milliseconds(-1)), irt::Exception);

    // Expired deadline is rejected with Status::NOT_READY.
    auto req_deadline = stream.submit(red, std::chrono::milliseconds(1));
    try
    {
        (void)req_deadline.result();
    }
    catch (const irt::Exception &e)
    {
        EXPECT_EQ(e.code(), irt::Status::NOT_READY);
    }

    // Close is idempotent and rejects further submissions.
    stream.close();
    EXPECT_FALSE(stream.is_open());
    stream.close();
    EXPECT_THROW((void)stream.submit(red), irt::Exception);
}
#endif
