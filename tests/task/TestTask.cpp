#include "../packaging/component_consumer/RgbGraph.hpp"
#include "priv/CloseCoordinator.hpp"

#include <gtest/gtest.h>
#include <inferrt/task/FeatureStream.hpp>
#if INFERRT_BUILD_SEARCH
#    include <inferrt/task/Task.hpp>
#    include <inferrt/task/TaskStream.hpp>
#endif

#include <opencv2/core.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <latch>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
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

    const auto det_summary = detector->executionSummary();
    EXPECT_FALSE(det_summary.model_name.empty());
    EXPECT_EQ(det_summary.runtime, activeCpuOrGpuRuntime());
    EXPECT_FALSE(det_summary.cache_identity.empty());
    EXPECT_NE(detector->explain().find("runtime=" + activeCpuOrGpuRuntime()), std::string::npos);

    const auto enc_summary = encoder->executionSummary();
    EXPECT_EQ(enc_summary.model_name, "dinov3_vits16");
    EXPECT_EQ(enc_summary.runtime, activeCpuOrGpuRuntime());
    EXPECT_EQ(enc_summary.requested_precision, "FP32");
    EXPECT_FALSE(enc_summary.cache_identity.empty());
    EXPECT_NE(encoder->explain().find("precision="), std::string::npos);

    const auto task = irt::Task().detect(detector).crop().encode(encoder).search(gallery, 1);
    const auto explanation = task.explain();
    EXPECT_NE(explanation.find("[detect]"), std::string::npos);
    EXPECT_NE(explanation.find("[crop]"), std::string::npos);
    const auto encode_pos = explanation.find("[encode]");
    ASSERT_NE(encode_pos, std::string::npos);
    const auto encode_end = explanation.find('\n', encode_pos);
    const auto encode_line =
        explanation.substr(encode_pos, encode_end == std::string::npos ? encode_end : encode_end - encode_pos);
    EXPECT_NE(encode_line.find("transfer="), std::string::npos);
    EXPECT_NE(explanation.find("[search]"), std::string::npos);
    EXPECT_NE(explanation.find("runtime=" + activeCpuOrGpuRuntime()), std::string::npos);
    EXPECT_NE(explanation.find("device="), std::string::npos);
    EXPECT_NE(explanation.find("precision="), std::string::npos);
    EXPECT_NE(explanation.find("workspace="), std::string::npos);
    EXPECT_NE(explanation.find("gallery_items=2"), std::string::npos);
    EXPECT_NE(explanation.find("top_k=1"), std::string::npos);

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

    EXPECT_THROW((void)stream.submit(red, std::chrono::milliseconds(-1)), irt::Exception);

    // Close is idempotent and rejects further submissions.
    stream.close();
    EXPECT_FALSE(stream.is_open());
    stream.close();
    EXPECT_THROW((void)stream.submit(red), irt::Exception);
}

TEST(TaskStreamTest, ConcurrentCloseFromMultipleThreadsIsSafeAndDeterministic)
{
    TempDirGuard tmp("inferrt_test_task_concurrent_close");
    const auto   det_graph = tmp.dir / "det.onnx";
    const auto   enc_graph = tmp.dir / "rgb.onnx";
    onnxpb::writeRfDetrTestGraph(det_graph);
    writeRgbGraph(enc_graph);

    irt::DetectorConfig det_cfg;
    det_cfg.runtime           = activeCpuOrGpuRuntime();
    det_cfg.max_batch         = 4;
    det_cfg.options.min_score = 0.5f;
    auto detector             = std::make_shared<irt::Detector>(irt::Detector::load(det_graph.string(), det_cfg));

    auto enc_cfg             = irt::features::ImageFeatureEncoder::configFor("dinov3_vits16", "x_norm_clstoken");
    enc_cfg.model_runtime    = irt::model::ModelRuntime::parse(activeCpuOrGpuRuntime());
    enc_cfg.model_precision  = irt::model::ModelPrecision::FP32;
    enc_cfg.model_batch_size = 4;
    auto encoder             = std::make_shared<irt::features::ImageFeatureEncoder>(enc_cfg, enc_graph);
    auto gallery             = std::make_shared<irt::search::RoiGallery>(encoder);

    const cv::Mat red(64, 64, CV_8UC3, cv::Scalar(10, 10, 230));
    gallery->add(red, std::vector<cv::Rect>{{0, 0, 64, 64}}, std::vector<int64_t>{101});
    const auto task = irt::Task().detect(detector).crop().encode(encoder).search(gallery, 1);

    for (int iter = 0; iter < 30; ++iter)
    {
        irt::TaskStream stream(task, {.max_inflight = 8, .batch_size = 2});
        std::vector<irt::TaskRequest> requests;
        requests.reserve(6);
        for (int i = 0; i < 6; ++i)
            requests.push_back(stream.submit(red));

        std::latch               start_latch(8);
        std::vector<std::thread> closers;
        closers.reserve(8);
        for (int t = 0; t < 8; ++t)
        {
            closers.emplace_back([&]
            {
                start_latch.arrive_and_wait();
                stream.close();
            });
        }
        for (auto &th : closers)
            th.join();

        EXPECT_FALSE(stream.is_open());
        for (const auto &req : requests)
        {
            const auto res = req.result();
            ASSERT_EQ(res.size(), 1U);
            EXPECT_EQ(res[0].hits.at(0).roi_id, 101);
        }
        try
        {
            (void)stream.submit(red);
            FAIL() << "Expected submit after close to throw INVALID_OPERATION";
        }
        catch (const irt::Exception &e)
        {
            EXPECT_EQ(e.code(), irt::Status::INVALID_OPERATION);
        }
    }
}

TEST(TaskStreamTest, CancelAndDeadlineSemanticsAreDeterministic)
{
    TempDirGuard tmp("inferrt_test_task_cancel_deadline");
    const auto   det_graph = tmp.dir / "det.onnx";
    const auto   enc_graph = tmp.dir / "rgb.onnx";
    onnxpb::writeRfDetrTestGraph(det_graph);
    writeRgbGraph(enc_graph);

    irt::DetectorConfig det_cfg;
    det_cfg.runtime           = activeCpuOrGpuRuntime();
    det_cfg.max_batch         = 4;
    det_cfg.options.min_score = 0.5f;
    auto detector             = std::make_shared<irt::Detector>(irt::Detector::load(det_graph.string(), det_cfg));

    auto enc_cfg             = irt::features::ImageFeatureEncoder::configFor("dinov3_vits16", "x_norm_clstoken");
    enc_cfg.model_runtime    = irt::model::ModelRuntime::parse(activeCpuOrGpuRuntime());
    enc_cfg.model_precision  = irt::model::ModelPrecision::FP32;
    enc_cfg.model_batch_size = 4;
    auto encoder             = std::make_shared<irt::features::ImageFeatureEncoder>(enc_cfg, enc_graph);
    auto gallery             = std::make_shared<irt::search::RoiGallery>(encoder);

    const cv::Mat red(64, 64, CV_8UC3, cv::Scalar(10, 10, 230));
    gallery->add(red, std::vector<cv::Rect>{{0, 0, 64, 64}}, std::vector<int64_t>{101});
    const auto task = irt::Task().detect(detector).crop().encode(encoder).search(gallery, 1);

    // 1. Completion before cancel: cancel() must return false.
    {
        irt::TaskStream stream(task, {.max_inflight = 4, .batch_size = 1});
        auto            done_req = stream.submit(red);
        const auto      res      = done_req.result();
        ASSERT_EQ(res.size(), 1U);
        EXPECT_FALSE(done_req.cancel());
        stream.close();
    }

    // 2. Cancel before completion: first cancel() returns true, second returns false, result() throws INVALID_OPERATION.
    {
        irt::TaskStream stream(
            task, {.max_inflight = 4, .batch_size = 4, .batch_wait = std::chrono::milliseconds(500)});
        auto req = stream.submit(red);
        EXPECT_TRUE(req.cancel());
        EXPECT_FALSE(req.cancel());
        try
        {
            (void)req.result();
            FAIL() << "Expected cancelled TaskRequest::result() to throw irt::Exception";
        }
        catch (const irt::Exception &e)
        {
            EXPECT_EQ(e.code(), irt::Status::INVALID_OPERATION);
        }
        stream.close();
    }

    // 3. Deadline before completion: result() throws Status::NOT_READY.
    {
        irt::TaskStream stream(
            task, {.max_inflight = 4, .batch_size = 4, .batch_wait = std::chrono::milliseconds(200)});
        auto req = stream.submit(red, std::chrono::milliseconds(1));
        try
        {
            (void)req.result();
            FAIL() << "Expected expired TaskRequest::result() to throw Status::NOT_READY";
        }
        catch (const irt::Exception &e)
        {
            EXPECT_EQ(e.code(), irt::Status::NOT_READY);
        }
        stream.close();
    }
}

TEST(TaskStreamTest, SubmitPinsGallerySnapshotAgainstConcurrentReload)
{
    TempDirGuard tmp("inferrt_test_task_snapshot_pin");
    const auto   det_graph = tmp.dir / "det.onnx";
    const auto   enc_graph = tmp.dir / "rgb.onnx";
    onnxpb::writeRfDetrTestGraph(det_graph);
    writeRgbGraph(enc_graph);

    irt::DetectorConfig det_cfg;
    det_cfg.runtime           = activeCpuOrGpuRuntime();
    det_cfg.max_batch         = 4;
    det_cfg.options.min_score = 0.5f;
    auto detector             = std::make_shared<irt::Detector>(irt::Detector::load(det_graph.string(), det_cfg));

    auto enc_cfg             = irt::features::ImageFeatureEncoder::configFor("dinov3_vits16", "x_norm_clstoken");
    enc_cfg.model_runtime    = irt::model::ModelRuntime::parse(activeCpuOrGpuRuntime());
    enc_cfg.model_precision  = irt::model::ModelPrecision::FP32;
    enc_cfg.model_batch_size = 4;
    auto encoder             = std::make_shared<irt::features::ImageFeatureEncoder>(enc_cfg, enc_graph);

    const cv::Mat red(64, 64, CV_8UC3, cv::Scalar(10, 10, 230));
    const auto    dir_a = tmp.dir / "dir_a";
    const auto    dir_b = tmp.dir / "dir_b";
    {
        irt::search::RoiGallery gallery_a(encoder);
        gallery_a.add(red, std::vector<cv::Rect>{{0, 0, 64, 64}}, std::vector<int64_t>{101});
        gallery_a.save(dir_a);
    }
    {
        irt::search::RoiGallery gallery_b(encoder);
        gallery_b.add(red, std::vector<cv::Rect>{{0, 0, 64, 64}}, std::vector<int64_t>{202});
        gallery_b.save(dir_b);
    }

    auto gallery = std::make_shared<irt::search::RoiGallery>(encoder);
    gallery->load(dir_a);
    const auto task = irt::Task().detect(detector).crop().encode(encoder).search(gallery, 1);

    irt::TaskStream stream(task, {.max_inflight = 4, .batch_size = 4, .batch_wait = std::chrono::milliseconds(300)});
    auto            req_a = stream.submit(red);
    gallery->load(dir_b);
    auto req_b = stream.submit(red);

    const auto out_a = req_a.result();
    const auto out_b = req_b.result();
    ASSERT_EQ(out_a.size(), 1U);
    ASSERT_EQ(out_b.size(), 1U);
    EXPECT_EQ(out_a[0].hits.at(0).roi_id, 101);
    EXPECT_EQ(out_b[0].hits.at(0).roi_id, 202);
    stream.close();
}

TEST(TaskStreamTest, BackpressureRejectsWithoutHoldingOrCorruptingQueue)
{
    TempDirGuard tmp("inferrt_test_task_backpressure");
    const auto   det_graph = tmp.dir / "det.onnx";
    const auto   enc_graph = tmp.dir / "rgb.onnx";
    onnxpb::writeRfDetrTestGraph(det_graph);
    writeRgbGraph(enc_graph);

    irt::DetectorConfig det_cfg;
    det_cfg.runtime           = activeCpuOrGpuRuntime();
    det_cfg.max_batch         = 4;
    det_cfg.options.min_score = 0.5f;
    auto detector             = std::make_shared<irt::Detector>(irt::Detector::load(det_graph.string(), det_cfg));

    auto enc_cfg             = irt::features::ImageFeatureEncoder::configFor("dinov3_vits16", "x_norm_clstoken");
    enc_cfg.model_runtime    = irt::model::ModelRuntime::parse(activeCpuOrGpuRuntime());
    enc_cfg.model_precision  = irt::model::ModelPrecision::FP32;
    enc_cfg.model_batch_size = 4;
    auto encoder             = std::make_shared<irt::features::ImageFeatureEncoder>(enc_cfg, enc_graph);
    auto gallery             = std::make_shared<irt::search::RoiGallery>(encoder);

    const cv::Mat red(64, 64, CV_8UC3, cv::Scalar(10, 10, 230));
    gallery->add(red, std::vector<cv::Rect>{{0, 0, 64, 64}}, std::vector<int64_t>{101});
    const auto task = irt::Task().detect(detector).crop().encode(encoder).search(gallery, 1);

    irt::TaskStream stream(task, {.max_inflight = 1, .batch_size = 1, .batch_wait = std::chrono::milliseconds(200)});
    auto            req1 = stream.submit(red);
    try
    {
        (void)stream.submit(red);
        FAIL() << "Expected second submit at max_inflight=1 to throw Status::NOT_READY";
    }
    catch (const irt::Exception &e)
    {
        EXPECT_EQ(e.code(), irt::Status::NOT_READY);
    }

    const auto out1 = req1.result();
    ASSERT_EQ(out1.size(), 1U);
    EXPECT_EQ(out1[0].hits.at(0).roi_id, 101);

    auto       req3 = stream.submit(red);
    const auto out3 = req3.result();
    ASSERT_EQ(out3.size(), 1U);
    EXPECT_EQ(out3[0].hits.at(0).roi_id, 101);
    stream.close();
}
#endif

TEST(TaskStreamCloseCoordinatorTest, UpstreamThrowStillJoinsWorkerAndUnblocksConcurrentWaiter)
{
    using irt::task::priv::CloseState;
    using irt::task::priv::coordinateSingleCloser;

    std::mutex              mutex;
    std::condition_variable worker_cv;
    std::condition_variable close_cv;
    CloseState              close_state{CloseState::Open};
    std::atomic<bool>       open_flag{true};
    bool                    stop_requested{false};
    int                     upstream_calls{0};
    int                     signal_stop_calls{0};
    int                     join_calls{0};
    int                     finalize_calls{0};

    std::future<void> closer_a;
    std::future<void> closer_b;

    std::thread     worker;
    std::thread::id worker_id{};
    {
        std::lock_guard lock(mutex);
        worker = std::thread([&]
        {
            std::unique_lock lock(mutex);
            worker_cv.wait(lock, [&] { return stop_requested; });
        });
        worker_id = worker.get_id();
    }

    struct ThreadCleanup
    {
        std::mutex              &mutex;
        std::condition_variable &worker_cv;
        std::condition_variable &close_cv;
        CloseState              &close_state;
        bool                    &stop_requested;
        std::thread             &worker;
        ~ThreadCleanup()
        {
            {
                std::lock_guard lock(mutex);
                stop_requested = true;
                close_state    = CloseState::Closed;
            }
            worker_cv.notify_all();
            close_cv.notify_all();
            if (worker.joinable())
                worker.join();
        }
    } cleanup{mutex, worker_cv, close_cv, close_state, stop_requested, worker};

    std::latch allow_throw(1);
    std::latch upstream_entered(1);

    auto run_closer = [&](bool should_throw)
    {
        coordinateSingleCloser(
            mutex, close_cv, close_state, open_flag, worker_id,
            [&]
            {
                ++upstream_calls;
                if (should_throw)
                {
                    upstream_entered.count_down();
                    allow_throw.wait();
                    throw std::runtime_error("injected upstream close failure");
                }
            },
            [&]
            {
                ++signal_stop_calls;
                {
                    std::lock_guard lock(mutex);
                    stop_requested = true;
                }
                worker_cv.notify_all();
            },
            [&]
            {
                ++join_calls;
                if (worker.joinable())
                    worker.join();
            },
            [&] { ++finalize_calls; });
    };

    closer_a = std::async(std::launch::async, [&] { run_closer(true); });
    upstream_entered.wait();

    closer_b = std::async(std::launch::async, [&] { run_closer(false); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_EQ(closer_b.wait_for(std::chrono::milliseconds::zero()), std::future_status::timeout);

    allow_throw.count_down();

    try
    {
        closer_a.get();
        FAIL() << "Expected first closer to rethrow upstream exception";
    }
    catch (const std::runtime_error &e)
    {
        EXPECT_NE(std::string(e.what()).find("injected upstream close failure"), std::string::npos);
    }

    ASSERT_EQ(closer_b.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_NO_THROW(closer_b.get());

    {
        std::lock_guard lock(mutex);
        EXPECT_EQ(close_state, CloseState::Closed);
    }
    EXPECT_FALSE(open_flag.load());
    EXPECT_EQ(upstream_calls, 1);
    EXPECT_EQ(signal_stop_calls, 1);
    EXPECT_EQ(join_calls, 1);
    EXPECT_EQ(finalize_calls, 1);
    EXPECT_FALSE(worker.joinable());

    // Subsequent close calls must be idempotent no-ops.
    EXPECT_NO_THROW(run_closer(false));
    EXPECT_EQ(upstream_calls, 1);
    EXPECT_EQ(signal_stop_calls, 1);
    EXPECT_EQ(join_calls, 1);
    EXPECT_EQ(finalize_calls, 1);
}

TEST(TaskStreamCloseCoordinatorTest, RejectsCloseFromOwnWorkerThread)
{
    using irt::task::priv::CloseState;
    using irt::task::priv::coordinateSingleCloser;

    std::mutex              mutex;
    std::condition_variable close_cv;
    CloseState              close_state{CloseState::Open};
    std::atomic<bool>       open_flag{true};
    bool                    caught_invalid_op{false};
    bool                    upstream_called{false};

    std::thread::id worker_id{};
    std::latch      worker_id_ready(1);
    std::thread     worker([&]
    {
        worker_id_ready.wait();
        try
        {
            coordinateSingleCloser(
                mutex, close_cv, close_state, open_flag, worker_id,
                [&] { upstream_called = true; },
                [] {},
                [] {},
                [] {});
        }
        catch (const irt::Exception &e)
        {
            caught_invalid_op = (e.code() == irt::Status::INVALID_OPERATION);
        }
    });
    worker_id = worker.get_id();
    worker_id_ready.count_down();
    worker.join();

    EXPECT_TRUE(caught_invalid_op);
    EXPECT_FALSE(upstream_called);
    EXPECT_EQ(close_state, CloseState::Open);
    EXPECT_TRUE(open_flag.load());
}
