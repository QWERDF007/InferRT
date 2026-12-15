#pragma once

#include "PyExecutionSummary.hpp"
#include "PyImageView.hpp"
#include <inferrt/model/Classifier.hpp>
#include <inferrt/model/InstanceSegmenter.hpp>
#include <pybind11/stl.h>

#ifndef INFERRT_BUILD_TENSORRT
#    define INFERRT_BUILD_TENSORRT 0
#endif
#ifndef INFERRT_BUILD_ONNX
#    define INFERRT_BUILD_ONNX 0
#endif
#ifndef INFERRT_BUILD_OPENVINO
#    define INFERRT_BUILD_OPENVINO 0
#endif
#ifndef INFERRT_PYTHON_HAS_ENGINE
#    define INFERRT_PYTHON_HAS_ENGINE 0
#endif

#if INFERRT_PYTHON_HAS_ENGINE
#    include "PyImageStream.hpp"
#endif

namespace irt::python {
inline void bindBackendFlags(py::module_ &m)
{
    m.attr("tensorrt_enabled")    = py::bool_(INFERRT_BUILD_TENSORRT != 0);
    m.attr("onnxruntime_enabled") = py::bool_(INFERRT_BUILD_ONNX != 0);
    m.attr("openvino_enabled")    = py::bool_(INFERRT_BUILD_OPENVINO != 0);
}

inline void bindImageTasks(py::module_ &m)
{
    py::enum_<irt::model::ModelPrecision>(m, "ModelPrecision")
        .value("FP32", irt::model::ModelPrecision::FP32)
        .value("FP16", irt::model::ModelPrecision::FP16)
        .value("FP8", irt::model::ModelPrecision::FP8);
    const auto runtime_default = model::defaultImageRuntime().toString();
    py::class_<irt::Classification>(m, "Classification")
        .def_readonly("class_id", &irt::Classification::class_id)
        .def_readonly("label", &irt::Classification::label)
        .def_readonly("logit", &irt::Classification::logit)
        .def_readonly("score", &irt::Classification::score);
    py::class_<irt::Classifier>(m, "Classifier")
#if INFERRT_PYTHON_HAS_ENGINE
        .def("stream", [](const irt::Classifier &task, size_t limit, int batch, int wait, int top_k) {
            py::gil_scoped_release release;
            return irt::engine::openStream(task, {limit, batch, std::chrono::milliseconds(wait)}, top_k);
        }, py::kw_only(), py::arg("max_inflight") = 8, py::arg("batch_size") = 1, py::arg("batch_wait_ms") = 0,
           py::arg("top_k") = 1)
#endif
        .def_static("load", [](const std::string &path, std::string runtime, std::string model,
                               std::vector<std::string> labels, std::optional<std::pair<int, int>> size,
                               int classes, int max_batch,
                               std::optional<model::ModelPrecision> precision, bool strict) {
            irt::ClassifierConfig config;
            config.runtime = std::move(runtime);
            config.model = std::move(model);
            config.max_batch = max_batch;
            config.precision = precision;
            config.strict_precision = strict;
            if (size) config.input_size = cv::Size(size->first, size->second);
            config.classes = classes;
            config.labels = std::move(labels);
            py::gil_scoped_release release;
            return irt::Classifier::load(path, std::move(config));
        }, py::arg("path"), py::kw_only(), py::arg("runtime") = runtime_default, py::arg("model") = "",
           py::arg("labels") = std::vector<std::string>{}, py::arg("input_size") = py::none(),
           py::arg("classes") = 0, py::arg("max_batch") = 1,
           py::arg("precision") = py::none(), py::arg("strict_precision") = false)
        .def_property_readonly("input_size", [](const irt::Classifier &classifier) {
            const auto size = classifier.inputSize();
            return py::make_tuple(size.width, size.height);
        })
        .def_property_readonly("execution_summary", [](const irt::Classifier &classifier) {
            return irt::python::executionSummaryToDict(classifier.executionSummary());
        })
        .def("explain", &irt::Classifier::explain)
        .def("__call__", [](irt::Classifier &classifier, py::array image, int k, bool copy) {
            const auto view = irt::python::imageView(image, copy);
            py::gil_scoped_release release;
            return classifier.classify(view, k);
        }, py::arg("image").noconvert(), py::kw_only(), py::arg("top_k") = 1, py::arg("copy") = true)
        .def("batch", [](irt::Classifier &classifier, std::vector<py::array> images, int k, bool copy) {
            const auto views = irt::python::imageViews(images, copy);
            py::gil_scoped_release release;
            return classifier.classifyBatch(views, k);
        }, py::arg("images").noconvert(), py::kw_only(), py::arg("top_k") = 1, py::arg("copy") = true);

    py::class_<irt::Detection>(m, "Detection")
        .def_readonly("score", &irt::Detection::score)
        .def_readonly("class_id", &irt::Detection::class_id)
        .def_readonly("label", &irt::Detection::label)
        .def_property_readonly("box", [](const irt::Detection &d) {
            return py::make_tuple(d.box.x, d.box.y, d.box.width, d.box.height);
        });
    py::class_<irt::Instance, irt::Detection>(m, "Instance")
        .def_property_readonly("mask", [](py::object owner) {
            const auto &mask = owner.cast<const irt::Instance &>().mask;
            return py::array_t<uint8_t>({mask.rows, mask.cols}, {py::ssize_t(mask.step[0]), py::ssize_t(1)},
                                        mask.data, owner);
        });
    py::class_<irt::InstanceSegmenter>(m, "InstanceSegmenter")
#if INFERRT_PYTHON_HAS_ENGINE
        .def("stream", &irt::python::openImageStream<irt::InstanceSegmenter>, py::kw_only(),
             py::arg("max_inflight") = 8, py::arg("batch_size") = 1, py::arg("batch_wait_ms") = 0)
#endif
        .def_static("load", [](const std::string &path, std::string runtime, std::string model,
                               std::vector<std::string> labels, float score, float nms, int limit,
                               std::optional<std::pair<int,int>> size, int classes, int max_batch, float threshold,
                               std::optional<model::ModelPrecision> precision, bool strict) {
            irt::InstanceSegmenterConfig config;
            config.runtime = std::move(runtime);
            config.model = std::move(model);
            config.max_batch = max_batch;
            config.precision = precision;
            config.strict_precision = strict;
            config.options = {score, nms, limit, std::move(labels)};
            if (size) config.options.input_size = cv::Size(size->first, size->second);
            config.options.classes = classes;
            config.mask_threshold = threshold;
            py::gil_scoped_release release;
            return irt::InstanceSegmenter::load(path, std::move(config));
        }, py::arg("path"), py::kw_only(), py::arg("runtime") = runtime_default, py::arg("model") = "",
           py::arg("labels") = std::vector<std::string>{}, py::arg("min_score") = .35f,
           py::arg("nms_threshold") = .5f, py::arg("max_instances") = 20, py::arg("input_size") = py::none(),
           py::arg("classes") = 0, py::arg("max_batch") = 1, py::arg("mask_threshold") = 0.f,
           py::arg("precision") = py::none(), py::arg("strict_precision") = false)
        .def_property_readonly("input_size", [](const irt::InstanceSegmenter &task) {
            const auto size = task.inputSize();
            return py::make_tuple(size.width, size.height);
        })
        .def_property_readonly("execution_summary", [](const irt::InstanceSegmenter &task) {
            return irt::python::executionSummaryToDict(task.executionSummary());
        })
        .def("explain", &irt::InstanceSegmenter::explain)
        .def("__call__", [](irt::InstanceSegmenter &task, py::array image, std::optional<float> score, bool copy) {
            const auto view = irt::python::imageView(image, copy);
            py::gil_scoped_release release;
            return task.segment(view, score);
        }, py::arg("image").noconvert(), py::kw_only(), py::arg("min_score") = py::none(), py::arg("copy") = true)
        .def("batch", [](irt::InstanceSegmenter &task, std::vector<py::array> images,
                         std::optional<float> score, bool copy) {
            const auto views = irt::python::imageViews(images, copy);
            py::gil_scoped_release release;
            return task.segmentBatch(views, score);
        }, py::arg("images").noconvert(), py::kw_only(), py::arg("min_score") = py::none(), py::arg("copy") = true);

    py::class_<irt::Detector, std::shared_ptr<irt::Detector>>(m, "Detector")
#if INFERRT_PYTHON_HAS_ENGINE
        .def("stream", &irt::python::openImageStream<irt::Detector>, py::kw_only(),
             py::arg("max_inflight") = 8, py::arg("batch_size") = 1, py::arg("batch_wait_ms") = 0)
#endif
        .def_static("load", [](const std::string &path, std::string runtime, std::string model,
                               std::vector<std::string> labels, float score, float nms, int limit,
                               std::optional<std::pair<int,int>> size, int classes, int max_batch,
                               std::optional<model::ModelPrecision> precision, bool strict) {
            irt::DetectorConfig config;
            config.runtime = std::move(runtime);
            config.max_batch = max_batch;
            config.precision = precision;
            config.strict_precision = strict;
            config.model = std::move(model);
            config.options = {score, nms, limit, std::move(labels)};
            if (size) config.options.input_size = cv::Size(size->first, size->second);
            config.options.classes = classes;
            py::gil_scoped_release release;
            return irt::Detector::load(path, std::move(config));
        }, py::arg("path"), py::kw_only(), py::arg("runtime") = runtime_default, py::arg("model") = "",
           py::arg("labels") = std::vector<std::string>{}, py::arg("min_score") = .25f,
           py::arg("nms_threshold") = .45f, py::arg("max_detections") = 300,
           py::arg("input_size") = py::none(), py::arg("classes") = 0, py::arg("max_batch") = 1,
           py::arg("precision") = py::none(), py::arg("strict_precision") = false)
        .def_property_readonly("input_size", [](const irt::Detector &d) {
            const auto size = d.inputSize();
            return py::make_tuple(size.width, size.height);
        })
        .def_property_readonly("execution_summary", [](const irt::Detector &d) {
            return irt::python::executionSummaryToDict(d.executionSummary());
        })
        .def("explain", &irt::Detector::explain)
        .def("__call__", [](irt::Detector &detector, py::array image, std::optional<float> score, bool copy) {
            const auto view = irt::python::imageView(image, copy);
            py::gil_scoped_release release;
            return detector.detect(view, score);
        }, py::arg("image").noconvert(), py::kw_only(), py::arg("min_score") = py::none(), py::arg("copy") = true)
        .def("batch", [](irt::Detector &detector, std::vector<py::array> images,
                                std::optional<float> score, bool copy) {
            const auto views = irt::python::imageViews(images, copy);
            py::gil_scoped_release release;
            return detector.detectBatch(views, score);
        }, py::arg("images").noconvert(), py::kw_only(), py::arg("min_score") = py::none(), py::arg("copy") = true);
}
} // namespace irt::python
