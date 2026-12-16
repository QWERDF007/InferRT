#pragma once

#include "PyImageView.hpp"

#include <inferrt/engine/ImageStream.hpp>
#include <inferrt/model/Classifier.hpp>
#include <inferrt/model/InstanceSegmenter.hpp>
#include <pybind11/stl.h>

namespace irt::python {
// Resolve the loop only when awaited. No Python callbacks run on engine threads.
inline py::object inWorker(py::object method)
{
    return py::module_::import("asyncio").attr("to_thread")(std::move(method));
}

template<class Result, class Request = engine::ImageRequest<Result>, class Stream = engine::ImageStream<Result>,
         class Convert = std::identity>
void bindImageStream(py::module_ &m, const char *stream_name, const char *request_name, Convert convert = {})
{
    using Release = py::call_guard<py::gil_scoped_release>;
    py::class_<Request>(m, request_name)
        .def_property_readonly("id", &Request::id)
        .def("done", &Request::done)
        .def("cancel", &Request::cancel, Release{})
        .def("__await__", [](py::object request) {
            return inWorker(request.attr("result")).attr("__await__")();
        })
        .def(
            "wait_for",
            [](const Request &request, int timeout)
            {
                if (timeout < 0)
                    throw Exception(Status::ERROR_INVALID_ARGUMENT, "timeout_ms must be nonnegative");
                return request.waitFor(std::chrono::milliseconds(timeout));
            },
            py::arg("timeout_ms"), Release{})
        .def("result", [convert](const Request &request)
        {
            auto value = [&]
            {
                py::gil_scoped_release release;
                return request.result();
            }();
            return convert(std::move(value));
        });
    py::class_<Stream>(m, stream_name)
        .def(
            "submit",
            [](Stream &stream, py::array image, int deadline)
            {
                auto                   view = imageView(image, true);
                py::gil_scoped_release release;
                return stream.submit(view, std::chrono::milliseconds(deadline));
            },
            py::arg("image").noconvert(), py::kw_only(), py::arg("deadline_ms") = 0)
        .def("metrics", &Stream::metrics, Release{})
        .def("close", &Stream::close, Release{})
        .def("__aenter__", [](py::object stream) {
            auto ready = py::module_::import("asyncio").attr("get_running_loop")().attr("create_future")();
            ready.attr("set_result")(stream);
            return ready;
        })
        .def("__aexit__", [](py::object stream, py::object, py::object, py::object) {
            return inWorker(stream.attr("close"));
        })
        .def(
            "__enter__", [](Stream &stream) -> Stream & { return stream; }, py::return_value_policy::reference_internal)
        .def("__exit__",
             [](Stream &stream, py::object, py::object, py::object)
             {
                 py::gil_scoped_release release;
                 stream.close();
             });
}

template<class Task>
auto openImageStream(const Task &task, size_t limit, int batch, int wait)
{
    py::gil_scoped_release release;
    return engine::openStream(task, {limit, batch, std::chrono::milliseconds(wait)});
}

inline void bindEngineStreamTypes(py::module_ &m)
{
    using Metrics = engine::EngineMetricsSnapshot;
    py::class_<Metrics>(m, "EngineMetrics")
        .def_readonly("accepted_requests", &Metrics::accepted_requests)
        .def_readonly("completed_requests", &Metrics::completed_requests)
        .def_readonly("completed_batches", &Metrics::completed_batches)
        .def_readonly("failed_requests", &Metrics::failed_requests)
        .def_readonly("cancelled_requests", &Metrics::cancelled_requests)
        .def_readonly("timed_out_requests", &Metrics::timed_out_requests)
        .def_readonly("queued_requests", &Metrics::queued_requests)
        .def_readonly("inflight_batches", &Metrics::inflight_batches)
        .def_readonly("pinned_memory_capacity_bytes", &Metrics::pinned_memory_capacity_bytes)
        .def_readonly("device_arena_bytes", &Metrics::device_arena_bytes)
        .def_readonly("d2h_bytes", &Metrics::d2h_bytes)
        .def_readonly("materialized_bytes", &Metrics::materialized_bytes);
    bindImageStream<Classifications>(m, "ClassificationStream", "ClassificationRequest");
    bindImageStream<Detections>(m, "DetectionStream", "DetectionRequest");
    bindImageStream<Instances>(m, "InstanceStream", "InstanceRequest");
}
} // namespace irt::python
