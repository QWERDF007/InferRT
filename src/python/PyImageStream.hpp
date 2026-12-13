#pragma once

#include "PyImageView.hpp"

#include <inferrt/engine/ImageStream.hpp>
#include <pybind11/stl.h>

namespace irt::python {
// Resolve the loop only when awaited. No Python callbacks run on engine threads.
inline py::object inWorker(py::object method)
{
    return py::module_::import("asyncio").attr("to_thread")(std::move(method));
}

template<class Result, class Convert = std::identity>
void bindImageStream(py::module_ &m, const char *stream_name, const char *request_name, Convert convert = {})
{
    using Request = engine::ImageRequest<Result>;
    using Stream  = engine::ImageStream<Result>;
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
} // namespace irt::python
