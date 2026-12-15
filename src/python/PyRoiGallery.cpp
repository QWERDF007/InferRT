#include "PyImageView.hpp"
#include <inferrt/search/ImageGallery.hpp>
#include <inferrt/task/Task.hpp>
#ifndef INFERRT_PYTHON_HAS_TASK
#    define INFERRT_PYTHON_HAS_TASK 0
#endif

#if INFERRT_PYTHON_HAS_TASK
#    include "PyImageStream.hpp"
#    include <inferrt/task/TaskStream.hpp>
#endif
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <array>

namespace py = pybind11;

PYBIND11_MODULE(inferrt_search_py, m)
{
    using namespace irt::search;
    using Encoder = irt::features::ImageFeatureEncoder;
    using Query = RoiGallery::Query;
    py::register_local_exception<irt::Exception>(m, "GalleryError", PyExc_ValueError);
    py::class_<FlatIndex>(m, "FlatIndex")
        .def(py::init([](const std::string &backend) {
            if (backend == "cpu") return FlatIndex{FaissBackend::CPU};
            if (backend == "gpu") return FlatIndex{FaissBackend::GPU};
            throw py::value_error("Expected cpu or gpu");
        }), py::arg("backend") = "cpu");
    py::class_<irt::ObjectMatches>(m, "ObjectMatches")
        .def_readonly("detection", &irt::ObjectMatches::detection)
        .def_readonly("hits", &irt::ObjectMatches::hits)
        .def_property_readonly("crop", [](const irt::ObjectMatches &v) {
            return py::make_tuple(v.crop.x, v.crop.y, v.crop.width, v.crop.height);
        });
    py::class_<Query>(m, "RoiQuery");
    py::class_<RoiSearchResult>(m, "RoiHit")
        .def_readonly("score", &RoiSearchResult::score)
        .def_readonly("roi_id", &RoiSearchResult::roi_id);
    py::class_<RoiGallery, std::shared_ptr<RoiGallery>>(m, "RoiGallery")
        .def(py::init<std::shared_ptr<Encoder>, FlatIndex>(), py::arg("encoder"), py::arg("index") = FlatIndex{})
        .def_static("open", [](std::shared_ptr<Encoder> encoder, const std::filesystem::path &path, FlatIndex index) {
            auto gallery = std::make_shared<RoiGallery>(std::move(encoder), index);
            gallery->load(path);
            return gallery;
        }, py::arg("encoder"), py::arg("path"), py::arg("index") = FlatIndex{}, py::call_guard<py::gil_scoped_release>())
        .def("__len__", &RoiGallery::size)
        .def("save", &RoiGallery::save, py::arg("path"), py::call_guard<py::gil_scoped_release>())
        .def("add", [](RoiGallery &g, py::array image, const std::vector<std::array<int, 4>> &boxes,
                       const std::vector<int64_t> &ids, bool copy) {
            auto frame = irt::python::imageView(image, copy);
            std::vector<cv::Rect> regions;
            for (auto [x,y,w,h] : boxes) regions.emplace_back(x,y,w,h);
            py::gil_scoped_release release;
            g.add(frame, regions, ids);
        }, py::arg("image").noconvert(), py::arg("boxes"), py::arg("ids"), py::kw_only(), py::arg("copy") = true)
        .def("encode", [](RoiGallery &g, py::array sample, bool copy) {
            auto view = irt::python::imageView(sample, copy);
            py::gil_scoped_release release;
            return g.encode(view);
        }, py::arg("sample").noconvert(), py::kw_only(), py::arg("copy") = true)
        .def("search", py::overload_cast<const Query &, int>(&RoiGallery::search, py::const_),
             py::arg("query"), py::arg("top_k") = 5, py::call_guard<py::gil_scoped_release>())
        .def("search", [](RoiGallery &g, py::array sample, int k, bool copy) {
            auto view = irt::python::imageView(sample, copy);
            py::gil_scoped_release release;
            return g.search(view, k);
        }, py::arg("sample").noconvert(), py::arg("top_k") = 5, py::kw_only(), py::arg("copy") = true)
        .def("search_batch", [](const RoiGallery &g, std::vector<py::array> samples, int k, bool copy) {
            auto frames = irt::python::imageViews(samples, copy);
            py::gil_scoped_release release;
            return g.searchBatch(frames, k);
        }, py::arg("samples"), py::arg("top_k") = 5, py::kw_only(), py::arg("copy") = true);

    using ImageQuery = ImageGallery::Query;
    py::class_<ImageQuery>(m, "ImageQuery");
    py::class_<ImageSearchResult>(m, "ImageHit")
        .def_readonly("score", &ImageSearchResult::score)
        .def_readonly("image_id", &ImageSearchResult::image_id);
    py::class_<ImageGallery, std::shared_ptr<ImageGallery>>(m, "ImageGallery")
        .def(py::init<std::shared_ptr<Encoder>, FlatIndex>(), py::arg("encoder"), py::arg("index") = FlatIndex{})
        .def_static("open", [](std::shared_ptr<Encoder> encoder, const std::filesystem::path &path, FlatIndex index) {
            auto gallery = std::make_shared<ImageGallery>(std::move(encoder), index);
            gallery->load(path);
            return gallery;
        }, py::arg("encoder"), py::arg("path"), py::arg("index") = FlatIndex{}, py::call_guard<py::gil_scoped_release>())
        .def("__len__", &ImageGallery::size)
        .def("save", &ImageGallery::save, py::arg("path"), py::call_guard<py::gil_scoped_release>())
        .def("add", [](ImageGallery &g, std::vector<py::array> images, const std::vector<int64_t> &ids, bool copy) {
            auto frames = irt::python::imageViews(images, copy);
            py::gil_scoped_release release;
            g.add(frames, ids);
        }, py::arg("images"), py::arg("ids"), py::kw_only(), py::arg("copy") = true)
        .def("add", [](ImageGallery &g, py::array image, int64_t id, bool copy) {
            auto frame = irt::python::imageView(image, copy);
            py::gil_scoped_release release;
            g.add(frame, id);
        }, py::arg("image").noconvert(), py::arg("id"), py::kw_only(), py::arg("copy") = true)
        .def("encode", [](const ImageGallery &g, py::array sample, bool copy) {
            auto view = irt::python::imageView(sample, copy);
            py::gil_scoped_release release;
            return g.encode(view);
        }, py::arg("sample").noconvert(), py::kw_only(), py::arg("copy") = true)
        .def("search", py::overload_cast<const ImageQuery &, int>(&ImageGallery::search, py::const_),
             py::arg("query"), py::arg("top_k") = 5, py::call_guard<py::gil_scoped_release>())
        .def("search", [](const ImageGallery &g, py::array sample, int k, bool copy) {
            auto view = irt::python::imageView(sample, copy);
            py::gil_scoped_release release;
            return g.search(view, k);
        }, py::arg("sample").noconvert(), py::arg("top_k") = 5, py::kw_only(), py::arg("copy") = true)
        .def("search_batch", [](const ImageGallery &g, std::vector<py::array> samples, int k, bool copy) {
            auto frames = irt::python::imageViews(samples, copy);
            py::gil_scoped_release release;
            return g.searchBatch(frames, k);
        }, py::arg("samples"), py::arg("top_k") = 5, py::kw_only(), py::arg("copy") = true);
    py::class_<irt::Task>(m, "Task")
        .def(py::init<>())
        .def("detect", &irt::Task::detect)
        .def("crop", &irt::Task::crop)
        .def("encode", &irt::Task::encode)
        .def("search", &irt::Task::search, py::arg("gallery"), py::arg("top_k") = 3)
        .def("explain", &irt::Task::explain)
        .def("run", [](const irt::Task &task, py::array image) {
            auto view = irt::python::imageView(image, true);
            py::gil_scoped_release release;
            return task.run(view);
        }, py::arg("image").noconvert())
        .def("run_batch", [](const irt::Task &task, std::vector<py::array> images) {
            auto frames = irt::python::imageViews(images, true);
            py::gil_scoped_release release;
            return task.runBatch(frames);
        })
#if INFERRT_PYTHON_HAS_TASK
        .def("stream", [](const irt::Task &task, size_t limit, int batch, int wait) {
            py::gil_scoped_release release;
            return std::make_unique<irt::TaskStream>(
                task, irt::engine::ImageStreamOptions{limit, batch, std::chrono::milliseconds(wait)});
        }, py::kw_only(), py::arg("max_inflight") = 8, py::arg("batch_size") = 1, py::arg("batch_wait_ms") = 0)
#endif
        ;
#if INFERRT_PYTHON_HAS_TASK
    irt::python::bindImageStream<irt::Task::Result, irt::TaskRequest, irt::TaskStream>(
        m, "TaskStream", "TaskRequest");
#endif
}
