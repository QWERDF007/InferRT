#include "PyImageView.hpp"
#include <inferrt/features/RegionGallery.hpp>
#include <inferrt/features/RoiPatchLibrary.hpp>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <array>
#include <map>

namespace py = pybind11;
namespace {
using namespace irt::features;
using Path   = std::filesystem::path;
using Images = std::map<int64_t, Path>;

std::vector<cv::Rect2f> toRects(const std::vector<std::array<float, 4>> &boxes)
{
    std::vector<cv::Rect2f> out;
    out.reserve(boxes.size());
    for (const auto &[x, y, w, h] : boxes)
        out.emplace_back(x, y, w, h);
    return out;
}

DinoExclusion parseExclusion(const std::string &exclude)
{
    if (exclude == "none")
        return DinoExclusion::None;
    if (exclude == "roi")
        return DinoExclusion::Roi;
    if (exclude == "image")
        return DinoExclusion::Image;
    throw std::invalid_argument("Expected none, roi or image");
}

template<class Fn>
auto invokeRegionGallery(Fn &&fn)
{
    try
    {
        return std::forward<Fn>(fn)();
    }
    catch (const irt::Exception &e)
    {
        if (e.code() == irt::Status::ERROR_INVALID_ARGUMENT)
            throw py::value_error(e.what());
        throw;
    }
}
} // namespace

void bindRegionGallery(py::module_ &m)
{
    using namespace irt::features;
    py::class_<RoiPatchHit>(m, "PatchHit")
        .def_readonly("roi_id", &RoiPatchHit::roi_id)
        .def_readonly("score", &RoiPatchHit::score);
    py::class_<RoiPatchLibrary::Query>(m, "PatchQuery");
    py::class_<RoiPatchLibrary>(m, "PatchGallery")
        .def(py::init([](const Path &weights, const std::string &method) {
            RoiPatchConfig config;
            if (method == "stretch")
                config.method = RoiPatchMethod::Stretch;
            else if (method == "letterbox")
                config.method = RoiPatchMethod::Letterbox;
            else if (method == "crop")
                config.method = RoiPatchMethod::Crop;
            else
                throw std::invalid_argument("Expected stretch, letterbox or crop");
            py::gil_scoped_release release;
            return std::make_unique<RoiPatchLibrary>(weights, config);
        }), py::arg("weights"), py::arg("method"))
        .def("add", [](RoiPatchLibrary &g, py::array image, const std::vector<std::array<float, 4>> &boxes,
                       const std::vector<int64_t> &ids) {
            auto view  = irt::python::imageView(image, true);
            auto rects = toRects(boxes);
            py::gil_scoped_release release;
            g.append(view, rects, ids);
        }, py::arg("image").noconvert(), py::arg("boxes"), py::arg("ids"))
        .def("encode", [](RoiPatchLibrary &g, py::array image, const std::vector<std::array<float, 4>> &boxes) {
            auto view  = irt::python::imageView(image, true);
            auto rects = toRects(boxes);
            py::gil_scoped_release release;
            return g.encode(view, rects);
        }, py::arg("image").noconvert(), py::arg("boxes"))
        .def("search", py::overload_cast<const RoiPatchLibrary::Query &, int>(&RoiPatchLibrary::search),
             py::arg("query"), py::arg("top_k") = 5, py::call_guard<py::gil_scoped_release>())
        .def("save", &RoiPatchLibrary::saveIndex, py::call_guard<py::gil_scoped_release>())
        .def("load", &RoiPatchLibrary::loadIndex, py::call_guard<py::gil_scoped_release>());
    py::enum_<DinoSearchStatus>(m, "RegionStatus")
        .value("Completed", DinoSearchStatus::Completed)
        .value("Incomplete", DinoSearchStatus::Incomplete)
        .value("Failed", DinoSearchStatus::Failed)
        .value("Cancelled", DinoSearchStatus::Cancelled)
        .value("TimedOut", DinoSearchStatus::TimedOut);
    py::class_<RegionGallery::Query>(m, "RegionQuery");
    py::class_<DinoSearchResult>(m, "RegionHit")
        .def_readonly("image_id", &DinoSearchResult::image_id)
        .def_readonly("score", &DinoSearchResult::score)
        .def_property_readonly("bbox", [](const DinoSearchResult &hit) {
            const auto &b = hit.bbox;
            return py::make_tuple(b.x0, b.y0, b.x1 - b.x0, b.y1 - b.y0);
        });
    py::class_<DinoSearchResponse>(m, "RegionResponse")
        .def_readonly("status", &DinoSearchResponse::status)
        .def_readonly("message", &DinoSearchResponse::message)
        .def_readonly("results", &DinoSearchResponse::results)
        .def("to_json", &dinoSearchResponseToJson);
    py::class_<RegionGallery>(m, "RegionGallery")
        .def_static("build", [](const Path &weights, const std::string &profile, Images images, const Path &index) {
            py::gil_scoped_release release;
            return invokeRegionGallery([&] { return RegionGallery::build(weights, profile, std::move(images), index); });
        }, py::arg("weights"), py::arg("profile"), py::arg("images"), py::arg("index"))
        .def_static("open", [](const Path &weights, const std::string &profile, Images images, const Path &index) {
            py::gil_scoped_release release;
            return invokeRegionGallery([&] { return RegionGallery::open(weights, profile, std::move(images), index); });
        }, py::arg("weights"), py::arg("profile"), py::arg("images"), py::arg("index"))
        .def("__len__", &RegionGallery::size)
        .def("encode", [](const RegionGallery &self, py::array image, std::array<float, 4> roi, bool copy) {
            auto frame = irt::python::imageView(image, copy);
            const auto [x, y, w, h] = roi;
            py::gil_scoped_release release;
            return invokeRegionGallery([&] { return self.encode(frame, cv::Rect2f(x, y, w, h)); });
        }, py::arg("image").noconvert(), py::kw_only(), py::arg("roi"), py::arg("copy") = true)
        .def("find", [](const RegionGallery &self, const RegionGallery::Query &query, int k, int64_t source,
                        const std::string &exclude, int64_t deadline) {
            RegionGalleryFindOptions opts{k, source, parseExclusion(exclude), deadline};
            py::gil_scoped_release release;
            return invokeRegionGallery([&] { return self.find(query, opts); });
        }, py::arg("query"), py::kw_only(), py::arg("top_k") = 20, py::arg("source_id") = -1,
           py::arg("exclude") = "none", py::arg("deadline_ms") = 0);
}
