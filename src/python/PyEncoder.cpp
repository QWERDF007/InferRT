#include "PyExecutionSummary.hpp"
#include "PyImageView.hpp"
#include <inferrt/features/ImageFeatureEncoder.hpp>

#ifndef INFERRT_BUILD_TENSORRT
#    define INFERRT_BUILD_TENSORRT 0
#endif
#ifndef INFERRT_PYTHON_HAS_TASK
#    define INFERRT_PYTHON_HAS_TASK 0
#endif

#if INFERRT_PYTHON_HAS_TASK
#    include "PyImageStream.hpp"
#    include <inferrt/task/FeatureStream.hpp>
#endif
#if INFERRT_BUILD_TENSORRT
#    include <inferrt/features/RegionMatcher.hpp>
#endif
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <memory>
#include <optional>

namespace py = pybind11;

namespace {
using irt::features::ImageFeatureEncoder;

#if INFERRT_BUILD_TENSORRT
using Exclusion = std::optional<std::array<int, 4>>;

std::optional<cv::Rect> rectangle(const Exclusion &exclude)
{
    if (!exclude)
        return {};
    auto [x, y, w, h] = *exclude;
    return cv::Rect(x, y, w, h);
}

#endif

std::shared_ptr<ImageFeatureEncoder> loadEncoder(const std::filesystem::path &weights, const std::string &model,
                                                 const std::string &feature, const std::string &runtime,
                                                 size_t max_batch, const std::string &preprocess,
                                                 irt::model::ModelPrecision precision)
{
    auto config               = ImageFeatureEncoder::configFor(model, feature);
    config.model_runtime      = irt::model::ModelRuntime::parse(runtime);
    config.model_precision    = precision;
    config.model_batch_size   = max_batch;
    config.preprocess_backend = irt::parsePreprocessBackend(preprocess);
    return std::make_shared<ImageFeatureEncoder>(config, weights);
}

py::array_t<float> encode(ImageFeatureEncoder &encoder, std::vector<py::array> images, bool raw, bool copy, bool single)
{
    const auto               views = irt::python::imageViews(images, copy);
    std::vector<py::ssize_t> shape;
    if (!single)
        shape.push_back(static_cast<py::ssize_t>(views.size()));
    if (raw)
    {
        const auto sample = encoder.featureShape();
        shape.insert(shape.end(), sample.dims.begin(), sample.dims.end());
    }
    else
        shape.push_back(encoder.featureDim());
    if (views.empty())
        return py::array_t<float>(shape);

    using Storage = std::vector<float>;
    auto values   = std::make_unique<Storage>();
    {
        py::gil_scoped_release release;
        *values = raw ? encoder.extractTensorBatch(views) : encoder.extractBatch(views);
    }
    // Transfer the result allocation to NumPy. No view points into the next inference's scratch.
    auto       *data = values->data();
    py::capsule owner(values.get(), [](void *p) { delete static_cast<Storage *>(p); });
    values.release();
    return py::array_t<float>(shape, data, owner);
}
} // namespace

void bindEncoder(py::module_ &m)
{
#if INFERRT_PYTHON_HAS_TASK
    irt::python::bindImageStream<irt::HostTensor>(m, "FeatureStream", "FeatureRequest", [](irt::HostTensor tensor)
    {
        auto        storage = std::make_unique<irt::HostTensor>(std::move(tensor));
        auto       *data    = storage->asMutableSpan<float>().data();
        const auto &dims    = storage->shape().dims;
        py::capsule owner(storage.get(), [](void *p) { delete static_cast<irt::HostTensor *>(p); });
        storage.release();
        return py::array_t<float>(dims, data, owner);
    });
#endif
#if INFERRT_BUILD_TENSORRT
    const auto default_precision = irt::model::ModelPrecision::FP16;
#else
    const auto default_precision = irt::model::ModelPrecision::FP32;
#endif
    py::class_<ImageFeatureEncoder, std::shared_ptr<ImageFeatureEncoder>>(m, "Encoder")
#if INFERRT_PYTHON_HAS_TASK
        .def("stream", [](const ImageFeatureEncoder &encoder, size_t limit, int batch, int wait, bool raw,
                          std::optional<std::pair<int, int>> size)
        {
            py::gil_scoped_release release;
            using namespace irt::engine;
            const auto output = raw ? FeatureOutput::Raw : FeatureOutput::Vector;
            if (size && (size->first <= 0 || size->second <= 0))
                throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Expected positive max_source_size");
            return openStream(encoder, {limit, batch, std::chrono::milliseconds(wait)}, output,
                              size ? cv::Size(size->first, size->second) : cv::Size{});
        }, py::kw_only(), py::arg("max_inflight") = 8, py::arg("batch_size") = 1, py::arg("batch_wait_ms") = 0,
           py::arg("raw") = false, py::arg("max_source_size") = py::none(),
           "Open a bounded BGR stream. CUDA preprocessing requires max_source_size=(width, height).")
#endif
        .def_static("load", &loadEncoder, py::arg("weights"), py::kw_only(), py::arg("model"), py::arg("feature") = "",
                    py::arg("runtime") = irt::features::defaultFeatureRuntime().toString(), py::arg("max_batch") = 1,
                    py::arg("preprocess") = "cpu", py::arg("precision") = default_precision,
                    py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("feature", &ImageFeatureEncoder::featureName)
        .def_property_readonly("feature_dim", &ImageFeatureEncoder::featureDim)
        .def_property_readonly("feature_shape",
                               [](const ImageFeatureEncoder &e) { return py::tuple(py::cast(e.featureShape().dims)); })
        .def_property_readonly("max_batch", &ImageFeatureEncoder::maxBatchSize)
        .def_property_readonly(
            "input_size", [](const ImageFeatureEncoder &e) { return py::make_tuple(e.inputWidth(), e.inputHeight()); })
        .def_property_readonly("execution_summary", [](const ImageFeatureEncoder &e) {
            return irt::python::executionSummaryToDict(e.executionSummary());
        })
        .def("explain", &ImageFeatureEncoder::explain)
        .def(
            "__call__", [](ImageFeatureEncoder &e, py::array image, bool raw, bool copy)
            { return encode(e, {std::move(image)}, raw, copy, true); }, py::arg("image"), py::kw_only(),
            py::arg("raw") = false, py::arg("copy") = true,
            "Encode a uint8 BGR image as an L2 vector or the original feature tensor (raw=True).")
        .def(
            "batch", [](ImageFeatureEncoder &e, std::vector<py::array> images, bool raw, bool copy)
            { return encode(e, std::move(images), raw, copy, false); }, py::arg("images"), py::kw_only(),
            py::arg("raw") = false, py::arg("copy") = true,
            "Encode in input order. The leading axis always equals the number of images.");

#if INFERRT_BUILD_TENSORRT
    using namespace irt::features;
    py::class_<RegionMatch>(m, "RegionMatch")
        .def_readonly("score", &RegionMatch::score)
        .def_property_readonly("center", [](const RegionMatch &hit)
        {
            auto p = hit.center();
            return py::make_tuple(p.x, p.y);
        })
        .def_property_readonly("bbox", [](const RegionMatch &hit)
        {
            const auto &r = hit.bbox;
            return py::make_tuple(r.x, r.y, r.width, r.height);
        });
    py::enum_<RegionSource>(m, "RegionSource")
        .value("NCC", RegionSource::NCC)
        .value("SHAPE", RegionSource::Shape)
        .value("PATCH", RegionSource::Patch);
    py::class_<RegionCandidate>(m, "RegionCandidate")
        .def_readonly("match", &RegionCandidate::match)
        .def_readonly("source", &RegionCandidate::source)
        .def_readonly("proposal_score", &RegionCandidate::proposal_score)
        .def_readonly("rank", &RegionCandidate::rank);
    py::class_<RegionRanking>(m, "RegionRanking")
        .def_property_readonly("candidates", [](const RegionRanking &r) { return r.candidates(); })
        .def("select", &RegionRanking::select, py::kw_only(), py::arg("top_k") = 20, py::arg("min_score") = 0.f);
    py::class_<RegionMatcher>(m, "RegionMatcher")
        .def(py::init<std::shared_ptr<ImageFeatureEncoder>>(), py::arg("encoder").none(false))
        .def("rank", [](const RegionMatcher &matcher, py::array image, py::array sample, int limit,
                        Exclusion exclude, std::optional<RegionSource> source, bool copy)
        {
            auto view = irt::python::imageView(image, copy);
            auto crop = irt::python::imageView(sample, copy);
            py::gil_scoped_release release;
            return matcher.rank(view, crop, {limit, rectangle(exclude), source});
        }, py::arg("image").noconvert(), py::arg("sample").noconvert(), py::kw_only(),
           py::arg("candidate_limit") = 32, py::arg("exclude") = py::none(),
           py::arg("source") = py::none(), py::arg("copy") = true)
        .def("find", [](const RegionMatcher &matcher, py::array image, py::array sample, float min_score, int top_k,
                        Exclusion exclude, bool copy)
        {
            auto view = irt::python::imageView(image, copy);
            auto crop = irt::python::imageView(sample, copy);
            py::gil_scoped_release release;
            return matcher.find(view, crop, {min_score, top_k, rectangle(exclude)});
        }, py::arg("image").noconvert(), py::arg("sample").noconvert(), py::kw_only(), py::arg("min_score") = 0.f,
           py::arg("top_k") = 20, py::arg("exclude") = py::none(), py::arg("copy") = true);
#endif
}
