#include "PyExecutionSummary.hpp"
#include "PyImageView.hpp"

#include <inferrt/features/RoiFeatureEncoder.hpp>
#if INFERRT_BUILD_TENSORRT
#include <inferrt/model/ModelFactory.hpp>
#endif
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <array>
#include <mutex>
#include <variant>

namespace py = pybind11;

namespace {
using namespace irt::features;
using Box     = std::array<float, 4>;
using Polygon = std::vector<std::array<float, 2>>;
using Region  = std::variant<Box, Polygon>;
using Frame   = std::pair<py::array, std::vector<Region>>;

struct Rows
{
    py::array_t<float>            features;
    std::vector<size_t>           indices;
    std::map<size_t, std::string> errors;
};

struct Trace
{
    std::string plan;
    py::list frames;
    std::vector<std::vector<RoiViewTrace>> batches;
    std::vector<size_t> uploaded_frames;
};

RoiRegion toRegion(const Region &region)
{
    if (const auto *b = std::get_if<Box>(&region))
        return {
            {(*b)[0], (*b)[1], (*b)[0] + (*b)[2], (*b)[1] + (*b)[3]},
            {}
        };
    RoiRegion r;
    for (auto [x, y] : std::get<Polygon>(region)) r.polygon.push_back({x, y});
    return r;
}

class Encoder
{
public:
    Encoder(const RoiFeatureConfig &config, const std::filesystem::path &weights)
        : encoder_(config, weights)
    {
    }

    static std::unique_ptr<Encoder> load(const std::filesystem::path &weights, const std::string &model,
                                         const std::string &runtime, size_t max_batch, const std::string &preprocess,
                                         int max_detail_views, int patch_size)
    {
        RoiFeatureConfig config;
        config.model_name         = model;
#if INFERRT_BUILD_TENSORRT
        config.patch_size = irt::model::describePatchTokens(model).patch_size;
        if (patch_size && patch_size != config.patch_size)
            throw std::invalid_argument("patch_size conflicts with registered model");
#else
        if (patch_size <= 0)
            throw std::invalid_argument("External patch graphs require a positive patch_size");
        config.patch_size = patch_size;
        config.model_precision = irt::model::ModelPrecision::FP32;
#endif
        config.model_runtime      = irt::model::ModelRuntime::parse(runtime);
        config.model_batch_size   = max_batch;
        config.preprocess_backend = irt::parsePreprocessBackend(preprocess);
        config.max_detail_views   = max_detail_views;
        return std::make_unique<Encoder>(config, weights);
    }

    int dimension() const
    {
        return encoder_.featureDim();
    }

    RoiFeatureWorkStats stats()
    {
        std::lock_guard lock(mutex_);
        return encoder_.workStats();
    }

    std::string explain()
    {
        std::lock_guard lock(mutex_);
        return encoder_.explain();
    }

    irt::ExecutionSummary executionSummary()
    {
        std::lock_guard lock(mutex_);
        return encoder_.executionSummary();
    }

    py::list batch(std::vector<Frame> inputs, bool return_details, bool copy)
    {
        auto frames = prepare(inputs, copy);
        std::vector<RoiFrameFeatures> results;
        {
            py::gil_scoped_release release;
            std::lock_guard        lock(mutex_);
            results = encoder_.extractFrames(frames);
        }
        return toPython(results, return_details);
    }

    Trace trace(std::vector<Frame> inputs, bool copy)
    {
        auto frames = prepare(inputs, copy);
        RoiEncodingTrace result;
        {
            py::gil_scoped_release release;
            std::lock_guard        lock(mutex_);
            result = encoder_.trace(frames);
        }
        return {std::move(result.plan), toPython(result.frames, true), std::move(result.batches),
                std::move(result.uploaded_frames)};
    }

private:
    // Keep inputs (including contiguous replacements) alive through the native call.
    static std::vector<RoiFrame> prepare(std::vector<Frame> &inputs, bool copy)
    {
        std::vector<RoiFrame> frames;
        frames.reserve(inputs.size());
        for (auto &[image, regions] : inputs)
        {
            auto &frame = frames.emplace_back();
            frame.image = irt::python::imageView(image, copy);
            frame.regions.reserve(regions.size());
            for (const auto &region : regions) frame.regions.push_back(toRegion(region));
        }
        return frames;
    }

    py::list toPython(std::vector<RoiFrameFeatures> &results, bool return_details) const
    {
        py::list output;
        for (size_t f = 0; f < results.size(); ++f)
        {
            auto &result = results[f];
            if (!return_details && !result.errors.empty())
            {
                const auto &[index, reason] = *result.errors.begin();
                throw py::value_error("frame " + std::to_string(f) + ", ROI " + std::to_string(index) + ": " + reason);
            }
            py::array_t<float> matrix({py::ssize_t(result.indices.size()), py::ssize_t(dimension())});
            std::copy(result.features.begin(), result.features.end(), matrix.mutable_data());
            if (return_details)
                output.append(py::cast(Rows{std::move(matrix), std::move(result.indices), std::move(result.errors)}));
            else
                output.append(matrix);
        }
        return output;
    }

    std::mutex        mutex_;
    RoiFeatureEncoder encoder_;
};
} // namespace

void bindRoiEncoder(py::module_ &m)
{
    py::class_<Rows>(m, "RoiFrameFeatures")
        .def_readonly("features", &Rows::features)
        .def_readonly("indices", &Rows::indices)
        .def_readonly("errors", &Rows::errors);
    py::class_<RoiFeatureWorkStats>(m, "RoiFeatureWorkStats")
        .def_readonly("decoded_images", &RoiFeatureWorkStats::decoded_images)
        .def_readonly("encoded_views", &RoiFeatureWorkStats::encoded_views)
        .def_readonly("forward_batches", &RoiFeatureWorkStats::forward_batches);
    auto rect = [](const cv::Rect &r) { return py::make_tuple(r.x, r.y, r.width, r.height); };
    py::class_<RoiViewTrace>(m, "RoiViewTrace")
        .def_readonly("frame", &RoiViewTrace::frame)
        .def_readonly("region", &RoiViewTrace::region)
        .def_readonly("view", &RoiViewTrace::view)
        .def_property_readonly("crop", [rect](const RoiViewTrace &v) { return rect(v.crop); })
        .def_property_readonly("placement", [rect](const RoiViewTrace &v) { return rect(v.placement); });
    py::class_<Trace>(m, "RoiEncodingTrace")
        .def_readonly("plan", &Trace::plan)
        .def_readonly("frames", &Trace::frames)
        .def_readonly("batches", &Trace::batches)
        .def_readonly("uploaded_frames", &Trace::uploaded_frames);
    py::class_<Encoder>(m, "RoiEncoder")
        .def_static("load", &Encoder::load, py::arg("weights"), py::kw_only(),
                    py::arg("model") = kDefaultRoiFeatureModelName, py::arg("runtime") = defaultFeatureRuntime().toString(),
                    py::arg("max_batch") = 4, py::arg("preprocess") = "cpu", py::arg("max_detail_views") = 0,
                    py::arg("patch_size") = 0,
                    py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("feature_dim", &Encoder::dimension)
        .def_property_readonly("execution_summary", [](Encoder &self) {
            return irt::python::executionSummaryToDict(self.executionSummary());
        })
        .def("explain", &Encoder::explain, py::call_guard<py::gil_scoped_release>())
        .def("trace", &Encoder::trace, py::arg("frames"), py::kw_only(), py::arg("copy") = true)
        .def("stats", &Encoder::stats, py::call_guard<py::gil_scoped_release>())
        .def("batch", &Encoder::batch, py::arg("frames"), py::kw_only(), py::arg("return_details") = false,
             py::arg("copy") = true)
        .def(
            "__call__",
            [](Encoder &self, py::array image, std::vector<Region> regions, bool details, bool copy) -> py::object
            {
                std::vector<Frame> frames;
                frames.emplace_back(std::move(image), std::move(regions));
                auto output = self.batch(std::move(frames), details, copy);
                return output[0];
            },
            py::arg("image").noconvert(), py::arg("regions"), py::kw_only(), py::arg("return_details") = false,
            py::arg("copy") = true);
}
