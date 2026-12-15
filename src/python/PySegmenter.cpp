#include "PyImageView.hpp"

#include <inferrt/features/SAMImagePredictor.hpp>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <array>

namespace py = pybind11;
using namespace irt::features;

namespace {
using Points = std::vector<std::array<float, 2>>;
using Box    = std::optional<std::array<float, 4>>;

SAMImagePrompt makePrompt(const Points &points, const Points &negative, const Box &box, const py::object &mask_input)
{
    SAMImagePrompt prompt;
    if (!mask_input.is_none())
    {
        if (!py::isinstance<py::array_t<float>>(mask_input))
            throw py::type_error("mask_input requires float32 low resolution logits");
        auto logits = py::array_t<float, py::array::c_style>::ensure(mask_input);
        if (!logits || logits.ndim() != 2 || logits.shape(0) <= 0 || logits.shape(0) != logits.shape(1))
            throw py::value_error("Expected square 2D SAM logits");
        prompt.mask_input.assign(logits.data(), logits.data() + logits.size());
    }
    for (auto p : points) prompt.points.push_back({p[0], p[1], 1});
    for (auto p : negative) prompt.points.push_back({p[0], p[1], 0});
    if (box)
        prompt.box = SAMPromptBox{(*box)[0], (*box)[1], (*box)[0] + (*box)[2], (*box)[1] + (*box)[3]};
    return prompt;
}

py::array_t<uint8_t> mask(const SAMImagePrediction &prediction)
{
    py::array_t<uint8_t> pixels({prediction.height, prediction.width});
    std::transform(prediction.binary_masks.begin(), prediction.binary_masks.end(), pixels.mutable_data(),
                   [](auto value) { return value ? 255 : 0; });
    return pixels;
}

struct MaskResult
{
    py::array_t<uint8_t> mask;
    py::array_t<float>   low_res_logits;
    float                score;
};

template<class Predict>
py::object predictMask(Predict predict, const Points &points, const Points &negative, const Box &box,
                       const py::object &mask_input, bool details)
{
    const auto         prompt = makePrompt(points, negative, box, mask_input);
    SAMImagePrediction result;
    {
        py::gil_scoped_release release;
        result = predict(prompt);
    }
    if (!details)
        return mask(result);
    py::array_t<float> logits({result.low_res_height, result.low_res_width});
    std::copy(result.low_res_masks.begin(), result.low_res_masks.end(), logits.mutable_data());
    return py::cast(MaskResult{mask(result), std::move(logits), result.iou_predictions.at(0)});
}
} // namespace

void bindSegmenter(py::module_ &m)
{
    using Predictor = SAMImagePredictor;
    py::class_<MaskResult>(m, "SAMMask")
        .def_readonly("mask", &MaskResult::mask)
        .def_readonly("low_res_logits", &MaskResult::low_res_logits)
        .def_readonly("score", &MaskResult::score);
    py::class_<Predictor>(m, "Segmenter")
        .def_static(
            "load",
            [](const std::filesystem::path &path, const std::string &model, const std::string &runtime,
               const std::string &preprocess)
            {
                SAMImagePredictorConfig config;
                config.model_name         = model;
                config.model_runtime      = irt::model::ModelRuntime::parse(runtime);
                config.preprocess_backend = irt::parsePreprocessBackend(preprocess);
                config.resize_mode        = model.starts_with("sam2") ? SAMImageResizeMode::StretchSquare
                                                                      : SAMImageResizeMode::ResizeLongestSide;
                py::gil_scoped_release release;
                Predictor              task(config);
                task.load(path);
                return task;
            },
            py::arg("path"), py::kw_only(), py::arg("model") = kDefaultSAMImagePredictorModelName,
            py::arg("runtime") = "tensorrt", py::arg("preprocess") = "cpu")
        .def("reload", &Predictor::load, py::arg("path"), py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("can_encode", &Predictor::canEncode)
        .def_property_readonly("encoding_count", &Predictor::encodingCount)
        .def(
            "encode",
            [](Predictor &task, py::array image)
            {
                auto                   frame = irt::python::imageView(image, true);
                py::gil_scoped_release release;
                return task.encode(frame);
            },
            py::arg("image").noconvert())
        .def(
            "predict",
            [](Predictor &task, py::array image, const Points &points, const Points &negative, const Box &box,
               py::object mask_input, bool details)
            {
                auto frame = irt::python::imageView(image, true);
                return predictMask([&](const SAMImagePrompt &p) { return task.predict(frame, p); }, points, negative,
                                   box, mask_input, details);
            },
            py::arg("image").noconvert(), py::kw_only(), py::arg("points") = Points{},
            py::arg("negative_points") = Points{}, py::arg("box") = py::none(), py::arg("mask_input") = py::none(),
            py::arg("return_details") = false);
    py::class_<SAMImageSession>(m, "SAMImageSession")
        .def(
            "predict",
            [](const SAMImageSession &session, const Points &points, const Points &negative, const Box &box,
               py::object mask_input, bool details)
            {
                return predictMask([&](const SAMImagePrompt &p) { return session.predict(p); }, points, negative, box,
                                   mask_input, details);
            },
            py::kw_only(), py::arg("points") = Points{}, py::arg("negative_points") = Points{},
            py::arg("box") = py::none(), py::arg("mask_input") = py::none(), py::arg("return_details") = false);
}
