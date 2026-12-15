#include <inferrt/vision.hpp>
#include "PyImageView.hpp"
#include <opencv2/imgproc.hpp>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <climits>

namespace py = pybind11;

namespace {
using Rect = std::optional<std::array<int, 4>>;

using Points = py::array_t<double, py::array::c_style | py::array::forcecast>;

std::vector<cv::Point2d> readPoints(const Points &a)
{
    if (a.ndim() != 2 || a.shape(1) != 2)
        throw py::value_error("Expected [N,2] points");
    std::vector<cv::Point2d> points;
    points.reserve(a.shape(0));
    auto rows = a.unchecked<2>();
    for (py::ssize_t i = 0; i < a.shape(0); ++i)
        points.emplace_back(rows(i, 0), rows(i, 1));
    return points;
}

using irt::CircleMeasurement;

py::list coordinates(const std::vector<cv::Point2d> &points)
{
    py::list out;
    for (auto p : points)
        out.append(py::make_tuple(p.x, p.y));
    return out;
}

irt::vision::Transform2D transform(py::object pose)
{
    if (pose.is_none())
        return {};
    if (py::isinstance<irt::Match>(pose))
        return pose.cast<const irt::Match &>().transform;
    auto matrix = Points::ensure(pose);
    if (!matrix || matrix.ndim() != 2 || matrix.shape(0) != 2 || matrix.shape(1) != 3)
        throw py::value_error("Expected Match or 2x3 rigid transform");
    irt::vision::Transform2D t;
    std::copy_n(matrix.data(), 6, t.m.data());
    return t;
}

using irt::python::imageView;
using XY = std::array<double, 2>;

irt::vision::MetrologyObjectParams gaugeOptions(const std::string &edge, int count, double length,
                                                double width, double threshold)
{
    using namespace irt::vision;
    MetrologyObjectParams o;
    o.num_measures = count;
    o.measure_length1 = length;
    o.measure_length2 = width;
    o.measure_threshold = threshold;
    if (edge == "first_positive" || edge == "first_negative")
    {
        o.select = EdgeSelect::First;
        o.transition = edge == "first_positive" ? MetrologyTransition::Positive : MetrologyTransition::Negative;
    }
    else if (edge != "all")
        throw py::value_error("Expected all, first_positive or first_negative");
    return o;
}

py::dict gaugeSettings(const irt::vision::MetrologyObjectParams &o)
{
    using namespace irt::vision;
    py::dict d;
    d["count"] = o.num_measures;
    d["threshold"] = o.measure_threshold;
    d["half_length"] = o.measure_length1;
    d["half_width"] = o.measure_length2;
    d["edge"] = o.select == EdgeSelect::All ? "all" :
                o.transition == MetrologyTransition::Positive ? "first_positive" : "first_negative";
    return d;
}

py::dict lineSettings(const irt::LineGauge &g)
{
    auto d = gaugeSettings(g.options());
    d["start"] = py::make_tuple(g.start().x, g.start().y);
    d["end"] = py::make_tuple(g.end().x, g.end().y);
    return d;
}

template<class Gauge>
irt::LinearMeasurement measureLinear(const Gauge &gauge, py::array image, py::object pose, bool copy)
{
    auto view = imageView(image, copy);
    auto t = transform(pose);
    py::gil_scoped_release release;
    return gauge.measure(view, t);
}

std::optional<cv::Rect> rectangle(const Rect &r)
{
    if (!r)
        return {};
    auto [x, y, w, h] = *r;
    return cv::Rect(x, y, w, h);
}

template<class Matcher>
void bindMatcher(py::module_ &m, const char *name)
{
    using Prepared = typename Matcher::Prepared;
    py::class_<Prepared>(m, (std::string("Prepared") + name).c_str())
        .def("find", [](const Prepared &self, double score, int k, Rect exclude,
                        double overlap, std::optional<py::array> mask, bool copy) {
            auto domain = mask ? imageView(*mask, copy) : cv::Mat{};
            py::gil_scoped_release release;
            return self.find({score, k, rectangle(exclude), overlap}, domain);
        }, py::kw_only(), py::arg("min_score") = .5, py::arg("top_k") = 0,
           py::arg("exclude") = py::none(), py::arg("max_overlap") = .5, py::arg("mask") = py::none(),
           py::arg("copy") = true);

    py::class_<Matcher>(m, name)
        .def("prepare", [](const Matcher &self, py::array image, bool copy) {
            auto view = imageView(image, copy);
            py::gil_scoped_release release;
            return self.prepare(view);
        }, py::arg("image").noconvert(), py::kw_only(), py::arg("copy") = true)
        .def_static("learn", [](py::array image, Rect roi, double extent, int levels, std::optional<py::array> mask,
                                bool copy) {
            auto view = imageView(image, copy);
            auto domain = mask ? imageView(*mask, copy) : cv::Mat{};
            py::gil_scoped_release release;
            return Matcher::learn(view, rectangle(roi), {extent, levels}, domain);
        }, py::arg("image").noconvert(), py::arg("roi") = py::none(), py::kw_only(),
           py::arg("angle_extent") = 2 * std::numbers::pi, py::arg("num_levels") = 0,
           py::arg("mask") = py::none(), py::arg("copy") = true)
        .def("find", [](const Matcher &self, py::array image, double score, int k, Rect exclude,
                        double overlap, std::optional<py::array> mask, bool copy) {
            auto view = imageView(image, copy);
            auto domain = mask ? imageView(*mask, copy) : cv::Mat{};
            py::gil_scoped_release release;
            return self.find(view, {score, k, rectangle(exclude), overlap}, domain);
        }, py::arg("image").noconvert(), py::kw_only(), py::arg("min_score") = .5, py::arg("top_k") = 0,
           py::arg("exclude") = py::none(), py::arg("max_overlap") = .5, py::arg("mask") = py::none(),
           py::arg("copy") = true)
        .def("serialize", [](const Matcher &self) {
            auto bytes = self.serialize();
            return py::bytes(reinterpret_cast<const char *>(bytes.data()), bytes.size());
        })
        .def_static("deserialize", [](py::bytes bytes) {
            const std::string_view data = bytes;
            return Matcher::deserialize({reinterpret_cast<const uint8_t *>(data.data()), data.size()});
        });
}
} // namespace

PYBIND11_MODULE(inferrt_vision_py, m)
{
    py::register_local_exception<irt::Exception>(m, "VisionError", PyExc_ValueError);
    py::class_<irt::Match>(m, "Match")
        .def_property_readonly("center", [](const irt::Match &hit) { return py::make_tuple(hit.center.x, hit.center.y); })
        .def_readonly("angle", &irt::Match::angle)
        .def_readonly("scale", &irt::Match::scale)
        .def_readonly("score", &irt::Match::score)
        .def_property_readonly("transform", [](const irt::Match &hit) {
            py::array_t<double> matrix({2, 3});
            std::copy_n(hit.transform.m.data(), 6, matrix.mutable_data());
            return matrix;
        });
    bindMatcher<irt::ShapeMatcher>(m, "ShapeMatcher");
    bindMatcher<irt::NccMatcher>(m, "NccMatcher");
    using namespace irt::vision;
    py::class_<LineFitResult>(m, "LineFit")
        .def_property_readonly("start", [](const LineFitResult &r) { return py::make_tuple(r.start.x, r.start.y); })
        .def_property_readonly("end", [](const LineFitResult &r) { return py::make_tuple(r.end.x, r.end.y); })
        .def_readonly("rms", &LineFitResult::rms)
        .def_readonly("inliers", &LineFitResult::inlier_indices);
    py::class_<CircleFitResult>(m, "CircleFit")
        .def_property_readonly("center", [](const CircleFitResult &r) { return py::make_tuple(r.center.x, r.center.y); })
        .def_readonly("radius", &CircleFitResult::radius)
        .def_readonly("rms", &CircleFitResult::rms)
        .def_readonly("inliers", &CircleFitResult::inlier_indices);
    m.def("adaptive_threshold", [](py::array image, int block, double offset, bool copy)
    {
        const auto src = imageView(image, copy);
        if (src.channels() != 1 || block < 3 || block % 2 == 0 || !std::isfinite(offset))
            throw py::value_error("Expected grayscale, odd block_size >= 3 and finite offset");
        py::array_t<uint8_t> result({src.rows, src.cols});
        cv::Mat dst(src.size(), CV_8U, result.mutable_data());
        {
            py::gil_scoped_release release;
            cv::adaptiveThreshold(src, dst, 255, cv::ADAPTIVE_THRESH_MEAN_C, cv::THRESH_BINARY, block, offset);
        }
        return result;
    }, py::arg("image").noconvert(), py::kw_only(), py::arg("block_size") = 15, py::arg("offset") = 0.,
       py::arg("copy") = true);
    m.def("integral", [](py::array image, bool copy)
    {
        const auto src = imageView(image, copy);
        if (src.channels() != 1 || src.rows == INT_MAX || src.cols == INT_MAX)
            throw py::value_error("Expected grayscale with room for the zero border");
        py::array_t<double> result({src.rows + 1, src.cols + 1});
        cv::Mat dst(src.rows + 1, src.cols + 1, CV_64F, result.mutable_data());
        {
            py::gil_scoped_release release;
            cv::integral(src, dst, CV_64F);
        }
        return result;
    }, py::arg("image").noconvert(), py::kw_only(), py::arg("copy") = true);
    m.def("fit_line", [](const Points &a) { return fitLine(readPoints(a)); });
    m.def("fit_circle", [](const Points &a) { return fitCircle(readPoints(a)); });

    py::class_<CircleMeasurement>(m, "CircleMeasurement")
        .def_readonly("reason", &CircleMeasurement::reason)
        .def_readonly("sample_count", &CircleMeasurement::sample_count)
        .def_readonly("inlier_count", &CircleMeasurement::inlier_count)
        .def_readonly("observable_count", &CircleMeasurement::observable_count)
        .def_readonly("out_of_bounds_count", &CircleMeasurement::out_of_bounds_count)
        .def_readonly("low_contrast_count", &CircleMeasurement::low_contrast_count)
        .def_readonly("subpixel_failed_count", &CircleMeasurement::subpixel_failed_count)
        .def_property_readonly("edges", [](const CircleMeasurement &r) {
            return r.value ? coordinates(r.value->used_edges) : py::list{};
        })
        .def_property_readonly("candidates", [](const CircleMeasurement &r) { return coordinates(r.candidates); })
        .def_property_readonly("geometry", [](const CircleMeasurement &r) {
            py::list regions;
            for (const auto &g : r.geometry)
                regions.append(py::make_tuple(g.center.x, g.center.y, g.angle_rad, g.length1, g.length2));
            return regions;
        })
        .def_property_readonly("angular_coverage_deg", [](const CircleMeasurement &r) -> std::optional<double> {
            if (!r.value) return {};
            return r.value->angular_coverage_deg;
        })
        .def_property_readonly("valid", [](const CircleMeasurement &r) { return r.value.has_value(); })
        .def_property_readonly("center", [](const CircleMeasurement &r) -> py::object {
            if (!r.value) return py::none();
            const auto c = r.value->circle.center;
            return py::make_tuple(c.x, c.y);
        })
        .def_property_readonly("radius", [](const CircleMeasurement &r) -> py::object {
            if (!r.value) return py::none();
            return py::float_(r.value->circle.radius);
        })
        .def_property_readonly("rms", [](const CircleMeasurement &r) -> py::object {
            if (!r.value) return py::none();
            return py::float_(r.value->rms);
        })
        .def_property_readonly("coverage", [](const CircleMeasurement &r) { return r.value ? r.value->score : 0.; })
        .def_property_readonly("used_edges", [](const CircleMeasurement &r) {
            return r.value ? r.value->used_edges.size() : size_t{0};
        });
    py::class_<irt::CircleGauge>(m, "CircleGauge")
        .def("_settings", [](const irt::CircleGauge &g) {
            auto d = gaugeSettings(g.options());
            d["center"] = py::make_tuple(g.center().x, g.center().y);
            d["radius"] = g.radius();
            d["start_angle"] = g.startAngle();
            d["end_angle"] = g.endAngle();
            if (g.searchRadius())
            {
                d.attr("pop")("half_length");
                d["search_radius"] = *g.searchRadius();
            }
            return d;
        })
        .def(py::init([](std::array<double, 2> center, double radius, const std::string &edge, int count,
                         double start, double end, std::optional<double> length, double width, double threshold,
                         std::optional<std::pair<double, double>> search) {
            if (length && search)
                throw py::value_error("Specify either half_length or search_radius");
            auto options = gaugeOptions(edge, count, length.value_or(MetrologyObjectParams{}.measure_length1),
                                        width, threshold);
            return irt::CircleGauge({center[0], center[1]}, radius, options, start, end, search);
        }), py::arg("center"), py::arg("radius"), py::arg("edge") = "all", py::arg("count") = 0,
            py::arg("start_angle") = 0., py::arg("end_angle") = 2 * std::numbers::pi,
            py::kw_only(), py::arg("half_length") = py::none(),
            py::arg("half_width") = MetrologyObjectParams{}.measure_length2,
            py::arg("threshold") = MetrologyObjectParams{}.measure_threshold, py::arg("search_radius") = py::none())
        .def("measure", [](const irt::CircleGauge &gauge, py::array image, py::object pose, bool diagnostics, bool copy) {
            auto view = imageView(image, copy);
            auto t = transform(pose);
            py::gil_scoped_release release;
            return gauge.measure(view, t, diagnostics);
        }, py::arg("image").noconvert(), py::arg("pose") = py::none(), py::kw_only(),
           py::arg("diagnostics") = false, py::arg("copy") = true);

    using irt::LinearMeasurement;
    py::class_<LinearMeasurement>(m, "LinearMeasurement")
        .def_property_readonly("valid", &LinearMeasurement::valid)
        .def_readonly("value", &LinearMeasurement::value)
        .def_readonly("reason", &LinearMeasurement::reason)
        .def_readonly("inlier_count", &LinearMeasurement::inlier_count)
        .def_readonly("sample_count", &LinearMeasurement::sample_count)
        .def_readonly("out_of_bounds_count", &LinearMeasurement::out_of_bounds_count)
        .def_readonly("low_contrast_count", &LinearMeasurement::low_contrast_count)
        .def_readonly("subpixel_failed_count", &LinearMeasurement::subpixel_failed_count)
        .def_property_readonly("edges", [](const LinearMeasurement &r) { return coordinates(r.edges); })
        .def_property_readonly("start", [](const LinearMeasurement &r) -> py::object {
            if (!r.line) return py::none();
            auto p = r.line->segment.start;
            return py::make_tuple(p.x, p.y);
        })
        .def_property_readonly("end", [](const LinearMeasurement &r) -> py::object {
            if (!r.line) return py::none();
            auto p = r.line->segment.end;
            return py::make_tuple(p.x, p.y);
        });
    py::class_<irt::LineGauge>(m, "LineGauge")
        .def("_settings", &lineSettings)
        .def(py::init([](XY a, XY b, std::string edge, int count, double length, double width, double threshold) {
            return irt::LineGauge({a[0], a[1]}, {b[0], b[1]}, gaugeOptions(edge, count, length, width, threshold));
        }), py::arg("start"), py::arg("end"), py::kw_only(), py::arg("edge") = "all", py::arg("count") = 0,
            py::arg("half_length") = 20., py::arg("half_width") = 5., py::arg("threshold") = 30.)
        .def("measure", &measureLinear<irt::LineGauge>, py::arg("image").noconvert(), py::arg("pose") = py::none(),
             py::kw_only(), py::arg("copy") = true);
    py::class_<irt::WidthGauge>(m, "WidthGauge")
        .def("_settings", [](const irt::WidthGauge &g) {
            auto d = lineSettings(g.axis);
            d.attr("pop")("edge");
            d["bright"] = g.bright;
            return d;
        })
        .def(py::init([](XY a, XY b, bool bright, int count, double length, double width, double threshold) {
            return irt::WidthGauge(irt::LineGauge({a[0], a[1]}, {b[0], b[1]},
                                                   gaugeOptions("all", count, length, width, threshold)), bright);
        }), py::arg("start"), py::arg("end"), py::kw_only(), py::arg("bright") = true, py::arg("count") = 0,
            py::arg("half_length") = 20., py::arg("half_width") = 5., py::arg("threshold") = 30.)
        .def("measure", &measureLinear<irt::WidthGauge>, py::arg("image").noconvert(), py::arg("pose") = py::none(),
             py::kw_only(), py::arg("copy") = true);
    py::class_<irt::DistanceGauge>(m, "DistanceGauge")
        .def("_settings", [](const irt::DistanceGauge &g) {
            py::dict d;
            d["first"] = lineSettings(g.first);
            d["second"] = lineSettings(g.second);
            return d;
        })
        .def(py::init<irt::LineGauge, irt::LineGauge>(), py::arg("first"), py::arg("second"))
        .def("measure", &measureLinear<irt::DistanceGauge>, py::arg("image").noconvert(), py::arg("pose") = py::none(),
             py::kw_only(), py::arg("copy") = true);
    m.def("ArcGauge", [circle = m.attr("CircleGauge")](XY center, double radius, double start, double end,
                                                       py::kwargs kwargs) {
        if (!(std::abs(end - start) < 2 * std::numbers::pi - 1e-10 && start != end))
            throw py::value_error("Expected an open arc");
        return circle(center, radius, py::arg("start_angle") = start, py::arg("end_angle") = end, **kwargs);
    }, py::arg("center"), py::arg("radius"), py::arg("start_angle"), py::arg("end_angle"));

    using namespace irt;
    py::enum_<Decision>(m, "Decision")
        .value("Accept", Decision::Accept)
        .value("Reject", Decision::Reject)
        .value("Review", Decision::Review);
    py::class_<InspectionResult>(m, "InspectionResult")
        .def_readonly("decision", &InspectionResult::decision)
        .def_readonly("pose", &InspectionResult::pose)
        .def_readonly("reasons", &InspectionResult::reasons)
        .def_readonly("measurements", &InspectionResult::measurements)
        .def("__getitem__", [](const InspectionResult &r, const std::string &name) -> const Reading & {
            if (!r.measurements.contains(name)) throw py::key_error(name);
            return r[name];
        }, py::return_value_policy::reference_internal);
    using Item = std::tuple<std::string, py::object, std::pair<double, double>>;
    py::class_<Inspection>(m, "InspectionPlan")
        .def(py::init([](Locator locator, double score, const std::vector<Item> &items) {
            Inspection plan(std::move(locator), score);
            for (const auto &[name, gauge, limits] : items)
            {
                auto add = [&]<class G>() {
                    if (!py::isinstance<G>(gauge)) return false;
                    plan.add(name, gauge.cast<const G &>(), limits);
                    return true;
                };
                if (!(add.operator()<CircleGauge>() || add.operator()<LineGauge>()
                      || add.operator()<WidthGauge>() || add.operator()<DistanceGauge>()))
                    throw py::type_error("Expected a measurement gauge");
            }
            if (items.empty()) throw py::value_error("Inspection requires at least one measurement");
            return plan;
        }))
        .def("explain", &Inspection::explain)
        .def("run", [](const Inspection &plan, py::array image, bool diagnostics, bool copy, int timeout) {
            auto view = imageView(image, copy);
            py::gil_scoped_release release;
            return plan.run(view, diagnostics, timeout);
        }, py::arg("image").noconvert(), py::kw_only(), py::arg("diagnostics") = false, py::arg("copy") = true,
           py::arg("timeout_ms") = 0)
        .def("run_each", [](const Inspection &plan, py::array image, bool diagnostics, bool copy) {
            auto view = imageView(image, copy);
            py::gil_scoped_release release;
            return plan.runEach(view, diagnostics);
        }, py::arg("image").noconvert(), py::kw_only(), py::arg("diagnostics") = false, py::arg("copy") = true);
}
