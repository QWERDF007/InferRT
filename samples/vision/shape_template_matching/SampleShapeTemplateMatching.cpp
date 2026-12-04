#include <cxxopts.hpp>
#include <inferrt/vision/Vision.hpp>
#include <opencv2/imgcodecs.hpp>

#include <fstream>
#include <iostream>
namespace v = irt::vision;
int main(int argc, char **argv)
try
{
    cxxopts::Options cli("shape_template_matching", "Train or search a shape or NCC model");
    cli.add_options()("help", "Show usage")("mode", "train or match", cxxopts::value<std::string>())(
        "method", "shape or ncc", cxxopts::value<std::string>()->default_value("shape"))("template", "Template image",
                                                                                         cxxopts::value<std::string>())(
        "source", "Search image", cxxopts::value<std::string>())("mask", "Model domain or search center mask",
                                                                 cxxopts::value<std::string>())(
        "model", "Model file", cxxopts::value<std::string>())("scale-tol", "Runtime size tolerance (0 to 20 percent)",
                                                              cxxopts::value<double>()->default_value("0"))(
        "angle-tol", "Angle tolerance in degrees", cxxopts::value<double>()->default_value("180"))(
        "deformation", "Normal displacement in pixels", cxxopts::value<int>()->default_value("0"))(
        "polarity", "use, global, local or color", cxxopts::value<std::string>()->default_value("use"))(
        "min-score", "Minimum score", cxxopts::value<double>()->default_value("0.5"));
    auto args = cli.parse(argc, argv);
    if (args.count("help"))
    {
        std::cout << cli.help() << '\n';
        return 0;
    }
    auto method = args["method"].as<std::string>(), mode = args["mode"].as<std::string>(),
         file = args["model"].as<std::string>(), pol = args["polarity"].as<std::string>();
    if (method != "shape" && method != "ncc")
        throw std::invalid_argument("Unknown method");
    cv::Mat mask;
    if (args.count("mask"))
    {
        mask = cv::imread(args["mask"].as<std::string>(), 0);
        if (mask.empty())
            throw std::runtime_error("Cannot read mask");
    }
    const double angle = args["angle-tol"].as<double>() * CV_PI / 180.;
    if (mode == "train")
    {
        auto                 frame = cv::imread(args["template"].as<std::string>(), cv::IMREAD_UNCHANGED);
        std::vector<uint8_t> bytes;
        if (method == "shape")
        {
            v::ShapeModelCreateParams p;
            p.scale_min        = 1 / 1.2;
            p.scale_max        = 1.2;
            p.angle_start_rad  = -angle;
            p.angle_extent_rad = 2 * angle;
            if (pol == "global")
                p.metric = v::ShapeMetric::IgnoreGlobalPolarity;
            else if (pol == "local")
                p.metric = v::ShapeMetric::IgnoreLocalPolarity;
            else if (pol == "color")
                p.metric = v::ShapeMetric::IgnoreColorPolarity;
            else if (pol != "use")
                throw std::invalid_argument("Unknown shape polarity");
            bytes = v::ShapeModel::create(frame, mask, p).serialize();
        }
        else
        {
            v::NccModelCreateParams p;
            if (pol != "use" && pol != "global")
                throw std::invalid_argument("NCC supports use or global");
            p.metric           = pol == "use" ? v::NccMetric::UsePolarity : v::NccMetric::IgnoreGlobalPolarity;
            p.angle_start_rad  = -angle;
            p.angle_extent_rad = 2 * angle;
            bytes              = v::NccModel::create(frame, mask, p).serialize();
        }
        std::ofstream stream(file, std::ios::binary);
        stream.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
        return stream ? 0 : 1;
    }
    if (mode != "match")
        throw std::invalid_argument("Unknown mode");
    auto          frame = cv::imread(args["source"].as<std::string>(), cv::IMREAD_UNCHANGED);
    std::ifstream stream(file, std::ios::binary);
    if (!stream)
        throw std::runtime_error("Cannot read model");
    std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(stream), {}};
    auto                 report = [&](auto model, auto p)
    {
        p.num_matches      = 0;
        p.min_score        = args["min-score"].as<double>();
        p.angle_start_rad  = -angle;
        p.angle_extent_rad = 2 * angle;
        auto hits          = model.find(frame, p, mask);
        for (auto &h : hits)
            std::cout << h.center.x << ' ' << h.center.y << ' ' << h.angle_rad << ' ' << h.score << '\n';
        return hits.empty() ? 2 : 0;
    };
    if (method == "shape")
    {
        v::ShapeModelFindParams p;
        const double            percent = args["scale-tol"].as<double>();
        if (!(percent >= 0 && percent <= 20))
            throw std::invalid_argument("Runtime size tolerance must be in [0, 20]");
        p.scale_max       = 1 + percent / 100;
        p.scale_min       = 1 / p.scale_max;
        p.max_deformation = args["deformation"].as<int>();
        return report(v::ShapeModel::deserialize(bytes), p);
    }
    return report(v::NccModel::deserialize(bytes), v::NccModelFindParams{});
}
catch (const std::exception &e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
