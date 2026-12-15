#include <inferrt/engine/ImageStream.hpp>
#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) try
{
    if (argc < 3)
        throw std::invalid_argument("Usage: inferrt_sample_detection_stream MODEL.engine IMAGE [IMAGE ...]");

    auto detector = irt::Detector::load(argv[1]);
    auto stream = irt::engine::openStream(detector, {2, 2, std::chrono::milliseconds(5)});
    std::cout << std::fixed << std::setprecision(6);
    int frame = 0;
    for (int i = 2; i < argc;)
    {
        std::vector<irt::engine::ImageRequest<irt::Detections>> pending;
        for (; i < argc && pending.size() < 2; ++i)
        {
            const cv::Mat image = cv::imread(argv[i]);
            if (image.empty())
                throw std::runtime_error(std::string("Cannot read image: ") + argv[i]);
            pending.push_back(stream.submit(image));
        }
        for (const auto &request : pending)
        {
            const auto hits = request.result();
            std::cout << "frame " << frame << ' ' << hits.size() << '\n';
            for (const auto &hit : hits)
                std::cout << "hit " << frame << ' ' << hit.class_id << ' ' << hit.score << ' '
                          << hit.box.x << ' ' << hit.box.y << ' ' << hit.box.width << ' ' << hit.box.height << '\n';
            ++frame;
        }
    }
    stream.close();
    return 0;
}
catch (const std::exception &error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
