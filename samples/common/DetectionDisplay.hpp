#pragma once

#include <inferrt/model/Detector.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace irt::samples {
inline void printDetections(const std::vector<Detection> &detections)
{
    std::cout << "\nDetections: " << detections.size() << std::endl;
    for (size_t i = 0; i < detections.size(); ++i)
    {
        const auto &det = detections[i];
        std::cout << std::fixed << std::setprecision(4) << "#" << i << " confidence=" << det.score
                  << " class=" << det.class_id << " (" << det.label << ") box=[" << det.x1 << ", " << det.y1 << ", "
                  << det.x2 << ", " << det.y2 << "]" << std::endl;
    }
}

/**
 * @brief 将检测框绘制到原图并保存。
 */
inline void drawDetections(const cv::Mat &image, const std::vector<Detection> &detections,
                           const std::filesystem::path &output_path)
{
    if (output_path.empty())
    {
        return;
    }

    cv::Mat visual = image.clone();
    for (const auto &det : detections)
    {
        const int  color_seed = (det.class_id % 255) * 37;
        cv::Scalar color((color_seed * 3) % 255, (color_seed * 7 + 80) % 255, (color_seed * 11 + 160) % 255);
        cv::rectangle(visual, cv::Point(static_cast<int>(std::round(det.x1)), static_cast<int>(std::round(det.y1))),
                      cv::Point(static_cast<int>(std::round(det.x2)), static_cast<int>(std::round(det.y2))), color, 2);

        std::ostringstream label;
        label << det.label << ' ' << std::fixed << std::setprecision(2) << det.score;
        int            baseline  = 0;
        const cv::Size text_size = cv::getTextSize(label.str(), cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        const int      text_x    = static_cast<int>(std::round(det.x1));
        const int      text_y    = std::max(text_size.height + 4, static_cast<int>(std::round(det.y1)));
        cv::rectangle(
            visual,
            cv::Rect(text_x, text_y - text_size.height - 4, text_size.width + 4, text_size.height + baseline + 4),
            color, cv::FILLED);
        cv::putText(visual, label.str(), cv::Point(text_x + 2, text_y - 3), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }

    std::filesystem::create_directories(output_path.parent_path().empty() ? std::filesystem::path{"."}
                                                                          : output_path.parent_path());
    if (!cv::imwrite(output_path.string(), visual))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Failed to write output image: %s",
                             output_path.string().c_str());
    }
    std::cout << "Saved detection image to: " << std::filesystem::absolute(output_path).string() << std::endl;
}
} // namespace irt::samples
