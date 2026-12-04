#include <gtest/gtest.h>
#include <inferrt/vision/ImageTransform.hpp>
#include <opencv2/core.hpp>
namespace v = irt::vision;

TEST(ImageTransform, ReadsCurrentImageAtReferenceToCurrentCoordinates)
{
    cv::Mat src(13, 15, CV_8UC3, cv::Scalar::all(0));
    src.at<cv::Vec3b>(7, 8) = {15, 90, 220};
    auto dst                = v::warpAffineImage(src, v::Transform2D::fromRigid(0, 3, 2));
    EXPECT_EQ(dst.size(), src.size());
    EXPECT_EQ(dst.at<cv::Vec3b>(5, 5), cv::Vec3b(15, 90, 220));
    EXPECT_EQ(dst.at<cv::Vec3b>(12, 14), cv::Vec3b(0, 0, 0));
}

TEST(ImageTransform, RgbRigidRoundTripPreservesInteriorIntensities)
{
    cv::Mat input(99, 101, CV_8UC3);
    for (int y = 0; y < input.rows; ++y)
        for (int x = 0; x < input.cols; ++x) input.at<cv::Vec3b>(y, x) = {uchar(x + y), uchar(20 + x), uchar(190 - y)};
    auto     t        = v::Transform2D::fromRigid(.14, 7.2, -3.4);
    auto     aligned  = v::warpAffineImage(input, t);
    auto     restored = v::warpAffineImage(aligned, *t.inverse());
    cv::Rect interior(20, 20, 60, 60);
    cv::Mat  error;
    cv::absdiff(input(interior), restored(interior), error);
    for (int c = 0; c < 3; ++c) EXPECT_LT(cv::mean(error)[c], .5);
    EXPECT_EQ(aligned.at<cv::Vec3b>(0, 0), cv::Vec3b(0, 0, 0));
}
