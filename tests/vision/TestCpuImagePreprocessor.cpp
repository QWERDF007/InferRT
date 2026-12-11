#include <gtest/gtest.h>
#include <inferrt/vision/CpuImagePreprocessor.hpp>

TEST(CpuImagePreprocessorTest, WritesPlanarChannelsFromPitchedImageWithTensorSpacePadding)
{
    irt::PreprocessSpec spec;
    spec.input_width         = 4;
    spec.input_height        = 4;
    spec.padding_mode        = irt::PaddingMode::Letterbox;
    spec.pad_after_normalize = true;
    spec.mean                = {1, 2, 3};
    spec.stddev              = {2, 4, 8};
    spec.scale               = 1;
    cv::Mat                           parent(6, 9, CV_8UC3, cv::Scalar(11, 22, 33));
    auto                              roi = parent(cv::Rect(2, 2, 4, 2));
    irt::vision::CpuImagePreprocessor writer(spec);
    std::array<float, 48>             result{};
    writer.write(roi, result.data(), result.size());
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
        {
            const int  p       = y * 4 + x;
            const bool content = y == 1 || y == 2;
            EXPECT_FLOAT_EQ(result[p], content ? 16.f : 0.f);
            EXPECT_FLOAT_EQ(result[16 + p], content ? 5.f : 0.f);
            EXPECT_FLOAT_EQ(result[32 + p], content ? 1.f : 0.f);
        }
    EXPECT_THROW(writer.write(roi, result.data(), 47), irt::Exception);
}
