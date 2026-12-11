#include <gtest/gtest.h>
#include <inferrt/model/ImagePreprocessor.hpp>
#include <inferrt/model/Utils.hpp>

TEST(ImagePreprocessorTest, DirectPinnedUploadHonoursPitchedRoiAndDrainsOnDestruction)
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
        GTEST_SKIP();
    irt::model::PinnedHostBuffer host;
    host.resize(12 * 7 * 3, irt::TensorDataType::U8);
    cv::Mat frame(7, 12, CV_8UC3, host.data());
    cv::RNG(83).fill(frame, cv::RNG::UNIFORM, 0, 256);
    const auto          roi = frame(cv::Rect(3, 1, 6, 4));
    irt::PreprocessSpec spec;
    spec.input_width  = roi.cols;
    spec.input_height = roi.rows;
    auto expected     = irt::model::ImageNetUtil::imageToTensorCHW(irt::model::ImageNetUtil::preprocess(roi, spec));
    irt::model::DeviceBuffer dst(expected.size());
    cudaStream_t             stream{};
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    {
        irt::model::ImagePreprocessor prep;
        prep.uploadPinned(roi, stream);
        prep.render(spec, static_cast<float *>(dst.data()), expected.size());
        EXPECT_EQ(prep.storageAllocations(), 2u); // device image and resize workspace; no host staging
    }
    EXPECT_EQ(cudaStreamQuery(stream), cudaSuccess);
    std::vector<float> result(expected.size());
    ASSERT_EQ(cudaMemcpy(result.data(), dst.data(), dst.sizeBytes(), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_LE(cv::norm(expected, result, cv::NORM_INF), 1e-5);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(ImagePreprocessorTest, RejectsInvalidUploadsAndRecoversAfterTransferFailure)
{
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess)
        GTEST_SKIP();
    cudaDeviceProp properties{};
    ASSERT_EQ(cudaGetDeviceProperties(&properties, device), cudaSuccess);
    irt::model::PinnedHostBuffer host(12, irt::TensorDataType::U8);
    cv::Mat                      image(2, 2, CV_8UC3, host.data());
    image.setTo(cv::Scalar(15, 63, 181));
    irt::PreprocessSpec spec;
    spec.input_width = spec.input_height = 2;
    irt::model::DeviceBuffer      out(12);
    irt::model::ImagePreprocessor prep;
    const auto                    render = [&]
    {
        prep.render(spec, static_cast<float *>(out.data()), 12);
    };
    prep.uploadPinned(image, nullptr);
    EXPECT_THROW(prep.upload(cv::Mat{}, nullptr), irt::Exception);
    EXPECT_NO_THROW(render());
    cv::Mat invalid = image;
    invalid.step[0] = properties.memPitch + 1;
    ASSERT_THROW(prep.uploadPinned(invalid, nullptr), irt::Exception);
    (void)cudaGetLastError(); // Observe frame state independently of the CUDA thread's previous error.
    EXPECT_THROW(render(), irt::Exception);
    const float mask[]{1.f};
    EXPECT_THROW(prep.uploadMask(mask), irt::Exception);
    EXPECT_THROW(prep.renderView({0, 0, 2, 2}, {0, 0, 2, 2}, spec, nullptr, 1.f, static_cast<float *>(out.data()), 12),
                 irt::Exception);
    prep.upload(image, nullptr);
    render();
    std::vector<float> actual(12);
    ASSERT_EQ(cudaMemcpy(actual.data(), out.data(), out.sizeBytes(), cudaMemcpyDeviceToHost), cudaSuccess);
    const auto expected = irt::model::ImageNetUtil::imageToTensorCHW(irt::model::ImageNetUtil::preprocess(image, spec));
    EXPECT_LE(cv::norm(expected, actual, cv::NORM_INF), 1e-5);
}
