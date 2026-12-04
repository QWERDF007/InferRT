#include "TestModelCommon.hpp"
#include "priv/WeightLoader.hpp"

#include <inferrt/model/Buffers.hpp>
#include <inferrt/model/Utils.hpp>
#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <cmath>
#include <iostream>
#include <map>

namespace {
using namespace irt::model;
using Clock   = std::chrono::steady_clock;
using Shapes  = std::map<std::string, irt::Shape>;
using Outputs = std::map<std::string, std::vector<float>>;

struct Case
{
    const char *name;
    const char *file;
    int         side;
    int         queries;
};

Outputs buildAndRun(const Case &c, const std::filesystem::path &path, const std::vector<float> &image,
                    const Shapes &shapes, IModel &model)
{
    auto begin = Clock::now();
    model.build(path.string());
    auto built  = Clock::now();
    auto inputs = model.ioTensorNames(irt::TensorIOMode::Input);
    auto names  = model.ioTensorNames(irt::TensorIOMode::Output);
    EXPECT_EQ(inputs, (std::vector<std::string>{"input"}));
    EXPECT_EQ(names.size(), shapes.size());
    DeviceBuffer input(image.size());
    checkCuda(cudaMemcpy(input.data(), image.data(), input.sizeBytes(), cudaMemcpyHostToDevice), "upload test image");
    std::vector<irt::BufferView> buffers{
        irt::BufferView::fromBytes(input.data(), input.sizeBytes(), irt::MemoryKind::DEVICE, inputs.at(0))};
    std::vector<DeviceBuffer> devices;
    Outputs                   result;
    for (const auto &name : names)
    {
        EXPECT_EQ(model.tensorShape(name), shapes.at(name));
        EXPECT_EQ(model.tensorDataType(name), irt::TensorDataType::F32);
        auto  n   = elementCount(model.tensorShape(name));
        auto &dst = devices.emplace_back(n);
        buffers.push_back(irt::BufferView::fromBytes(dst.data(), dst.sizeBytes(), irt::MemoryKind::DEVICE, name));
        result[name].resize(n);
    }
    model.infer(buffers);
    for (size_t i = 0; i < names.size(); ++i)
        checkCuda(
            cudaMemcpy(result.at(names[i]).data(), devices[i].data(), devices[i].sizeBytes(), cudaMemcpyDeviceToHost),
            "read test output");
    std::cout << c.name << ' ' << path.extension().string()
              << " build_ms=" << std::chrono::duration<double, std::milli>(built - begin).count()
              << " infer_and_copy_ms=" << std::chrono::duration<double, std::milli>(Clock::now() - built).count()
              << '\n';
    return result;
}

class TorchDirectBuildParityTest : public testing::TestWithParam<Case>
{
};

TEST_P(TorchDirectBuildParityTest, CheckpointAndWtsOnRealImage)
{
    const auto  c          = GetParam();
    const char *root       = testing::internal::posix::GetEnv("INFERRT_MODEL_ROOT");
    const auto  checkpoint = std::filesystem::path(root ? root : "F:/models") / c.file;
    if (!root && !std::filesystem::is_regular_file(checkpoint))
        GTEST_SKIP() << "Set INFERRT_MODEL_ROOT for native GPU parity";
    ASSERT_TRUE(std::filesystem::is_regular_file(checkpoint)) << checkpoint;
    auto       src   = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path();
    const auto image = cv::imread((src / "assets/pics/dog.jpg").string());
    ASSERT_FALSE(image.empty());
    auto input = ImageNetUtil::imageToTensorCHW(ImageNetUtil::preprocess(image, cv::Size(c.side, c.side)));
    test::model::TempWeightsFile exported("inferrt_checkpoint_parity_");
    auto                         start = Clock::now();
    priv::writeWtsFile(priv::loadWeightStore(checkpoint), exported.path());
    std::cout << c.name << " convert_ms=" << std::chrono::duration<double, std::milli>(Clock::now() - start).count()
              << '\n';
    std::vector<std::filesystem::path> alternatives{exported.path()};
    const auto python_export = checkpoint.parent_path() / checkpoint.stem() / (std::string(c.name) + ".wts");
    if (!c.queries && std::filesystem::is_regular_file(python_export))
        alternatives.push_back(python_export);
    for (int mode = 0; mode < (c.queries ? 1 : 2); ++mode)
    {
        Shapes expected;
        if (c.queries)
        {
            expected = {
                {  "dets",  {1, c.queries, 4}},
                {"labels", {1, c.queries, 91}}
            };
            if (c.queries == 100)
                expected["masks"] = {1, 100, 78, 78};
        }
        else if (mode)
            expected = {
                {"x_norm_patchtokens", {1, 1369, 384}}
            };
        else
            expected = {
                {"output", {1, 384}}
            };
        auto config = std::make_unique<IModelConfig>();
        config->setInputShape({1, 3, c.side, c.side});
        if (mode)
        {
            config->setFeatureOnly(true);
            config->setFeatureTensorNames({"x_norm_patchtokens"});
            config->setOutputTensorNames({"x_norm_patchtokens"});
        }
        auto model  = CreateModel(c.name, std::move(config));
        auto direct = buildAndRun(c, checkpoint, input, expected, *model);
        for (const auto &other : alternatives)
        {
            auto converted = buildAndRun(c, other, input, expected, *model);
            for (const auto &[name, raw] : direct)
            {
                const auto &wts = converted.at(name);
                ASSERT_EQ(wts.size(), raw.size());
                double maxAbs = 0, sum = 0, dot = 0, a2 = 0, b2 = 0;
                for (size_t i = 0; i < raw.size(); ++i)
                {
                    const double a = raw[i], b = wts[i];
                    ASSERT_TRUE(std::isfinite(a) && std::isfinite(b)) << name << ' ' << i;
                    auto d = std::abs(a - b);
                    maxAbs = std::max(maxAbs, d);
                    sum += d;
                    dot += a * b;
                    a2 += a * a;
                    b2 += b * b;
                }
                auto cosine = a2 && b2 ? dot / std::sqrt(a2 * b2) : double(raw == wts);
                std::cout << c.name << '.' << name << " max_abs=" << maxAbs << " mean_abs=" << sum / raw.size()
                          << " cosine=" << cosine << '\n';
                EXPECT_LE(maxAbs, 1e-5) << name;
                EXPECT_GE(cosine, 0.999999) << name;
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(RealGPU, TorchDirectBuildParityTest,
                         testing::Values(Case{"dinov2_vits14", "dinov2/dinov2_vits14_pretrain.pth", 518, 0},
                                         Case{"dinov2_vits14_reg4", "dinov2/dinov2_vits14_reg4_pretrain.pth", 518, 0},
                                         Case{"rfdetr_nano", "rfdetr/rf-detr-nano.pth", 384, 300},
                                         Case{"rfdetr_small", "rfdetr/rf-detr-small.pth", 512, 300},
                                         Case{"rfdetr_seg_nano", "rfdetr/rf-detr-seg-nano.pt", 312, 100}),
                         [](const auto &info) { return info.param.name; });
} // namespace
