#include "TestModelCommon.hpp"
#include "priv/WeightLoader.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <filesystem>

class TorchWeightFixture : public testing::TestWithParam<const char *>
{
};

TEST_P(TorchWeightFixture, LoadsOnlyModelTensorsAndMaterializesViews)
{
    const auto path    = std::filesystem::path(__FILE__).parent_path() / "fixtures" / GetParam();
    const auto store   = irt::model::priv::loadWeightStore(path);
    const auto weights = store.view();
    ASSERT_EQ(weights.size(), 5u);
    ASSERT_EQ(weights.at("view").count, 4);
    const auto *values = static_cast<const float *>(weights.at("view").values);
    EXPECT_EQ(std::vector<float>(values, values + 4), (std::vector<float>{4, 8, 6, 10}));
    EXPECT_EQ(weights.at("empty").count, 0);
    EXPECT_EQ(*static_cast<const float *>(weights.at("counter").values), 17.f);
    EXPECT_EQ(*static_cast<const float *>(weights.at("bf").values), 1.5f);
    EXPECT_TRUE(std::signbit(*static_cast<const float *>(weights.at("scalar").values)));
}

INSTANTIATE_TEST_SUITE_P(PyTorch, TorchWeightFixture,
                         testing::Values("torch2.zip.fixture", "torch3.zip.fixture", "torch4.zip.fixture",
                                         "torch5.zip.fixture", "legacy.fixture"));

namespace {
const auto fixtures = std::filesystem::path(__FILE__).parent_path() / "fixtures";
using namespace irt::model::priv;

TEST(WeightLoaderTest, ConvertsEveryNumericStorageInBigEndianDeflatedArchive)
{
    const auto  store = loadWeightStore(fixtures / "big-deflated.fixture");
    const auto &v     = store.tensors();
    for (auto name : {"torch.float32", "torch.float64", "torch.bfloat16", "torch.int64", "torch.int32", "torch.int16",
                      "torch.int8"})
        EXPECT_EQ(v.at(name), (std::vector<float>{-3, 7})) << name;
    EXPECT_EQ(v.at("torch.uint8"), (std::vector<float>{0, 13}));
    EXPECT_EQ(v.at("torch.bool"), (std::vector<float>{0, 1}));
    EXPECT_EQ(v.at("torch.float16"), (std::vector<float>{0, -0.f, 0x1p-24f, -2.25f}));
    EXPECT_TRUE(std::signbit(v.at("torch.float16")[1]));
    EXPECT_EQ(v.at("parameter"), (std::vector<float>{13.5f}));
}

TEST(WeightLoaderTest, ReadsSingleFileSafetensorsWithoutItsExtension)
{
    const auto store = loadWeightStore(fixtures / "safetensors.fixture");
    const auto &v = store.tensors();
    ASSERT_EQ(v.size(), 12u);
    for (auto name : {"torch.float64", "torch.float32", "torch.float16", "torch.bfloat16", "torch.int64", "torch.int32",
                      "torch.int16", "torch.int8"})
        EXPECT_EQ(v.at(name), (std::vector<float>{-3, 7})) << name;
    EXPECT_EQ(v.at("byte"), (std::vector<float>{0, 255}));
    EXPECT_EQ(v.at("flag"), (std::vector<float>{0, 1}));
    EXPECT_TRUE(v.at("empty").empty());
    ASSERT_EQ(v.at("scalar").size(), 1u);
    EXPECT_TRUE(std::signbit(v.at("scalar").front()));
}

TEST(WeightLoaderTest, RejectsInvalidSafetensorsWithoutFallingBackToWts)
{
    test::model::TempWeightsFile file("inferrt_safe_", ".safetensors");
    struct InvalidFile
    {
        const char *header;
        size_t payload;
        const char *reason;
    };
    for (
        const auto &c : std::initializer_list<InvalidFile>{
            {"not-json", 0, "JSON header"},
            {R"({"__metadata__":{"x":1}})", 0, "metadata"},
            {R"({"a":{"dtype":"U16","shape":[1],"data_offsets":[0,2]}})", 2, "tensor 'a' has unsupported dtype 'U16'"},
            {R"({"a":{},"a":{}})", 0, "duplicate"},
            {R"({"a":{"shape":[],"shape":[]}})", 0, "duplicate"},
            {R"({"a":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}})", 4, "dimension"},
            {R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}})", 4, "size"},
            {R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})", 3, "outside payload"},
            {R"({"a":{"dtype":"I8","shape":[1],"data_offsets":[1,2]}})", 2, "gap"},
            {R"({"a":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},"b":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}})",
             1, "overlap"},
            {"{}", 1, "trailing"}})
    {
        SCOPED_TRACE(c.header);
        std::ofstream f(file.path(), std::ios::binary);
        const auto len = uint64_t(std::char_traits<char>::length(c.header));
        for (int i = 0; i < 8; ++i)
            f.put(static_cast<char>(len >> (8 * i)));
        f << c.header << std::string(c.payload, '\0');
        f.close();
        try
        {
            (void)loadWeightStore(file.path());
            FAIL() << "accepted invalid safetensors";
        }
        catch (const irt::Exception &e)
        {
            EXPECT_NE(std::string(e.what()).find(c.reason), std::string::npos) << e.what();
        }
    }
    std::ofstream(file.path(), std::ios::binary).write("PK", 2);
    test::model::ExpectIrtExceptionCode([&] { loadWeightStore(file.path()); }, irt::Status::ERROR_INVALID_ARGUMENT);
}

TEST(WeightLoaderTest, ExplicitStateDictionarySelectsOnlyItsTensors)
{
    for (auto file : {"torch4.zip.fixture", "legacy.fixture"})
    {
        const auto store = loadWeightStore(fixtures / file, "optimizer");
        ASSERT_EQ(store.tensors().size(), 1u);
        EXPECT_EQ(store.tensors().at("unused"), std::vector<float>(7, 1));
        test::model::ExpectIrtExceptionCode([&] { loadWeightStore(fixtures / file, "missing"); },
                                            irt::Status::ERROR_INVALID_ARGUMENT);
    }
}

TEST(WeightLoaderTest, RejectsMalformedMetadataStorageAndViews)
{
    for (auto file :
         {"bad-storage-length.fixture", "bad-view-offset.fixture", "bad-pickle-stop.fixture", "bad-memo.fixture"})
    {
        SCOPED_TRACE(file);
        test::model::ExpectIrtExceptionCode([&] { loadWeightStore(fixtures / file); },
                                            irt::Status::ERROR_INVALID_ARGUMENT);
    }
    test::model::ExpectIrtExceptionCode([&] { loadWeightStore(fixtures / "bad-unsupported-opcode.fixture"); },
                                        irt::Status::ERROR_NOT_IMPLEMENTED);
}

TEST(WeightLoaderTest, DoesNotSilentlyDropUnsupportedModelTensor)
{
    test::model::ExpectIrtExceptionCode([&] { loadWeightStore(fixtures / "unsupported-layout.fixture"); },
                                        irt::Status::ERROR_NOT_IMPLEMENTED);
}

TEST(WeightLoaderTest, WtsRoundTripPreservesFloatBitPatterns)
{
    const std::vector<uint32_t> patterns{0x80000000, 0x00000001, 0x7fc12345, 0x7f800000, 0xff800000};
    std::vector<float>          values;
    for (auto b : patterns) values.push_back(std::bit_cast<float>(b));
    LoadedWeights weights;
    weights.add("special", values);
    weights.add("empty", {});
    test::model::TempWeightsFile file;
    writeWtsFile(weights, file.path());
    auto restored = loadWeightStore(file.path());
    ASSERT_TRUE(restored.tensors().at("empty").empty());
    ASSERT_EQ(restored.tensors().at("special").size(), patterns.size());
    for (size_t i = 0; i < patterns.size(); ++i)
        EXPECT_EQ(std::bit_cast<uint32_t>(restored.tensors().at("special")[i]), patterns[i]);
}
} // namespace
