#include <gtest/gtest.h>
#include <inferrt/features/RegionGallery.hpp>

#include <filesystem>
#include <map>

TEST(RegionGalleryTest, ValidatesBuildOpenArgumentsBeforeLoadingWeights)
{
    using irt::features::RegionGallery;

    const std::filesystem::path dummy_weights = "missing.wts";
    const std::filesystem::path dummy_index   = "missing_idx";

    EXPECT_THROW((void)RegionGallery::open(dummy_weights, "{}", {}, dummy_index), irt::Exception);
    EXPECT_THROW((void)RegionGallery::build(dummy_weights, "{}", {{-1, "a.png"}}, dummy_index), irt::Exception);
    EXPECT_THROW((void)RegionGallery::open(dummy_weights, "{}", {{1, ""}}, dummy_index), irt::Exception);
    EXPECT_THROW((void)RegionGallery::open(dummy_weights, "{}", {{1, "a.png"}}, ""), irt::Exception);
}
