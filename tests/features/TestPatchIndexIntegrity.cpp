#include "patch/PatchIndex.hpp"

#include <gtest/gtest.h>

TEST(PatchIndexTest, RejectsInteriorPayloadMutationWithoutReplacingLoadedRows)
{
    using irt::features::patch::PatchIndex;
    PatchIndex written;
    written.engine = 13;
    written.stride = 128;
    written.resize(33);
    written.ids[0] = 74;
    auto path = std::filesystem::path(testing::TempDir()) / ("roi-checksum-" + std::to_string(std::random_device{}()));
    written.save(path);
    PatchIndex loaded;
    loaded.engine = 13;
    loaded.stride = 128;
    loaded.read(path);
    ASSERT_EQ(loaded.ids, written.ids);
    std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(67001);
    file.put('x');
    file.close();
    loaded.ids.front() = 19;
    EXPECT_THROW(loaded.read(path), irt::Exception);
    EXPECT_EQ(loaded.ids.front(), 19);
    std::filesystem::remove(path);
}
