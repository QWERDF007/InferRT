/**
 * @file TestRoiCluster.cpp
 * @brief ``RoiCluster`` 公共配置与输入校验测试。
 */

#include <gtest/gtest.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/features/RoiCluster.hpp>

TEST(RoiClusterTest, DefaultConstructsWithRoiFeatureDefaults)
{
    const irt::features::RoiCluster cluster;

    EXPECT_EQ(cluster.config().model_name, irt::features::RoiCluster::kDefaultModelName);
    EXPECT_EQ(cluster.config().feature_name, irt::features::RoiCluster::kDefaultFeatureName);
    EXPECT_EQ(cluster.config().patch_size, 16);
    EXPECT_FLOAT_EQ(cluster.config().crop_margin, 0.05f);
    EXPECT_EQ(cluster.featureDim(), 0);
}

TEST(RoiClusterTest, ConstructorRejectsInvalidRoiFeatureConfig)
{
    irt::features::RoiClusterConfig bad_model;
    bad_model.model_name = "not_a_model";
    EXPECT_THROW(irt::features::RoiCluster cluster(bad_model), irt::Exception);

    irt::features::RoiClusterConfig empty_feature;
    empty_feature.feature_name = "";
    EXPECT_THROW(irt::features::RoiCluster cluster(empty_feature), irt::Exception);
}
