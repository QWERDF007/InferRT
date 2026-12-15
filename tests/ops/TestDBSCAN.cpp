#include "TestClusteringCommon.hpp"

#include <gtest/gtest.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/ops/DBSCAN.hpp>

#include <algorithm>
#include <cmath>
#include <vector>

TEST(DBSCANTest, SharedBorderUsesFirstClusterAtInclusiveRadius)
{
    using namespace irt::ops;
    const float x[]{-1.75f, -1.5f, -1.25f, -1, 0, 1, 1.25f, 1.5f, 1.75f, 4};
    for (auto algorithm : {ClusteringAlgorithm::Brute, ClusteringAlgorithm::KDTree, ClusteringAlgorithm::BallTree})
    {
        DBSCANConfig config;
        config.algorithm   = algorithm;
        config.leaf_size   = 1;
        config.min_samples = 4;
        config.eps         = 1;
        const auto result  = dbscan(x, 10, 1, config);
        EXPECT_EQ(result.core_sample_indices, (std::vector<int64_t>{0, 1, 2, 3, 5, 6, 7, 8}));
        EXPECT_EQ(result.labels, (std::vector<int64_t>{0, 0, 0, 0, 0, 1, 1, 1, 1, -1}));
        config.eps = std::nextafter(1.f, 0.f);
        EXPECT_EQ(dbscan(x, 10, 1, config).labels, (std::vector<int64_t>{0, 0, 0, 0, -1, 1, 1, 1, 1, -1}));
        config.min_samples = 6;
        EXPECT_EQ(dbscan(x, 10, 1, config).labels, std::vector<int64_t>(10, -1));
    }
}

TEST(DBSCANTest, UniversalNeighborDoesNotMakeEveryPointCore)
{
    using namespace irt::ops;
    DBSCANConfig config;
    config.algorithm   = ClusteringAlgorithm::Brute;
    config.min_samples = 3;
    config.eps         = 1;
    const float x[]{0, -1, 1};
    const auto result = dbscan(x, 3, 1, config);
    EXPECT_EQ(result.core_sample_indices, (std::vector<int64_t>{0}));
    EXPECT_EQ(result.labels, (std::vector<int64_t>{0, 0, 0}));
    const float dense[]{0, 0, 0, -1, 1, 1, -1};
    const auto connected = dbscan(dense, 7, 1, config);
    EXPECT_EQ(connected.core_sample_indices, (std::vector<int64_t>{0, 1, 2, 3, 4, 5, 6}));
    EXPECT_EQ(connected.labels, std::vector<int64_t>(7, 0));
}

TEST(DBSCANTest, DefaultsToKDTreeEuclideanMetric)
{
    const irt::ops::DBSCANConfig config;
    EXPECT_EQ(config.algorithm, irt::ops::ClusteringAlgorithm::KDTree);
    EXPECT_EQ(config.metric, irt::ops::ClusteringMetric::Euclidean);
}

TEST(DBSCANTest, MatchesSklearnDocumentedExample)
{
    const std::vector<float> samples{
        1.0f, 2.0f, 2.0f, 2.0f, 2.0f, 3.0f, 8.0f, 7.0f, 8.0f, 8.0f, 25.0f, 80.0f,
    };

    irt::ops::DBSCANConfig config;
    config.eps         = 3.0f;
    config.min_samples = 2;
    config.metric      = irt::ops::ClusteringMetric::Euclidean;

    const auto result = irt::ops::dbscan(samples.data(), 6, 2, config);

    EXPECT_EQ(result.core_sample_indices, (std::vector<int64_t>{0, 1, 2, 3, 4}));
    EXPECT_EQ(result.labels, (std::vector<int64_t>{0, 0, 0, 1, 1, -1}));
}

TEST(DBSCANTest, RecoversSevenClustersFromAssetData)
{
    const auto data = irt::test::loadClusterTestData(__FILE__);

    irt::ops::DBSCANConfig config;
    config.eps         = 0.8f;
    config.min_samples = 4;
    config.metric      = irt::ops::ClusteringMetric::Euclidean;

    const auto result = irt::ops::dbscan(data.samples.data(), data.num_samples, data.num_features, config);

    ASSERT_EQ(result.labels.size(), static_cast<size_t>(data.num_samples));
    EXPECT_EQ(std::count(result.labels.begin(), result.labels.end(), int64_t{-1}), 0);
    EXPECT_EQ(irt::test::countClusters(result.labels), 7);
    irt::test::expectSamePartition(result.labels, data.expected_labels);
}

TEST(DBSCANTest, SupportsNeighborSearchAlgorithms)
{
    const auto data = irt::test::loadClusterTestData(__FILE__);

    for (const auto algorithm : {irt::ops::ClusteringAlgorithm::Brute, irt::ops::ClusteringAlgorithm::KDTree,
                                 irt::ops::ClusteringAlgorithm::BallTree})
    {
        irt::ops::DBSCANConfig config;
        config.eps         = 0.8f;
        config.min_samples = 4;
        config.algorithm   = algorithm;
        config.leaf_size   = 8;
        config.metric      = irt::ops::ClusteringMetric::Euclidean;

        const auto result = irt::ops::dbscan(data.samples.data(), data.num_samples, data.num_features, config);

        EXPECT_EQ(std::count(result.labels.begin(), result.labels.end(), int64_t{-1}), 0);
        EXPECT_EQ(irt::test::countClusters(result.labels), 7);
        irt::test::expectSamePartition(result.labels, data.expected_labels);
    }
}

TEST(DBSCANTest, TreeAlgorithmsMatchBruteForSupportedNonEuclideanMetrics)
{
    const auto data = irt::test::loadClusterTestData(__FILE__);

    struct MetricCase
    {
        irt::ops::ClusteringMetric metric;
        double                     minkowski_p;
        float                      eps;
    };

    const std::vector<MetricCase> metric_cases{
        {irt::ops::ClusteringMetric::Manhattan, 2.0, 1.0f},
        {irt::ops::ClusteringMetric::Chebyshev, 2.0, 0.8f},
        {irt::ops::ClusteringMetric::Minkowski, 3.0, 1.0f},
    };

    for (const auto &metric_case : metric_cases)
    {
        irt::ops::DBSCANConfig brute_config;
        brute_config.eps         = metric_case.eps;
        brute_config.min_samples = 4;
        brute_config.algorithm   = irt::ops::ClusteringAlgorithm::Brute;
        brute_config.leaf_size   = 8;
        brute_config.metric      = metric_case.metric;
        brute_config.minkowski_p = metric_case.minkowski_p;

        const auto expected = irt::ops::dbscan(data.samples.data(), data.num_samples, data.num_features, brute_config);

        for (const auto algorithm : {irt::ops::ClusteringAlgorithm::KDTree, irt::ops::ClusteringAlgorithm::BallTree})
        {
            auto tree_config      = brute_config;
            tree_config.algorithm = algorithm;

            const auto actual
                = irt::ops::dbscan(data.samples.data(), data.num_samples, data.num_features, tree_config);

            EXPECT_EQ(actual.core_sample_indices, expected.core_sample_indices);
            EXPECT_EQ(actual.labels, expected.labels);
        }
    }
}

TEST(DBSCANTest, RejectsCosineMetricForTreeAlgorithms)
{
    const std::vector<float> samples{
        1.0f, 0.0f, 0.9f, 0.1f, 0.0f, 1.0f, 0.1f, 0.9f,
    };

    for (const auto algorithm : {irt::ops::ClusteringAlgorithm::KDTree, irt::ops::ClusteringAlgorithm::BallTree})
    {
        irt::ops::DBSCANConfig config;
        config.eps         = 0.2f;
        config.min_samples = 2;
        config.algorithm   = algorithm;
        config.metric      = irt::ops::ClusteringMetric::Cosine;

        EXPECT_THROW((void)irt::ops::dbscan(samples.data(), 4, 2, config), irt::Exception);
    }
}

TEST(DBSCANTest, RejectsInvalidArguments)
{
    const std::vector<float> samples{0.0f, 0.0f};
    irt::ops::DBSCANConfig   config;

    EXPECT_THROW((void)irt::ops::dbscan(nullptr, 1, 2, config), irt::Exception);
    EXPECT_THROW((void)irt::ops::dbscan(samples.data(), -1, 2, config), irt::Exception);
    EXPECT_THROW((void)irt::ops::dbscan(samples.data(), 1, 0, config), irt::Exception);

    config.eps = 0.0f;
    EXPECT_THROW((void)irt::ops::dbscan(samples.data(), 1, 2, config), irt::Exception);

    config.eps         = 0.5f;
    config.min_samples = 0;
    EXPECT_THROW((void)irt::ops::dbscan(samples.data(), 1, 2, config), irt::Exception);

    config.min_samples = 1;
    config.leaf_size   = 0;
    EXPECT_THROW((void)irt::ops::dbscan(samples.data(), 1, 2, config), irt::Exception);
}

TEST(DBSCANTest, LowDimCosineMixedZeroAndNonZeroVectorsClusterCorrectly)
{
    // 5 samples in 2D triggers block4Avx2 over [1..4] containing a zero vector alongside collinear non-zero vectors.
    const std::vector<float> samples{
        1.0f, 0.0f,  // 0: +x
        0.0f, 0.0f,  // 1: zero vector
        2.0f, 0.0f,  // 2: +x (cosine distance 0 to sample 0)
        3.0f, 0.0f,  // 3: +x (cosine distance 0 to sample 0)
        -1.0f, 0.0f, // 4: -x (cosine distance 2 to sample 0)
    };
    irt::ops::DBSCANConfig config;
    config.algorithm   = irt::ops::ClusteringAlgorithm::Brute;
    config.metric      = irt::ops::ClusteringMetric::Cosine;
    config.eps         = 0.1f;
    config.min_samples = 3;
    const auto result = irt::ops::dbscan(samples.data(), 5, 2, config);
    ASSERT_EQ(result.labels.size(), 5U);
    EXPECT_EQ(result.labels[0], 0);
    EXPECT_EQ(result.labels[1], -1);
    EXPECT_EQ(result.labels[2], 0);
    EXPECT_EQ(result.labels[3], 0);
    EXPECT_EQ(result.labels[4], -1);
}
