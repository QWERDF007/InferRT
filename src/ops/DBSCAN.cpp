#include "priv/ClusteringNeighborhood.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/ops/DBSCAN.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace irt::ops {
namespace {

class UnionFind final
{
public:
    explicit UnionFind(int64_t size)
        : parent_(static_cast<size_t>(size))
        , rank_(static_cast<size_t>(size), uint8_t{0})
    {
        for (int64_t index = 0; index < size; ++index)
        {
            parent_[static_cast<size_t>(index)] = index;
        }
    }

    [[nodiscard]] int64_t find(int64_t node)
    {
        int64_t root = node;
        while (parent_[static_cast<size_t>(root)] != root)
        {
            root = parent_[static_cast<size_t>(root)];
        }
        while (parent_[static_cast<size_t>(node)] != node)
        {
            const int64_t next                 = parent_[static_cast<size_t>(node)];
            parent_[static_cast<size_t>(node)] = root;
            node                               = next;
        }
        return root;
    }

    bool unite(int64_t lhs, int64_t rhs)
    {
        int64_t lhs_root = find(lhs);
        int64_t rhs_root = find(rhs);
        if (lhs_root == rhs_root)
        {
            return false;
        }
        if (rank_[static_cast<size_t>(lhs_root)] < rank_[static_cast<size_t>(rhs_root)])
        {
            std::swap(lhs_root, rhs_root);
        }
        parent_[static_cast<size_t>(rhs_root)] = lhs_root;
        if (rank_[static_cast<size_t>(lhs_root)] == rank_[static_cast<size_t>(rhs_root)])
        {
            ++rank_[static_cast<size_t>(lhs_root)];
        }
        return true;
    }

private:
    std::vector<int64_t> parent_;
    std::vector<uint8_t> rank_;
};

constexpr size_t kMaxCachedAdjacencyBytes = 256ull * 1024ull * 1024ull;

class PairAdjacencyCache final
{
public:
    explicit PairAdjacencyCache(int64_t num_samples)
        : num_samples_(num_samples)
    {
        const size_t pair_count = pairCount(num_samples_);
        const size_t word_count = (pair_count + 63ull) / 64ull;
        if (word_count == 0)
        {
            return;
        }
        bits_.assign(word_count, uint64_t{0});
    }

    [[nodiscard]] bool enabled() const
    {
        return !bits_.empty();
    }

    void set(int64_t lhs, int64_t rhs)
    {
        const size_t index = pairIndex(lhs, rhs, num_samples_);
        bits_[index / 64ull] |= uint64_t{1} << (index % 64ull);
    }

    [[nodiscard]] bool test(int64_t lhs, int64_t rhs) const
    {
        if (lhs == rhs)
        {
            return true;
        }
        const size_t index = pairIndex(lhs, rhs, num_samples_);
        return (bits_[index / 64ull] & (uint64_t{1} << (index % 64ull))) != 0;
    }

private:
    [[nodiscard]] static size_t pairCount(int64_t num_samples)
    {
        // Check n*(n-1)/2 bits against the budget before multiplying.
        if (num_samples <= 1 || static_cast<uint64_t>(num_samples) > 16ull * kMaxCachedAdjacencyBytes / (num_samples - 1))
        {
            return 0;
        }
        const auto n = static_cast<size_t>(num_samples);
        return n * (n - 1ull) / 2ull;
    }

    [[nodiscard]] static size_t pairIndex(int64_t lhs, int64_t rhs, int64_t num_samples)
    {
        if (lhs > rhs)
        {
            std::swap(lhs, rhs);
        }
        const auto n   = static_cast<size_t>(num_samples);
        const auto row = static_cast<size_t>(lhs);
        return row * (2ull * n - row - 1ull) / 2ull + static_cast<size_t>(rhs - lhs - 1);
    }

    int64_t               num_samples_{0};
    std::vector<uint64_t> bits_;
};

template <typename IsCore, typename VisitNeighbors>
DBSCANResult labelClusters(int64_t num_samples, IsCore isCore, VisitNeighbors visitNeighbors)
{
    DBSCANResult result;
    result.labels.assign(static_cast<size_t>(num_samples), -1);
    std::vector<uint8_t> is_core(result.labels.size());
    for (int64_t sample = 0; sample < num_samples; ++sample)
    {
        if (isCore(sample))
        {
            is_core[sample] = 1;
            result.core_sample_indices.push_back(sample);
        }
    }

    size_t components = result.core_sample_indices.size();
    if (!components)
        return result;

    UnionFind sets(num_samples);
    for (const auto sample : result.core_sample_indices)
    {
        if (components == 1)
            break;
        visitNeighbors(sample, sample + 1, is_core, [&](int64_t other)
        {
            if (sets.unite(sample, other))
                --components;
        });
    }

    // Assign labels in input order, independent of tree traversal and union roots.
    std::vector<int64_t> labels(result.labels.size(), -1);
    int64_t next_label = 0;
    for (const auto sample : result.core_sample_indices)
    {
        auto &label = labels[sets.find(sample)];
        if (label < 0)
            label = next_label++;
        result.labels[sample] = label;
    }
    for (int64_t sample = 0; sample < num_samples; ++sample)
    {
        if (is_core[sample])
            continue;
        auto &label = result.labels[sample];
        visitNeighbors(sample, 0, is_core, [&](int64_t other)
        {
            if (label < 0 || result.labels[other] < label)
                label = result.labels[other];
        });
    }
    return result;
}

template <typename Distance>
[[nodiscard]] DBSCANResult dbscanBruteWithDistance(int64_t num_samples, const DBSCANConfig &config,
                                                   double search_radius, Distance distance)
{
    std::vector<int64_t> neighbor_counts(static_cast<size_t>(num_samples), int64_t{1});
    PairAdjacencyCache    adjacency(num_samples);
    int64_t universal_neighbors = 0;
    for (int64_t sample = 0; sample < num_samples; ++sample)
    {
        const auto append_neighbor = [&](int64_t other)
        {
            ++neighbor_counts[static_cast<size_t>(sample)];
            ++neighbor_counts[static_cast<size_t>(other)];
            if (adjacency.enabled())
            {
                adjacency.set(sample, other);
            }
        };

        int64_t other = sample + 1;
        if constexpr (requires(const Distance &kernel, int64_t lhs, int64_t rhs, double radius) {
                          kernel.canUseBlock4();
                          kernel.withinRadiusMask4(lhs, rhs, radius);
                      })
        {
            if (distance.canUseBlock4())
            {
                for (; other + 3 < num_samples; other += 4)
                {
                    const int mask = distance.withinRadiusMask4(sample, other, search_radius);
                    if ((mask & 1) != 0)
                    {
                        append_neighbor(other);
                    }
                    if ((mask & 2) != 0)
                    {
                        append_neighbor(other + 1);
                    }
                    if ((mask & 4) != 0)
                    {
                        append_neighbor(other + 2);
                    }
                    if ((mask & 8) != 0)
                    {
                        append_neighbor(other + 3);
                    }
                }
            }
        }
        for (; other < num_samples; ++other)
        {
            if (distance(sample, other) <= search_radius)
            {
                append_neighbor(other);
            }
        }
        // This row is complete. Every universal point contributes one neighbor to every sample, including itself.
        if (neighbor_counts[sample] == num_samples && ++universal_neighbors == config.min_samples)
        {
            DBSCANResult result;
            result.labels.assign(num_samples, 0);
            result.core_sample_indices.resize(num_samples);
            std::iota(result.core_sample_indices.begin(), result.core_sample_indices.end(), int64_t{0});
            return result;
        }
    }

    auto isCore = [&](int64_t i) { return neighbor_counts[i] >= config.min_samples; };
    auto visit = [&](int64_t i, int64_t first, const auto &core, auto accept)
    {
        for (int64_t j = first; j < num_samples; ++j)
        {
            if (core[j] && (adjacency.enabled() ? adjacency.test(i, j) : distance(i, j) <= search_radius))
                accept(j);
        }
    };
    return labelClusters(num_samples, isCore, visit);
}

[[nodiscard]] DBSCANResult dbscanBrute(const float *samples, int64_t num_samples, int64_t num_features,
                                       const DBSCANConfig &config)
{
    const double search_radius = detail::clusteringSearchRadius(config.eps, config.metric, config.minkowski_p);
    if (config.metric == ClusteringMetric::Cosine)
    {
        const auto inverse_norms = detail::cosineInverseNorms(samples, num_samples, num_features);
        return dbscanBruteWithDistance(
            num_samples, config, search_radius,
            detail::SearchDistanceCalculator(samples, num_features, config.metric, config.minkowski_p, &inverse_norms));
    }

    return dbscanBruteWithDistance(num_samples, config, search_radius,
                                   detail::SearchDistanceCalculator(samples, num_features, config.metric,
                                                                    config.minkowski_p));
}

[[nodiscard]] DBSCANResult dbscanIndexed(const float *samples, int64_t num_samples, int64_t num_features,
                                         const DBSCANConfig &config)
{
    auto index = detail::makeRadiusNeighborhoodIndex(samples, num_samples, num_features, config.algorithm,
                                                     config.leaf_size, config.metric, config.minkowski_p);

    std::vector<int64_t> neighbors;
    auto isCore = [&](int64_t i)
    {
        return index->radiusNeighborCount(i, config.eps, config.min_samples) >= config.min_samples;
    };
    auto visit = [&](int64_t i, int64_t first, const auto &core, auto accept)
    {
        index->radiusNeighbors(i, config.eps, neighbors, false);
        for (const auto j : neighbors)
            if (j >= first && core[j])
                accept(j);
    };
    return labelClusters(num_samples, isCore, visit);
}

void validateInputs(const float *samples, int64_t num_samples, int64_t num_features, const DBSCANConfig &config)
{
    detail::validateSampleMatrix(samples, num_samples, num_features);
    detail::validateNeighborSearchConfig(config.algorithm, config.leaf_size);
    detail::validateMetricConfig(config.metric, config.minkowski_p);
    if (!std::isfinite(config.eps) || config.eps <= 0.0f)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "eps must be positive and finite");
    }
    if (config.min_samples < 1)
    {
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "min_samples must be positive, got %lld",
                        static_cast<long long>(config.min_samples));
    }
}

} // namespace

DBSCANResult dbscan(const float *samples, int64_t num_samples, int64_t num_features, const DBSCANConfig &config)
{
    validateInputs(samples, num_samples, num_features, config);
    if (num_samples == 0)
    {
        return {};
    }
    if (config.algorithm == ClusteringAlgorithm::Brute)
    {
        return dbscanBrute(samples, num_samples, num_features, config);
    }
    return dbscanIndexed(samples, num_samples, num_features, config);
}

} // namespace irt::ops
