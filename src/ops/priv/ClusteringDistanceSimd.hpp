#pragma once

#include "ClusteringDistance.hpp"

#include <vector>

namespace irt::ops::detail {

[[nodiscard]] double squaredEuclideanDistanceAvx2(const float *lhs_ptr, const float *rhs_ptr, int64_t num_features);
[[nodiscard]] double manhattanDistanceAvx2(const float *lhs_ptr, const float *rhs_ptr, int64_t num_features);
[[nodiscard]] double chebyshevDistanceAvx2(const float *lhs_ptr, const float *rhs_ptr, int64_t num_features);
[[nodiscard]] double minkowskiP3DistanceAvx2(const float *lhs_ptr, const float *rhs_ptr, int64_t num_features);
[[nodiscard]] double dotProductAvx2(const float *lhs_ptr, const float *rhs_ptr, int64_t num_features);

[[nodiscard]] bool canUseAvx2Block4(int64_t num_features, ClusteringMetric metric, double minkowski_p,
                                    bool has_inverse_norms);

[[nodiscard]] DistanceBlock4 block4Avx2(const float *samples, int64_t num_features, ClusteringMetric metric,
                                        double minkowski_p, const std::vector<double> *inverse_norms, int64_t lhs,
                                        int64_t first_rhs);

[[nodiscard]] DistanceBlock4 indexedBlock4Avx2(const float *samples, int64_t num_features, ClusteringMetric metric,
                                               double minkowski_p, const std::vector<double> *inverse_norms,
                                               int64_t lhs, const int64_t *rhs_indices);

} // namespace irt::ops::detail
