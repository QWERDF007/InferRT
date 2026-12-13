#pragma once

#include <inferrt/core/Tensor.hpp>

namespace irt::ops::detail {

inline size_t curveElements(int64_t rows, int64_t dims)
{
    if (dims <= 0)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Curve dimension must be positive");
    const auto count = checkedSizeMul(checkedInt64ToSize(rows, "Curve rows"),
                                      checkedInt64ToSize(dims, "Curve dimensions"), "Curve elements");
    if (count > std::vector<float>().max_size())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Curve matrix exceeds addressable storage");
    return count;
}

} // namespace irt::ops::detail
