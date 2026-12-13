#include <inferrt/model/Classifier.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <numeric>

namespace irt {
std::vector<Classifications> decodeClassifications(std::span<const float> logits, const Shape &shape, int top_k,
                                                   std::span<const std::string> labels)
{
    if (shape.rank() != 2 || shape[0] <= 0 || shape[1] < 2 || shape[1] > INT_MAX
        || shape.elementCount() != logits.size())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected classification logits [B,C] with C >= 2");
    const auto classes = static_cast<size_t>(shape[1]);
    if (!labels.empty() && labels.size() != classes)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Classification label count must equal class count");
    if (top_k <= 0)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "top_k must be positive");

    const auto                   k = std::min(size_t(top_k), classes);
    std::vector<Classifications> result(static_cast<size_t>(shape[0]));
    std::vector<int>             order(classes);
    for (size_t i = 0; i < result.size(); ++i)
    {
        const auto row = logits.subspan(i * classes, classes);
        if (!std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); }))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Nonfinite classification logit in row %zu", i);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                          [&](int a, int b) { return row[a] == row[b] ? a < b : row[a] > row[b]; });
        const double peak = row[order.front()];
        double       sum  = 0;
        for (float value : row) sum += std::exp(value - peak);
        result[i].reserve(k);
        for (size_t j = 0; j < k; ++j)
        {
            const auto id    = order[j];
            auto       label = labels.empty() || labels[id].empty() ? "class_" + std::to_string(id) : labels[id];
            result[i].push_back({id, std::move(label), row[id], float(std::exp(row[id] - peak) / sum)});
        }
    }
    return result;
}
} // namespace irt
