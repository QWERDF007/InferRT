/**
 * @file DinoFeatureCache.cpp
 * @brief 候选特征网格缓存实现。
 */

#include "DinoFeatureCache.hpp"

#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>

namespace irt::features::priv {

namespace {

uint64_t vectorBytes(const std::vector<float> &values) noexcept
{
    constexpr auto maximum = std::numeric_limits<uint64_t>::max();
    const auto     capacity = static_cast<uint64_t>(values.capacity());
    return capacity > maximum / sizeof(float) ? maximum : capacity * sizeof(float);
}

uint64_t gridBytes(const DinoFeatureGrid &grid) noexcept
{
    constexpr auto maximum    = std::numeric_limits<uint64_t>::max();
    const auto     token_bytes = vectorBytes(grid.tokens);
    const auto     area_bytes  = vectorBytes(grid.valid_area);
    return token_bytes > maximum - area_bytes ? maximum : token_bytes + area_bytes;
}

} // namespace

DinoFeatureGridCache::DinoFeatureGridCache(const uint64_t budget_bytes)
    : cache_(budget_bytes)
{
}

std::shared_ptr<const DinoFeatureGrid> DinoFeatureGridCache::find(const std::string &key)
{
    return cache_.find(key);
}

void DinoFeatureGridCache::insert(const std::string &key, std::shared_ptr<const DinoFeatureGrid> grid)
{
    if (grid == nullptr)
    {
        return;
    }
    const auto item_bytes = gridBytes(*grid);
    cache_.insert(key, std::move(grid), item_bytes);
}

size_t DinoFeatureGridCache::hits() const noexcept
{
    return cache_.hits();
}

size_t DinoFeatureGridCache::misses() const noexcept
{
    return cache_.misses();
}

uint64_t DinoFeatureGridCache::bytes() const noexcept
{
    return cache_.bytes();
}

std::string dinoFeatureCacheKey(const std::string &image_identity, const std::string &extractor_signature,
                                const DinoRect &crop)
{
    std::ostringstream stream;
    stream << image_identity.size() << ':' << image_identity << '|';
    stream << extractor_signature.size() << ':' << extractor_signature << '|';
    stream << std::setprecision(17) << crop.x0 << ',' << crop.y0 << ',' << crop.x1 << ',' << crop.y1;
    return stream.str();
}

} // namespace irt::features::priv
