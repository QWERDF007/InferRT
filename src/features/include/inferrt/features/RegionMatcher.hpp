#pragma once

#include <inferrt/features/ImageFeatureEncoder.hpp>

#include <optional>

namespace irt::features {

struct RegionMatch
{
    cv::Rect bbox;  ///< Half-open, axis-aligned bounds relative to the search view.
    float    score; ///< Cosine for vector encoders, DINO tight-crop score for patch encoders.

    cv::Point2d center() const noexcept
    {
        return {bbox.x + (bbox.width - 1) * .5, bbox.y + (bbox.height - 1) * .5};
    }
};

struct RegionMatchOptions
{
    float                   min_score{0};
    int                     top_k{20};
    std::optional<cv::Rect> exclude{}; ///< Discard centers inside this ROI or boxes with IoU >= 0.5.
};

enum class RegionSource
{
    NCC,
    Shape,
    Patch
};

struct RegionCandidate
{
    RegionMatch  match;
    RegionSource source;
    float        proposal_score; ///< Source-specific score before encoder verification.
    size_t       rank{};         ///< One-based position after suppression, zero for a duplicate.
};

struct RegionRankOptions
{
    int                     candidate_limit{32}; ///< Per source, before verification.
    std::optional<cv::Rect> exclude{};
    std::optional<RegionSource>
        source{}; ///< Restrict proposals to one method. Defaults to Shape + Patch for spatial encoders, NCC for vectors.
};

/// Owns only scored boxes. Filtering never re-encodes images or expands the candidate pool.
class INFERRT_FEATURES_API RegionRanking
{
public:
    [[nodiscard]] const std::vector<RegionCandidate> &candidates() const & noexcept
    {
        return candidates_;
    }

    const std::vector<RegionCandidate>    &candidates() const && = delete;
    [[nodiscard]] std::vector<RegionMatch> select(int top_k = 20, float min_score = 0) const;

private:
    friend class RegionMatcher;
    explicit RegionRanking(std::vector<RegionCandidate> candidates);
    std::vector<RegionCandidate> candidates_;
};

/// Search one BGR image without a gallery. The encoder is shared, both views are borrowed until return.
/// Global embeddings rerank same-size NCC peaks. DINO x_norm_patchtokens also supports scale and rotation.
class INFERRT_FEATURES_API RegionMatcher
{
public:
    explicit RegionMatcher(std::shared_ptr<ImageFeatureEncoder> encoder);

    [[nodiscard]] RegionRanking rank(const cv::Mat &image, const cv::Mat &sample, RegionRankOptions options = {}) const;

    [[nodiscard]] std::vector<RegionMatch> find(const cv::Mat &image, const cv::Mat &sample,
                                                RegionMatchOptions options = {}) const;

private:
    std::shared_ptr<ImageFeatureEncoder> encoder_;
    cv::Size                             grid_;
};

} // namespace irt::features
