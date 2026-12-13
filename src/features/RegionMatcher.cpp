#include "priv/dino/DinoFineMatch.hpp"
#include "priv/dino/DinoRetrievalCore.hpp"

#include <inferrt/features/RegionMatcher.hpp>
#include <inferrt/model/ModelFactory.hpp>
#include <inferrt/vision.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace irt::features {
namespace {
using priv::DinoRect;
namespace retrieval = priv::retrieval;

bool inside(cv::Rect r, cv::Size size)
{
    return !r.empty() && r.x >= 0 && r.y >= 0 && r.x <= size.width - r.width && r.y <= size.height - r.height;
}

bool allowed(cv::Rect box, const RegionRankOptions &options)
{
    if (!options.exclude)
        return true;
    const auto       &r      = *options.exclude;
    const cv::Point2d center = RegionMatch{box, 0}.center();
    return !cv::Rect2d(r).contains(center) && cv::jaccardDistance(cv::Rect2d(box), cv::Rect2d(r)) > .5;
}

struct Candidate
{
    cv::Rect     bbox;
    cv::Mat      alignment;
    RegionSource source;
    float        score;

    RegionCandidate verified(float similarity) const
    {
        return {
            {bbox, similarity},
            source,
            score
        };
    }
};

std::vector<Candidate> translationCandidates(const cv::Mat &image, const cv::Mat &sample,
                                             const RegionRankOptions &options)
{
    if (image.cols < sample.cols || image.rows < sample.rows)
        return {};

    // A coarse pyramid can erase the exact peak of a small crop next to a hard boundary.
    auto matcher = NccMatcher::learn(sample, {}, {.angle_extent_rad = 0, .num_levels = 1});
    auto peaks = matcher.find(image, {.min_score = .15, .top_k = options.candidate_limit, .exclude = options.exclude});
    std::vector<Candidate> result;
    for (const auto &peak : peaks)
    {
        cv::Rect box(cvRound(peak.center.x - (sample.cols - 1) * .5), cvRound(peak.center.y - (sample.rows - 1) * .5),
                     sample.cols, sample.rows);
        if (inside(box, image.size()) && allowed(box, options))
            result.push_back({box, {}, RegionSource::NCC, float(peak.score)});
    }
    return result;
}

std::vector<RegionCandidate> globalMatches(ImageFeatureEncoder &encoder, const cv::Mat &image, const cv::Mat &sample,
                                           const RegionRankOptions &options)
{
    const auto boxes = translationCandidates(image, sample, options);
    if (boxes.empty())
        return {};
    std::vector<cv::Mat> crops{sample};
    for (const auto &box : boxes) crops.push_back(image(box.bbox));
    auto      rows = encoder.extractTensorBatch(crops);
    const int dim  = encoder.featureDim();
    for (size_t i = 0; i < crops.size(); ++i) normalizeFeature(rows.data() + i * dim, dim, FeatureNorm::L2);

    std::vector<RegionCandidate> matches;
    for (size_t i = 0; i < boxes.size(); ++i)
    {
        const float score = retrieval::dot(rows.data(), rows.data() + (i + 1) * dim, dim);
        if (std::isfinite(score))
            matches.push_back(boxes[i].verified(std::min(1.f, score)));
    }
    return matches;
}

// A coarse patch map can lose thin rotated objects. Also propose rigid poses at a bounded template resolution.
std::vector<Candidate> rigidCandidates(const cv::Mat &image, const cv::Mat &sample, const RegionRankOptions &options)
{
    const double scale = std::min(1., 96. / std::max(sample.rows, sample.cols));
    if (std::min(sample.rows, sample.cols) * scale < 8 || std::min(image.rows, image.cols) * scale < 8)
        return {};
    cv::Mat small, scene;
    cv::resize(sample, small, {}, scale, scale, cv::INTER_AREA);
    std::optional<ShapeMatcher> matcher;
    try
    {
        matcher.emplace(ShapeMatcher::learn(small));
    }
    catch (const Exception &e)
    {
        if (e.code() != Status::ERROR_INVALID_ARGUMENT)
            throw;
        return {}; // No usable edges at this resolution. Spatial tokens still supply candidates.
    }
    cv::resize(image, scene, {}, scale, scale, cv::INTER_AREA);
    MatchOptions search{.min_score = .3, .top_k = options.candidate_limit};
    if (options.exclude)
    {
        const auto &r = *options.exclude;
        cv::Rect    excluded(cvRound(r.x * scale), cvRound(r.y * scale), std::max(1, cvRound(r.width * scale)),
                             std::max(1, cvRound(r.height * scale)));
        excluded &= cv::Rect({}, scene.size());
        if (!excluded.empty())
            search.exclude = excluded;
    }
    std::vector<Candidate> result;
    const cv::Point2d      origin((sample.cols - 1) * .5, (sample.rows - 1) * .5);
    for (const auto &hit : matcher->find(scene, search))
    {
        const auto   center = (hit.center + cv::Point2d(.5, .5)) / scale - cv::Point2d(.5, .5);
        const double c = std::abs(std::cos(hit.angle)), s = std::abs(std::sin(hit.angle));
        const int    w = cvRound(c * sample.cols + s * sample.rows);
        const int    h = cvRound(s * sample.cols + c * sample.rows);
        cv::Rect     box(cvRound(center.x - (w - 1) * .5), cvRound(center.y - (h - 1) * .5), w, h);
        if (!inside(box, image.size()) || !allowed(box, options))
            continue;
        auto matrix = cv::getRotationMatrix2D(origin, -hit.angle * 180 / CV_PI, 1);
        matrix.at<double>(0, 2) += center.x - origin.x;
        matrix.at<double>(1, 2) += center.y - origin.y;
        result.push_back({box, std::move(matrix), RegionSource::Shape, float(hit.score)});
    }
    return result;
}

void appendPatchCandidates(std::vector<Candidate> &candidates, const priv::DinoFeatureGrid &query,
                           const priv::DinoFeatureGrid &target, cv::Size image, cv::Size sample,
                           const RegionRankOptions &options)
{
    const auto                      &plan = query.plan;
    const cv::Size                   size(plan.grid_width, plan.grid_height);
    const int                        channels = query.channels;
    const double                     sx = double(image.width) / size.width, sy = double(image.height) / size.height;
    const DinoRect                   roi{0, 0, sample.width / sx, sample.height / sy};
    std::vector<retrieval::Evidence> evidence;
    std::vector<float>               tokens;
    for (const auto &s : retrieval::select(query, plan.valid_input_rect, query.valid_area, 4, 2))
    {
        evidence.push_back({
            {s.point.x * roi.width() / size.width, s.point.y * roi.height() / size.height},
            s.cell,
            s.weight
        });
        const auto *p = query.tokens.data() + size_t(s.patch) * channels;
        tokens.insert(tokens.end(), p, p + channels);
    }
    if (evidence.empty())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Sample has no valid patch tokens");
    auto                     similarity = retrieval::similarityMatrix(tokens.data(), evidence.size(), target);
    retrieval::SparseMatcher matcher(size.height, size.width, std::move(evidence), roi, std::move(similarity),
                                     target.valid_area);
    auto                     pixels = [&](const DinoRect &b)
    {
        return cv::Rect(cv::Point(cvRound(b.x0 * sx), cvRound(b.y0 * sy)),
                        cv::Point(cvRound(b.x1 * sx), cvRound(b.y1 * sy)));
    };
    auto accept = [&](const DinoRect &b)
    {
        const auto box = pixels(b);
        return inside(box, image) && allowed(box, options);
    };
    retrieval::FineOptions fine;
    fine.peaks = options.candidate_limit;
    for (auto &peak : matcher.locate(fine, {}, {}, accept))
        candidates.push_back({pixels(peak.box), {}, RegionSource::Patch, peak.score});
}

std::vector<RegionCandidate> spatialMatches(ImageFeatureEncoder &encoder, cv::Size size, const cv::Mat &image,
                                            const cv::Mat &sample, const RegionRankOptions &options)
{
    // Both inputs are stretched independently. Work in patch units until mapping back to the search image.
    priv::DinoViewPlan plan;
    plan.input_width = plan.grid_width = size.width;
    plan.input_height = plan.grid_height = size.height;
    plan.patch_size                      = 1;
    plan.valid_input_rect                = {0, 0, double(size.width), double(size.height)};
    const int channels                   = encoder.featureDim() / size.area();
    auto      grid                       = [&](const float *values)
    {
        return priv::dinoFeatureGrid(plan, channels, {values, size_t(encoder.featureDim())});
    };
    const cv::Mat          inputs[]{sample, image};
    const bool             usePatches = !options.source || options.source == RegionSource::Patch;
    const auto             features   = encoder.extractTensorBatch({inputs, usePatches ? 2u : 1u});
    const auto             query      = grid(features.data());
    std::vector<Candidate> candidates;
    if (!options.source || options.source == RegionSource::Shape)
        candidates = rigidCandidates(image, sample, options);
    if (options.source == RegionSource::NCC)
        candidates = translationCandidates(image, sample, options);
    if (usePatches)
        appendPatchCandidates(candidates, query, grid(features.data() + encoder.featureDim()), image.size(),
                              sample.size(), options);
    const priv::DinoRoi          full{false, plan.valid_input_rect};
    const auto                   reference = priv::describeTight(query, full);
    std::vector<RegionCandidate> matches;
    for (size_t start = 0; start < candidates.size(); start += encoder.maxBatchSize())
    {
        std::vector<cv::Mat> crops;
        for (size_t j = start; j < candidates.size() && crops.size() < encoder.maxBatchSize(); ++j)
        {
            const auto &candidate = candidates[j];
            if (candidate.alignment.empty())
                crops.push_back(image(candidate.bbox));
            else
                cv::warpAffine(image, crops.emplace_back(), candidate.alignment, sample.size(),
                               cv::INTER_LINEAR | cv::WARP_INVERSE_MAP);
        }
        const auto batch = encoder.extractTensorBatch(crops);
        for (size_t i = 0; i < crops.size(); ++i)
        {
            auto        candidate = grid(batch.data() + i * encoder.featureDim());
            const float score     = priv::tightScore(reference, priv::describeTight(candidate, full));
            matches.push_back(candidates[start + i].verified(score));
        }
    }
    return matches;
}
} // namespace

RegionMatcher::RegionMatcher(std::shared_ptr<ImageFeatureEncoder> encoder)
    : encoder_(std::move(encoder))
{
    if (!encoder_ || encoder_->preprocessSpec().src_color != ColorFormat::BGR)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "RegionMatcher requires a BGR encoder");
    if (encoder_->featureName() == "x_norm_patchtokens")
    {
        const auto meta = model::describePatchTokens(encoder_->modelName());
        grid_           = {encoder_->inputWidth() / meta.patch_size, encoder_->inputHeight() / meta.patch_size};
        if (encoder_->inputWidth() % meta.patch_size || encoder_->inputHeight() % meta.patch_size
            || encoder_->preprocessSpec().padding_mode != PaddingMode::DirectResize
            || encoder_->featureShape() != Shape{int64_t(grid_.width) * grid_.height, meta.channels})
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected a direct-resize DINO patch grid");
    }
}

RegionRanking RegionMatcher::rank(const cv::Mat &image, const cv::Mat &sample, RegionRankOptions options) const
{
    for (const auto *mat : {&image, &sample})
        if (mat->empty() || mat->dims != 2 || mat->type() != CV_8UC3)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected nonempty BGR uint8 image and sample");
    if (options.candidate_limit <= 0)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected positive candidate_limit");
    if (options.exclude && !inside(*options.exclude, image.size()))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Exclusion ROI outside image");

    if (options.source && options.source != RegionSource::NCC && options.source != RegionSource::Shape
        && options.source != RegionSource::Patch)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Unknown proposal source");
    if (grid_.empty() && options.source && options.source != RegionSource::NCC)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Global encoders require NCC proposals");
    return RegionRanking(grid_.empty() ? globalMatches(*encoder_, image, sample, options)
                                       : spatialMatches(*encoder_, grid_, image, sample, options));
}

RegionRanking::RegionRanking(std::vector<RegionCandidate> candidates)
    : candidates_(std::move(candidates))
{
    std::stable_sort(candidates_.begin(), candidates_.end(),
                     [](const auto &a, const auto &b) { return a.match.score > b.match.score; });
    std::vector<cv::Rect2d> kept;
    for (auto &candidate : candidates_)
    {
        const cv::Rect2d box = candidate.match.bbox;
        if (std::any_of(kept.begin(), kept.end(), [&](const auto &r) { return cv::jaccardDistance(r, box) <= .5; }))
            continue;
        kept.push_back(box);
        candidate.rank = kept.size();
    }
}

static void validateSelection(int top_k, float min_score)
{
    if (top_k <= 0 || !(min_score >= 0 && min_score <= 1))
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected positive top_k and min_score in [0, 1]");
}

std::vector<RegionMatch> RegionRanking::select(int top_k, float min_score) const
{
    validateSelection(top_k, min_score);
    std::vector<RegionMatch> result;
    for (const auto &candidate : candidates_)
    {
        if (candidate.match.score < min_score || candidate.rank > size_t(top_k))
            break;
        if (candidate.rank)
            result.push_back(candidate.match);
    }
    return result;
}

std::vector<RegionMatch> RegionMatcher::find(const cv::Mat &image, const cv::Mat &sample,
                                             RegionMatchOptions options) const
{
    validateSelection(options.top_k, options.min_score);
    return rank(image, sample, {std::max(32, options.top_k), options.exclude}).select(options.top_k, options.min_score);
}

} // namespace irt::features
