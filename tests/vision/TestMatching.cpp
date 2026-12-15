#include <gtest/gtest.h>
#include <inferrt/vision/Vision.hpp>
#include <opencv2/imgproc.hpp>
namespace v = irt::vision;

namespace {
cv::Mat patch()
{
    cv::Mat t(47, 55, CV_8UC1, cv::Scalar(28));
    cv::rectangle(t, {7, 9, 21, 11}, cv::Scalar(180), -1);
    cv::circle(t, {37, 32}, 7, cv::Scalar(238), -1);
    cv::line(t, {11, 34}, {24, 26}, cv::Scalar(156), 3);
    return t;
}
} // namespace

TEST(Matching, ShapeMultipleObjectsAndSerializedModel)
{
    auto    t = patch();
    cv::Mat scene(157, 177, CV_8U, cv::Scalar(28));
    t.copyTo(scene(cv::Rect(9, 17, t.cols, t.rows)));
    t.copyTo(scene(cv::Rect(103, 88, t.cols, t.rows)));
    v::ShapeModelCreateParams train;
    train.angle_start_rad            = 0;
    train.angle_extent_rad           = 0;
    auto                    m        = v::ShapeModel::create(t, {}, train);
    auto                    restored = v::ShapeModel::deserialize(m.serialize());
    v::ShapeModelFindParams options;
    options.angle_start_rad  = 0;
    options.angle_extent_rad = 0;
    options.min_score        = 0.86;
    options.num_matches      = 0;
    auto hits                = restored.find(scene, options);
    ASSERT_EQ(hits.size(), 2u);
    std::sort(hits.begin(), hits.end(), [](auto a, auto b) { return a.center.x < b.center.x; });
    auto ref = m.resolvedParams().origin;
    EXPECT_LT(cv::norm(hits[0].center - ref - cv::Point2d(9, 17)), 0.03);
    EXPECT_LT(cv::norm(hits[1].center - ref - cv::Point2d(103, 88)), 0.03);
    EXPECT_NEAR(hits[0].alignment.determinant(), 1, 1e-9);
}

TEST(Matching, CorrelationInvertedAndRestrictedSearch)
{
    auto    t = patch();
    cv::Mat scene(130, 160, CV_8U, cv::Scalar(227)), inv = 255 - t;
    inv.copyTo(scene(cv::Rect(51, 42, t.cols, t.rows)));
    v::NccModelCreateParams train;
    train.metric            = v::NccMetric::IgnoreGlobalPolarity;
    train.angle_start_rad   = 0;
    train.angle_extent_rad  = 0;
    auto                  m = v::NccModel::deserialize(v::NccModel::create(t, {}, train).serialize());
    v::NccModelFindParams o;
    o.angle_start_rad  = 0;
    o.angle_extent_rad = 0;
    o.min_score        = .98;
    auto hits          = m.find(scene, o);
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_LT(cv::norm(hits[0].center - m.resolvedParams().origin - cv::Point2d(51, 42)), 0.03);
    cv::Mat mask(scene.size(), CV_8U, cv::Scalar(0));
    mask.rowRange(0, 20).setTo(255);
    EXPECT_TRUE(m.find(scene, o, mask).empty());
}

TEST(Matching, ScaledShapeHasARigidAlignmentAndSeparateSimilarity)
{
    auto t = patch();
    cv::GaussianBlur(t, t, {5, 5}, 1);
    v::ShapeModelCreateParams tr;
    tr.scale_min      = .8;
    tr.scale_max      = 1.2;
    tr.angle_step_rad = CV_PI / 180;
    tr.max_features   = 96;
    auto model        = v::ShapeModel::create(t, {}, tr);
    auto center       = model.resolvedParams().origin;
    EXPECT_EQ(model.resolvedParams().level1_feature_count, 96);
    for (double scale : {.85, 1.15})
    {
        auto mat = cv::getRotationMatrix2D(center, -7.0, scale);
        mat.at<double>(0, 2) += 52.35;
        mat.at<double>(1, 2) += 40.4;
        cv::Mat scene;
        cv::warpAffine(t, scene, mat, {180, 145}, cv::INTER_CUBIC, cv::BORDER_CONSTANT, cv::Scalar(28));
        v::ShapeModelFindParams p;
        p.scale_min        = .8;
        p.scale_max        = 1.2;
        p.angle_start_rad  = 0;
        p.angle_extent_rad = .25;
        p.sub_pixel        = v::ShapeSubPixel::LeastSquaresVeryHigh;
        auto hits          = model.find(scene, p);
        ASSERT_EQ(hits.size(), 1u);
        EXPECT_NEAR(hits[0].scale, scale, .015);
        EXPECT_NEAR(hits[0].angle_rad, 7 * CV_PI / 180, .01);
        EXPECT_LT(cv::norm(hits[0].center - center - cv::Point2d(52.35, 40.4)), .25);
        EXPECT_NEAR(hits[0].alignment.determinant(), 1, 1e-9);
    }
}

TEST(Matching, NccSubpixelWithChangedBrightness)
{
    auto t = patch();
    cv::GaussianBlur(t, t, {7, 7}, 1.4);
    auto    model = v::NccModel::create(t);
    auto    c     = model.resolvedParams().origin;
    cv::Mat image, M = (cv::Mat_<double>(2, 3) << 1, 0, 54.25, 0, 1, 43.375);
    cv::warpAffine(t, image, M, {160, 150}, cv::INTER_CUBIC, cv::BORDER_CONSTANT, cv::Scalar(28));
    image.convertTo(image, CV_8U, .6, 30);
    for (auto mode : {v::NccSubPixel::QuadraticInterpolation, v::NccSubPixel::InverseCompositionalGN})
    {
        v::NccModelFindParams p;
        p.angle_start_rad  = 0;
        p.angle_extent_rad = 0;
        p.sub_pixel        = mode;
        auto hits          = model.find(image, p);
        ASSERT_EQ(hits.size(), 1u);
        EXPECT_LT(cv::norm(hits[0].center - c - cv::Point2d(54.25, 43.375)), .08);
    }
}

TEST(Matching, NccCandidatesKeepIndependentPhotometryAndPose)
{
    auto t = patch();
    cv::GaussianBlur(t, t, {7, 7}, 1.4);
    v::NccModelCreateParams train;
    train.metric = v::NccMetric::IgnoreGlobalPolarity;
    auto model = v::NccModel::create(t, {}, train);
    const auto origin = model.resolvedParams().origin;
    cv::Mat scene(112, 224, CV_8U, cv::Scalar(28));
    const cv::Point2d translations[] = {{24.25, 26.375}, {136.625, 32.25}};
    for (int i = 0; i < 2; ++i)
    {
        cv::Mat tile;
        auto d = translations[i] - cv::Point2d(112 * i, 0);
        cv::warpAffine(t, tile, cv::Matx23d(1, 0, d.x, 0, 1, d.y), {112, 112},
                       cv::INTER_CUBIC, cv::BORDER_CONSTANT, cv::Scalar(28));
        tile.convertTo(scene.colRange(112 * i, 112 * (i + 1)), CV_8U, i ? -1. : .6, i ? 255 : 30);
    }
    v::NccModelFindParams p;
    p.num_matches = 2;
    p.min_score = .9;
    p.angle_start_rad = p.angle_extent_rad = 0;
    for (auto mode : {v::NccSubPixel::QuadraticInterpolation, v::NccSubPixel::InverseCompositionalGN})
    {
        p.sub_pixel = mode;
        auto hits = model.find(scene, p);
        ASSERT_EQ(hits.size(), 2u);
        std::sort(hits.begin(), hits.end(), [](auto a, auto b) { return a.center.x < b.center.x; });
        for (int i = 0; i < 2; ++i)
        {
            EXPECT_LT(cv::norm(hits[i].center - origin - translations[i]), .08);
            EXPECT_EQ(hits[i].angle_rad, 0.);
        }
    }
}

TEST(Matching, AnalyticallySampledFractionalPose)
{
    const cv::Point2d origin(74, 66), target(108.31, 97.43);
    const double      angle  = 7.37 * CV_PI / 180;
    auto              render = [](cv::Size size, cv::Point2d center, double theta)
    {
        cv::Mat im(size, CV_8U);
        auto    toLocal = v::Transform2D::fromRigid(-theta, 0, 0);
        for (int y = 0; y < im.rows; ++y)
            for (int x = 0; x < im.cols; ++x)
            {
                auto   q         = toLocal.apply(cv::Point2d(x, y) - center);
                double intensity = 22;
                for (auto disk : {cv::Vec3d(-30, -18, 18), cv::Vec3d(31, 11, 12), cv::Vec3d(3, 35, 9)})
                    intensity += 95 * (1 + std::tanh((disk[2] - std::hypot(q.x - disk[0], q.y - disk[1])) / 1.9));
                im.at<uchar>(y, x) = cv::saturate_cast<uchar>(intensity);
            }
        return im;
    };
    auto                    templ = render({149, 133}, origin, 0), scene = render({224, 195}, target, angle);
    auto                    model = v::ShapeModel::create(templ);
    v::ShapeModelFindParams p;
    p.angle_start_rad  = 0;
    p.angle_extent_rad = .25;
    p.sub_pixel        = v::ShapeSubPixel::LeastSquaresVeryHigh;
    auto hits          = model.find(scene, p);
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_LT(cv::norm(hits.front().center - target), .03);
    EXPECT_LT(std::abs(hits.front().angle_rad - angle) * 180 / CV_PI, .03);
    v::NccModelCreateParams nc;
    nc.metric                 = v::NccMetric::IgnoreGlobalPolarity;
    auto                  ncc = v::NccModel::create(templ, {}, nc);
    v::NccModelFindParams np;
    np.angle_start_rad  = 0;
    np.angle_extent_rad = .25;
    np.sub_pixel        = v::NccSubPixel::InverseCompositionalGN;
    for (bool invert : {false, true})
    {
        cv::Mat adjusted;
        scene.convertTo(adjusted, CV_8U, invert ? -1 : .6, invert ? 255 : 30);
        auto n = ncc.find(adjusted, np);
        ASSERT_EQ(n.size(), 1u);
        EXPECT_LT(cv::norm(n.front().center - target), .03);
        EXPECT_LT(std::abs(n.front().angle_rad - angle) * 180 / CV_PI, .03);
    }
}

TEST(Matching, ShapeMetricsRespectOrientationUnderIntensityAndColorChanges)
{
    auto t = patch();
    for (auto metric : {v::ShapeMetric::UsePolarity, v::ShapeMetric::IgnoreGlobalPolarity,
                        v::ShapeMetric::IgnoreLocalPolarity, v::ShapeMetric::IgnoreColorPolarity})
    {
        cv::Mat input = t.clone(), pattern = t.clone();
        if (metric == v::ShapeMetric::IgnoreGlobalPolarity)
            input = 255 - t;
        if (metric == v::ShapeMetric::IgnoreLocalPolarity)
        {
            input.setTo(128);
            pattern.setTo(128);
            pattern.setTo(225, t > 28);
            input.setTo(225, t > 28);
            input.setTo(31, t == 180);
        }
        if (metric == v::ShapeMetric::IgnoreColorPolarity)
        {
            cv::Mat neutral(t.size(), CV_8U, cv::Scalar(28));
            cv::merge(std::vector<cv::Mat>{t, neutral, neutral}, pattern);
            cv::merge(std::vector<cv::Mat>{neutral, neutral, t}, input);
        }
        cv::Mat scene(111, 131, input.type(), cv::Scalar::all(input.ptr<uchar>(0)[0]));
        input.copyTo(scene(cv::Rect(38, 31, input.cols, input.rows)));
        v::ShapeModelCreateParams tr;
        tr.metric                     = metric;
        auto                    model = v::ShapeModel::create(pattern, {}, tr);
        v::ShapeModelFindParams f;
        f.angle_start_rad  = 0;
        f.angle_extent_rad = 0;
        f.min_score        = .75;
        auto hits          = model.find(scene, f);
        ASSERT_EQ(hits.size(), 1u) << int(metric);
        EXPECT_LT(cv::norm(hits[0].center - model.resolvedParams().origin - cv::Point2d(38, 31)), .15);
    }
}

TEST(Matching, LocalDeformationAndPartialOcclusionRetainTheObject)
{
    cv::Mat t(83, 121, CV_8U, cv::Scalar(25));
    for (int x : {14, 39, 69, 94})
    {
        if (x < 60)
            cv::rectangle(t, {x, 13, 11, 21}, 200, -1);
        else
            cv::line(t, {x - 3, 25}, {x + 12, 10}, 200, 4);
        cv::circle(t, {x + 5, 54 + x % 7}, 6 + x % 4, 225, -1);
    }
    auto model = v::ShapeModel::create(t);
    for (int delta : {1, 2, 3, 4, 5})
    {
        cv::Mat scene(169, 226, CV_8U, cv::Scalar(25));
        auto    at = cv::Point(42, 37);
        t.copyTo(scene(cv::Rect(at, t.size())));
        cv::Rect moved(8, 8, 22, 31);
        scene(moved + at).setTo(25);
        t(moved).copyTo(scene(moved + at + cv::Point(0, delta)));
        cv::line(scene, {15, 38}, {33, 112}, 240, 3);
        v::ShapeModelFindParams p;
        p.angle_start_rad  = 0;
        p.angle_extent_rad = 0;
        p.min_score        = .65;
        p.max_deformation  = delta;
        auto hits          = model.find(scene, p);
        ASSERT_EQ(hits.size(), 1u);
        EXPECT_LT(cv::norm(hits[0].center - model.resolvedParams().origin - cv::Point2d(at)), 1.);
        scene(cv::Rect(at.x + 60, at.y, 61, t.rows)).setTo(25);
        p.min_score  = .37;
        auto partial = model.find(scene, p);
        ASSERT_EQ(partial.size(), 1u);
        EXPECT_LT(cv::norm(partial[0].center - model.resolvedParams().origin - cv::Point2d(at)), 1.);
    }
}

TEST(Matching, ScalarAndDispatchedPoseAgree)
{
    const bool optimized = cv::useOptimized();
    auto       t         = patch();
    auto       model     = v::ShapeModel::create(t);
    cv::Mat    img;
    auto       pose = cv::getRotationMatrix2D(model.resolvedParams().origin, -6.4, 1);
    pose.at<double>(0, 2) += 43.1;
    pose.at<double>(1, 2) += 36.7;
    cv::warpAffine(t, img, pose, {157, 129}, cv::INTER_CUBIC, cv::BORDER_CONSTANT, cv::Scalar(28));
    v::ShapeModelFindParams opts;
    opts.angle_start_rad  = 0;
    opts.angle_extent_rad = .23;
    auto dispatched       = model.find(img, opts);
    cv::setUseOptimized(false);
    auto scalar = model.find(img, opts);
    cv::setUseOptimized(optimized);
    ASSERT_EQ(dispatched.size(), 1u);
    ASSERT_EQ(scalar.size(), 1u);
    EXPECT_NEAR(scalar[0].score, dispatched[0].score, 1e-4);
    EXPECT_LT(cv::norm(scalar[0].center - dispatched[0].center), 1e-3);
    EXPECT_NEAR(scalar[0].angle_rad, dispatched[0].angle_rad, 1e-3 * CV_PI / 180.);
}

TEST(Matching, HoleMaskExcludesExteriorDistractorsBeforeCoarseLimit)
{
    auto t = patch();
    cv::Mat scene(360, 480, CV_8U, cv::Scalar(28));
    // Place 16 identical strong distractors arranged around the exterior, leaving a central hole.
    for (int row = 0; row < 4; ++row)
    {
        for (int col = 0; col < 5; ++col)
        {
            if (row >= 1 && row <= 2 && col >= 1 && col <= 3)
                continue;
            t.copyTo(scene(cv::Rect(20 + col * 90, 20 + row * 80, t.cols, t.rows)));
        }
    }
    // Place the true target inside the central hole with partial occlusion (score ~0.85 < 1.0).
    const cv::Point target_tl(210, 145);
    cv::Mat partial = t.clone();
    partial.colRange(0, 10).setTo(28);
    partial.copyTo(scene(cv::Rect(target_tl, t.size())));

    auto model = v::ShapeModel::create(t);
    const auto origin = model.resolvedParams().origin;
    cv::Mat mask = cv::Mat::zeros(scene.size(), CV_8U);
    // Allow only the target region and two far corners so boundingRect(mask) spans all 16 distractors.
    cv::rectangle(mask, cv::Rect(cv::Point(cvRound(target_tl.x + origin.x) - 3, cvRound(target_tl.y + origin.y) - 3),
                                 cv::Size(7, 7)), cv::Scalar(255), -1);
    mask.at<uchar>(5, 5) = 255;
    mask.at<uchar>(scene.rows - 5, scene.cols - 5) = 255;

    v::ShapeModelFindParams opts;
    opts.angle_start_rad  = 0;
    opts.angle_extent_rad = 0;
    opts.min_score        = 0.70;
    opts.num_matches      = 1;
    auto hits             = model.find(scene, opts, mask);
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_LT(cv::norm(hits[0].center - origin - cv::Point2d(target_tl)), 1.0);
}

TEST(Matching, IgnoreColorPolarityRejectsTwoChannelsAndCorruptContourType)
{
    cv::Mat two_ch(32, 32, CV_8UC2, cv::Scalar(10, 200));
    v::ShapeModelCreateParams tr;
    tr.metric = v::ShapeMetric::IgnoreColorPolarity;
    EXPECT_THROW(v::ShapeModel::create(two_ch, {}, tr), irt::Exception);

    auto model = v::ShapeModel::create(patch());
    auto bytes = model.serialize();
    std::string yaml(bytes.begin(), bytes.end());
    // Replace CV_64FC2 ("dt: \"2d\"" or "dt: d") in chains with "dt: i" / wrong type if present, or test round-trip.
    // Let's inject a chain with integer Mat into the serialized YAML:
    auto pos = yaml.find("chains:");
    ASSERT_NE(pos, std::string::npos);
    cv::FileStorage fs(yaml, cv::FileStorage::READ | cv::FileStorage::MEMORY);
    EXPECT_TRUE(fs.isOpened());
    // Rewrite a corrupted YAML with wrong contour matrix type (CV_32SC2 instead of CV_64FC2).
    auto first_dt = yaml.find("dt: \"2d\"", pos);
    if (first_dt != std::string::npos)
    {
        yaml.replace(first_dt, 8, "dt: \"2i\"");
        std::vector<std::uint8_t> corrupt(yaml.begin(), yaml.end());
        EXPECT_THROW(v::ShapeModel::deserialize(corrupt), irt::Exception);
    }
}
