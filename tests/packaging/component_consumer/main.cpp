#include <inferrt/core/Version.h>

#include <iostream>
#include <string_view>

#if defined(INFERRT_COMPONENT_core)
#    include <inferrt/core/Tensor.hpp>
#elif defined(INFERRT_COMPONENT_util)
#    include <inferrt/util/Device.hpp>
#elif defined(INFERRT_COMPONENT_ops)
#    include <inferrt/ops/DBSCAN.hpp>
#elif defined(INFERRT_COMPONENT_cvcuda)
#    include <inferrt/cvcuda/OpNMS.hpp>
#elif defined(INFERRT_COMPONENT_model)
#    include <inferrt/model/Classifier.hpp>
#    include <inferrt/model/InstanceSegmenter.hpp>
#    include <inferrt/model/Detector.hpp>
#    include <inferrt/model/ModelFactory.hpp>
#    include <inferrt/model/ImagePreprocessor.hpp>
#elif defined(INFERRT_COMPONENT_engine)
#    include <inferrt/engine/ImageStream.hpp>
#elif defined(INFERRT_COMPONENT_features)
#    include <inferrt/features/DinoRegionSearch.hpp>
#    include <inferrt/features/ImageFeatureEncoder.hpp>
#    include <inferrt/features/RoiFeatureEncoder.hpp>
#    include <inferrt/features/SAMImagePredictor.hpp>
#elif defined(INFERRT_COMPONENT_search)
#    include <inferrt/search/ImageSearch.hpp>
#elif defined(INFERRT_COMPONENT_task)
#    include <inferrt/task/FeatureStream.hpp>
#    if defined(INFERRT_BUILD_SEARCH) && INFERRT_BUILD_SEARCH
#        include <inferrt/task/Task.hpp>
#        include <inferrt/task/TaskStream.hpp>
#    endif
#elif defined(INFERRT_COMPONENT_vision)
#    include <inferrt/vision.hpp>
#else
#    error "Unsupported InferRT component consumer"
#endif

int main(int argc, char **argv)
{
    std::cout << "InferRT component " << INFERRT_COMPONENT_NAME << " " << irt::GetVersionString() << '\n';

#if defined(INFERRT_COMPONENT_core)
    irt::Shape shape{1, 3, 2, 2};
    return shape.elementCount() == 12U ? 0 : 1;
#elif defined(INFERRT_COMPONENT_util)
    return irt::util::getCPUDeviceName().empty() ? 1 : 0;
#elif defined(INFERRT_COMPONENT_ops)
    const float            samples[] = {0.0F, 0.0F, 0.1F, 0.1F};
    irt::ops::DBSCANConfig config;
    config.eps         = 1.0F;
    config.min_samples = 1;
    const auto result  = irt::ops::dbscan(samples, 2, 2, config);
    return result.labels.size() == 2U ? 0 : 1;
#elif defined(INFERRT_COMPONENT_cvcuda)
    irt::cvcuda::NMS op;
    return op.handle() == nullptr ? 1 : 0;
#elif defined(INFERRT_COMPONENT_model)
    irt::model::IModelConfig request;
    request.setStrictPrecision(true);
    const auto preview = irt::model::previewModelBuild("yolov8-seg", request);
    if (preview.input_shapes.size() != 1 || preview.input_shapes.front() != irt::Shape{1, 3, 640, 640}
        || preview.output_names.size() != 4 || preview.output_names.back() != "proto"
        || preview.precision_policy != irt::model::PrecisionPolicy::Float32NoTF32)
        return 1;
    const auto info = irt::model::describeModel("vit_small_patch14_reg4_dinov2");
    if (info.canonical_key != "dinov2_vits14_reg" || info.build != irt::model::ModelBuild::Portable
        || !info.dynamic_batch.value_or(false) || !info.patch_tokens || info.patch_tokens->channels != 384
        || irt::model::listModels().size() != irt::model::getRegisteredModelNames().size())
        return 1;
    const float scores[]{12.f, 12.f};
    const auto best = irt::decodeClassifications(scores, {1, 2});
    if (best.size() != 1 || best[0].size() != 1 || best[0][0].score != .5f || best[0][0].class_id != 0)
        return 1;
    const float boxes[]{.5f, .5f, .5f, .5f}, logits[]{3.f};
    const irt::DetectionTensor outputs[]{{"labels", {1, 1, 1}, logits}, {"dets", {1, 1, 4}, boxes}};
    const cv::Size images[]{{80, 40}};
    const auto hits = irt::decodeDetections(outputs, images);
    if (hits.size() != 1 || hits[0].size() != 1 || hits[0][0].box.x != 20.f)
        return 1;
    const irt::DetectionTensor tensors[]{outputs[0], outputs[1], {"masks", {1, 1, 1, 1}, logits}};
    const auto instances = irt::decodeInstances(tensors, images);
    if (instances[0].size() != 1 || cv::countNonZero(instances[0][0].mask) != images[0].area())
        return 1;
    irt::model::ImagePreprocessor preprocessor;
    auto model = irt::model::CreateModel("resnet18");
    return model && model->isValid() && preprocessor.storageAllocations() == 0 ? 0 : 1;
#elif defined(INFERRT_COMPONENT_engine)
    irt::engine::EngineConfig config;
    config.model_name = "detector";
    config.preprocess.input_width = config.preprocess.input_height = 640;
    config.validate(false);
    if (argc == 2)
    {
        auto stream = irt::engine::openStream(irt::Detector::load(argv[1]));
        cv::Mat frame = cv::Mat::zeros(120, 160, CV_8UC3);
        auto request = stream.submit(frame);
        stream.close();
        return request.done() && request.result().empty() && stream.metrics().completed_requests == 1 ? 0 : 1;
    }
    return 0;
#elif defined(INFERRT_COMPONENT_features)
    irt::features::DinoRegionSearch::releaseRuntime();
    if (argc == 3 && std::string_view(argv[1]) == "--encode")
    {
        auto config = irt::features::ImageFeatureEncoder::configFor("dinov3_vits16");
        config.model_batch_size = 2;
        irt::features::ImageFeatureEncoder encoder(config, argv[2]);
        const cv::Mat image(64, 96, CV_8UC3, cv::Scalar(10, 80, 170));
        const std::vector<cv::Mat> frames{image, image.colRange(5, 72), image};
        return encoder.featureShape().elementCount() == 384 && encoder.extractBatch(frames).size() == 3 * 384
                       && encoder.extractTensorBatch(frames).size() == 3 * 384
                   ? 0 : 1;
    }
    if (argc == 2)
    {
        irt::features::RoiFeatureConfig config;
        config.model_batch_size = 4;
        irt::features::RoiFeatureEncoder encoder(config, argv[1]);
        cv::Mat image(64, 96, CV_8UC3, cv::Scalar(60, 80, 200));
        const std::vector<irt::features::RoiFrame> frames{
            {image, {{{0, 0, 64, 64}}}}, {image, {}}, {image, {{{24, 0, 88, 64}}}}};
        auto trace = encoder.trace(frames);
        if (trace.plan != encoder.explain() || trace.batches.size() != 1 || trace.batches[0].size() != 2
            || trace.batches[0][1].frame != 2 || !trace.uploaded_frames.empty())
            return 1;
        const auto &rows = trace.frames;
        return rows.size() == 3 && rows[0].features.size() == 384 && rows[1].features.empty()
                       && rows[2].features.size() == 384 && encoder.workStats().forward_batches == 1
                   ? 0 : 1;
    }
    if (argc == 3)
    {
        irt::features::SAMImagePredictor predictor;
        predictor.load(argv[1]);
        if (!predictor.canEncode())
            return 1;
        cv::Mat frame(180, 240, CV_8UC3, cv::Scalar(32, 64, 128));
        auto image = predictor.encode(frame);
        irt::features::SAMImagePrompt prompt;
        prompt.points.push_back({120, 90, 1});
        auto initial = image.predict(prompt);
        prompt.mask_input = initial.low_res_masks;
        auto refined = image.predict(prompt);
        if (predictor.encodingCount() != 1 || refined.binary_masks.size() != frame.total())
            return 1;
        predictor.load(argv[2]);
        return !predictor.canEncode() && image.predict(prompt).binary_masks == refined.binary_masks ? 0 : 1;
    }
    return 0;
#elif defined(INFERRT_COMPONENT_search)
    irt::search::ImageSearch search;
    return search.isReady() ? 1 : 0;
#elif defined(INFERRT_COMPONENT_task)
    const auto output_mode = irt::FeatureOutput::Vector;
    (void)output_mode;
#    if defined(INFERRT_BUILD_SEARCH) && INFERRT_BUILD_SEARCH
    irt::Task empty_task;
    try
    {
        (void)empty_task.detector();
        return 1;
    }
    catch (const irt::Exception &)
    {
    }
#    endif
    return 0;
#elif defined(INFERRT_COMPONENT_vision)
    namespace v = irt::vision;
    cv::Mat tile(32, 32, CV_8U, cv::Scalar(25));
    tile(cv::Rect(8, 10, 10, 13)).setTo(160);
    const auto model = irt::NccMatcher::learn(tile, {}, {.angle_extent_rad = 0});
    cv::Mat scene(48, 96, CV_8U, cv::Scalar(25));
    const cv::Rect sample(4, 8, 32, 32);
    tile.copyTo(scene(sample));
    tile.copyTo(scene(cv::Rect(60, 8, 32, 32)));
    auto hits = model.find(scene, {.min_score = .8, .top_k = 1, .exclude = sample});
    irt::Inspection task(model, .8);
    task.add("bore", irt::CircleGauge({16, 16}, 6), {5., 7.});
    const auto result = task.run(scene);
    if (result.decision != irt::Decision::Review || result.reasons != std::vector<std::string>{"ambiguous_pose"})
        return 1;
    cv::Mat              image(32, 32, CV_8U, cv::Scalar(25));
    v::MeasureRectangle2 rect{
        {16, 16},
        0,
        8,
        2
    };
    const v::Point2d points[] = {
        { 0,  1},
        { 1,  0},
        { 0, -1},
        {-1,  0}
    };
    return hits.size() == 1 && hits.front().center.x > 60 && v::measurePos(image, rect).empty() && v::fitCircle(points) ? 0 : 1;
#endif
}
