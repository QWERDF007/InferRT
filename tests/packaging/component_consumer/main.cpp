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
#    include <inferrt/model/ModelFactory.hpp>
#    include <inferrt/model/ImagePreprocessor.hpp>
#elif defined(INFERRT_COMPONENT_engine)
#    include <inferrt/engine/EngineConfig.hpp>
#elif defined(INFERRT_COMPONENT_features)
#    include <inferrt/features/DinoRegionSearch.hpp>
#elif defined(INFERRT_COMPONENT_search)
#    include <inferrt/search/ImageSearch.hpp>
#elif defined(INFERRT_COMPONENT_vision)
#    include <inferrt/vision/Vision.hpp>
#else
#    error "Unsupported InferRT component consumer"
#endif

int main()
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
    irt::model::ImagePreprocessor preprocessor;
    auto model = irt::model::CreateModel("resnet18");
    return model && model->isValid() && preprocessor.storageAllocations() == 0 ? 0 : 1;
#elif defined(INFERRT_COMPONENT_engine)
    irt::engine::EngineConfig config;
    config.validate();
    return 0;
#elif defined(INFERRT_COMPONENT_features)
    irt::features::DinoRegionSearch::releaseRuntime();
    return 0;
#elif defined(INFERRT_COMPONENT_search)
    irt::search::ImageSearch search;
    return search.isReady() ? 1 : 0;
#elif defined(INFERRT_COMPONENT_vision)
    namespace v = irt::vision;
    v::ShapeModel        model;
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
    return model.empty() && v::measurePos(image, rect).empty() && v::fitCircle(points) ? 0 : 1;
#endif
}
