#include "VGG.hpp"

#include "Layers.hpp"

#include <cuda_runtime_api.h>
#include <inferrt/core/Exception.hpp>
#include <inferrt/model/IModel.h>

#include <string>
#include <vector>

namespace irt::model {

namespace {

struct VGGConfig
{
    std::vector<int> feature_weight_indices;
    std::vector<int> conv_channels;
    std::vector<int> block_depths;
    std::vector<int> classifier_weight_indices;
};

nvinfer1::IActivationLayer *addConvRelu(nvinfer1::INetworkDefinition *network, nvinfer1::ITensor &input,
                                        const WeightsMap &weights_map, int layer_index, int out_channels)
{
    using namespace nvinfer1;

    const auto         prefix = "features." + std::to_string(layer_index);
    IConvolutionLayer *conv   = network->addConvolutionNd(
        input, out_channels, DimsHW{3, 3}, weights_map.at(prefix + ".weight"), weights_map.at(prefix + ".bias"));
    conv->setPaddingNd(DimsHW{1, 1});

    return network->addActivation(*conv->getOutput(0), ActivationType::kRELU);
}

nvinfer1::ITensor *addMaxPool(nvinfer1::INetworkDefinition *network, nvinfer1::ITensor &input)
{
    using namespace nvinfer1;

    IPoolingLayer *pool = network->addPoolingNd(input, PoolingType::kMAX, DimsHW{2, 2});
    pool->setStrideNd(DimsHW{2, 2});
    return pool->getOutput(0);
}

void buildVGG(const priv::IModelImpl &impl, nvinfer1::INetworkDefinition *network, const WeightsMap &weights_map,
              const VGGConfig &config, bool feature_only = false)
{
    using namespace nvinfer1;

    ITensor                         *tensor = impl.addInputTensor(network);
    priv::IModelImpl::NamedTensorMap named_tensors{
        {"input", tensor}
    };

    int feature_index = 0;
    int block_index   = 1;
    for (int block_depth : config.block_depths)
    {
        for (int i = 0; i < block_depth; ++i)
        {
            IActivationLayer *relu
                = addConvRelu(network, *tensor, weights_map, config.feature_weight_indices[feature_index],
                              config.conv_channels[feature_index]);
            tensor = relu->getOutput(0);
            ++feature_index;
        }
        tensor                                                 = addMaxPool(network, *tensor);
        named_tensors["block" + std::to_string(block_index++)] = tensor;
        if (feature_only && impl.tryMarkFeatureOutputTensors(network, named_tensors))
        {
            return;
        }
    }

    IResizeLayer *adaptive_pool = network->addResize(*tensor);
    adaptive_pool->setOutputDimensions(Dims4{1, 512, 7, 7});
    named_tensors["avgpool"] = adaptive_pool->getOutput(0);
    if (feature_only && impl.tryMarkFeatureOutputTensors(network, named_tensors))
    {
        return;
    }

    ITensor *flatten         = flattenPreserveBatch(network, *adaptive_pool->getOutput(0));
    named_tensors["flatten"] = flatten;
    if (feature_only && impl.tryMarkFeatureOutputTensors(network, named_tensors))
    {
        return;
    }

    constexpr int fc1_in_features = 512 * 7 * 7;

    auto prefix = [&](size_t i) { return "classifier." + std::to_string(config.classifier_weight_indices[i]); };
    auto *fc1 = addLinear2D(network, weights_map, *flatten, prefix(0), fc1_in_features, 4096);
    IActivationLayer *fc1_2 = network->addActivation(*fc1, ActivationType::kRELU);
    named_tensors["fc1"]     = fc1_2->getOutput(0);
    if (feature_only && impl.tryMarkFeatureOutputTensors(network, named_tensors))
    {
        return;
    }

    auto *fc2 = addLinear2D(network, weights_map, *fc1_2->getOutput(0), prefix(1), 4096, 4096);
    IActivationLayer *fc2_2 = network->addActivation(*fc2, ActivationType::kRELU);
    named_tensors["fc2"]     = fc2_2->getOutput(0);
    if (feature_only && impl.tryMarkFeatureOutputTensors(network, named_tensors))
    {
        return;
    }

    auto *logits = addLinear2D(network, weights_map, *fc2_2->getOutput(0), prefix(2), 4096,
                               impl.modelConfig().numClasses());
    named_tensors["logits"] = logits;
    if (feature_only)
    {
        impl.markFeatureOutputTensors(network, named_tensors);
        return;
    }

    impl.markOutputTensors(network, {logits});
}

} // namespace

void VGG11::buildNetwork(nvinfer1::INetworkDefinition *network, const WeightsMap &weights_map)
{
    buildVGG(*this, network, weights_map,
             {
                 {0, 3, 6, 8, 11, 13, 16, 18},
                 {64, 128, 256, 256, 512, 512, 512, 512},
                 {1, 1, 2, 2, 2},
                 {0, 3, 6}
    },
             isBuildingFeatureEngine());
}

void VGG13::buildNetwork(nvinfer1::INetworkDefinition *network, const WeightsMap &weights_map)
{
    buildVGG(*this, network, weights_map,
             {
                 {0, 2, 5, 7, 10, 12, 15, 17, 20, 22},
                 {64, 64, 128, 128, 256, 256, 512, 512, 512, 512},
                 {2, 2, 2, 2, 2},
                 {0, 3, 6}
    },
             isBuildingFeatureEngine());
}

void VGG16::buildNetwork(nvinfer1::INetworkDefinition *network, const WeightsMap &weights_map)
{
    buildVGG(*this, network, weights_map,
             {
                 {0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28},
                 {64, 64, 128, 128, 256, 256, 256, 512, 512, 512, 512, 512, 512},
                 {2, 2, 3, 3, 3},
                 {0, 3, 6}
    },
             isBuildingFeatureEngine());
}

void VGG19::buildNetwork(nvinfer1::INetworkDefinition *network, const WeightsMap &weights_map)
{
    buildVGG(*this, network, weights_map,
             {
                 {0, 2, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 28, 30, 32, 34},
                 {64, 64, 128, 128, 256, 256, 256, 256, 512, 512, 512, 512, 512, 512, 512, 512},
                 {2, 2, 4, 4, 4},
                 {0, 3, 6}
    },
             isBuildingFeatureEngine());
}

} // namespace irt::model

INFERRT_REGISTER_MODEL(VGG11)
INFERRT_REGISTER_MODEL(VGG13)
INFERRT_REGISTER_MODEL(VGG16)
INFERRT_REGISTER_MODEL(VGG19)
