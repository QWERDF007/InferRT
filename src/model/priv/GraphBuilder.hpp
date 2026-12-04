#pragma once
#include "OnnxGraph.hpp"
#include "TRTUtils.hpp"

#include <deque>
#include <unordered_map>

namespace irt::model::priv {
struct GraphTensor
{
    std::string        id;
    OnnxDims           dims;
    nvinfer1::ITensor *native{};
    OnnxType           type{OnnxType::Float};
};

using GraphNames = std::unordered_map<std::string, GraphTensor>;
enum class Binary
{
    Add,
    Mul,
    Sub,
    Div
};
enum class Unary
{
    Erf,
    Neg,
    Sigmoid,
    Sin,
    Cos,
    Relu,
    Exp
};

// One build owns its temporary weights until serialization (including TensorRT engine compilation).
class GraphBuilder
{
public:
    explicit GraphBuilder(std::string name, nvinfer1::INetworkDefinition *trt = nullptr)
        : graph_(std::move(name))
        , trt_(trt)
    {
    }

    GraphTensor       input(std::string name, OnnxDims dims);
    void              output(const GraphTensor &, const std::string &name);
    GraphTensor       constant(OnnxDims dims, nvinfer1::Weights w);
    nvinfer1::Weights own(std::vector<float> xs);
    GraphTensor       scalar(int rank, float x);
    GraphTensor       binary(Binary op, const GraphTensor &a, const GraphTensor &b);
    GraphTensor       unary(Unary op, const GraphTensor &x);
    GraphTensor       reshape(const GraphTensor &, OnnxDims shape);
    GraphTensor       transpose(const GraphTensor &, OnnxDims perm);
    GraphTensor       slice(const GraphTensor &, int axis, int64_t begin, int64_t count);
    GraphTensor       concat(std::vector<GraphTensor> tensors, int axis);
    GraphTensor       expandBatch(const GraphTensor &, const GraphTensor &like);
    GraphTensor       matmul(const GraphTensor &, const GraphTensor &, bool transpose_b = false);
    GraphTensor       linear(const GraphTensor &, nvinfer1::Weights w, nvinfer1::Weights bias, int out);
    GraphTensor       norm(const GraphTensor &, nvinfer1::Weights scale, nvinfer1::Weights bias, float eps);
    GraphTensor       softmax(const GraphTensor &, int axis);
    GraphTensor       conv(const GraphTensor &, nvinfer1::Weights w, nvinfer1::Weights b, int out, int k, int stride,
                           int padding = 0, int groups = 1);
    GraphTensor deconv(const GraphTensor &, nvinfer1::Weights, nvinfer1::Weights, int out, int kernel, int stride);
    GraphTensor reduce(const GraphTensor &, int axis, bool maximum);
    GraphTensor topIndices(const GraphTensor &, int k);
    GraphTensor gatherSequence(const GraphTensor &, const GraphTensor &indices);
    GraphTensor gridSample(const GraphTensor &, const GraphTensor &grid);
    GraphTensor resize(const GraphTensor &, int h, int w);
    GraphTensor gelu(const GraphTensor &);

    [[nodiscard]] std::string serialize() const
    {
        return graph_.serialize();
    }

private:
    GraphTensor node(std::string op, std::vector<std::string> args, OnnxDims shape, std::vector<OnnxAttr> attrs = {});
    GraphTensor integers(OnnxDims xs);
    GraphTensor leadingSize(const GraphTensor &x);
    GraphTensor shapeLike(const GraphTensor &x, OnnxDims tail);
    OnnxGraph   graph_;
    nvinfer1::INetworkDefinition                *trt_;
    size_t                                       counter_ = 0;
    std::deque<std::vector<float>>               floats_;
    std::deque<OnnxDims>                         ints_;
    std::unordered_map<std::string, GraphTensor> batches_;
};
} // namespace irt::model::priv
