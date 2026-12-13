#include "GraphBuilder.hpp"

#include "Layers.hpp"

#include <inferrt/core/Exception.hpp>

#include <algorithm>
#include <numeric>

namespace irt::model::priv {
using namespace nvinfer1;

namespace {
GraphTensor outputOf(ILayer *layer, OnnxDims dims)
{
    if (!layer)
        throw irt::Exception(Status::ERROR_INTERNAL, "TensorRT rejected a graph operation");
    return {layer->getOutput(0)->getName(), std::move(dims), layer->getOutput(0)};
}
} // namespace

GraphTensor GraphBuilder::node(std::string op, std::vector<std::string> args, OnnxDims shape,
                               std::vector<OnnxAttr> attrs)
{
    auto id = "v" + std::to_string(counter_++);
    graph_.nodes.push_back({std::move(op), std::move(args), {id}, std::move(attrs)});
    return {std::move(id), std::move(shape)};
}

GraphTensor GraphBuilder::input(std::string name, OnnxDims shape)
{
    if (trt_)
    {
        auto *t = trt_->addInput(name.c_str(), DataType::kFLOAT, makeDimsFromValues(shape));
        return {name, shape, t};
    }
    graph_.inputs.push_back({name, OnnxType::Float, shape});
    return {name, shape};
}

void GraphBuilder::output(const GraphTensor &x, const std::string &name)
{
    if (trt_)
    {
        auto *t = trt_->addIdentity(*x.native)->getOutput(0);
        t->setName(name.c_str());
        trt_->markOutput(*t);
    }
    else
    {
        graph_.nodes.push_back({"Identity", {x.id}, {name}, {}});
        graph_.outputs.push_back({name, x.type, x.dims});
    }
}

Weights GraphBuilder::own(std::vector<float> xs)
{
    auto &b = floats_.emplace_back(std::move(xs));
    return {DataType::kFLOAT, b.data(), int64_t(b.size())};
}

GraphTensor GraphBuilder::constant(OnnxDims shape, Weights w)
{
    if (trt_)
        return outputOf(trt_->addConstant(makeDimsFromValues(shape), w), shape);
    const auto id  = "c" + std::to_string(counter_++);
    bool       i64 = w.type == DataType::kINT64;
    graph_.initializers.push_back({
        {id, i64 ? OnnxType::Int64 : OnnxType::Float, shape},
        {static_cast<const char *>(w.values), size_t(w.count) * (i64 ? 8 : 4)}
    });
    return {id, shape};
}

GraphTensor GraphBuilder::integers(OnnxDims xs)
{
    auto &b = ints_.emplace_back(std::move(xs));
    return constant({int64_t(b.size())}, {DataType::kINT64, b.data(), int64_t(b.size())});
}

GraphTensor GraphBuilder::scalar(int rank, float x)
{
    return constant(OnnxDims(rank, 1), own({x}));
}

GraphTensor GraphBuilder::binary(Binary op, const GraphTensor &a, const GraphTensor &b)
{
    const char *names[] = {"Add", "Mul", "Sub", "Div"};
    using E             = ElementWiseOperation;
    const E native[]    = {E::kSUM, E::kPROD, E::kSUB, E::kDIV};
    auto    shape       = a.dims;
    for (size_t i = 0; i < b.dims.size(); ++i)
    {
        auto &d = shape.at(shape.size() - 1 - i);
        if (d == 1)
            d = b.dims[b.dims.size() - 1 - i];
    }
    if (trt_)
        return outputOf(trt_->addElementWise(*a.native, *b.native, native[int(op)]), shape);
    return node(names[int(op)], {a.id, b.id}, shape);
}

GraphTensor GraphBuilder::unary(Unary op, const GraphTensor &x)
{
    const char *names[] = {"Erf", "Neg", "Sigmoid", "Sin", "Cos", "Relu", "Exp"};
    using U             = UnaryOperation;
    if (trt_)
    {
        if (op == Unary::Sigmoid || op == Unary::Relu)
            return outputOf(
                trt_->addActivation(*x.native, op == Unary::Relu ? ActivationType::kRELU : ActivationType::kSIGMOID),
                x.dims);
        const U ops[] = {U::kERF, U::kNEG, U::kERF, U::kSIN, U::kCOS, U::kERF, U::kEXP};
        return outputOf(trt_->addUnary(*x.native, ops[int(op)]), x.dims);
    }
    return node(names[int(op)], {x.id}, x.dims);
}

GraphTensor GraphBuilder::reshape(const GraphTensor &x, OnnxDims shape)
{
    const auto target = shape;
    for (size_t i = 0; i < shape.size(); ++i)
        if (!shape[i])
            shape[i] = x.dims.at(i);
    if (auto it = std::find(shape.begin(), shape.end(), -1);
        it != shape.end() && std::all_of(x.dims.begin(), x.dims.end(), [](int64_t v) { return v > 0; }))
    {
        auto total = std::accumulate(x.dims.begin(), x.dims.end(), int64_t{1}, std::multiplies<>());
        *it        = 1;
        auto fixed = std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<>());
        *it        = total / fixed;
    }
    if (trt_)
    {
        auto *s = trt_->addShuffle(*x.native);
        s->setReshapeDimensions(makeDimsFromValues(target));
        return outputOf(s, shape);
    }
    return node("Reshape", {x.id, integers(target).id}, shape);
}

GraphTensor GraphBuilder::transpose(const GraphTensor &x, OnnxDims order)
{
    OnnxDims    shape;
    Permutation p{};
    for (auto i : order)
    {
        p.order[shape.size()] = int(i);
        shape.push_back(x.dims.at(i));
    }
    if (trt_)
    {
        auto *s = trt_->addShuffle(*x.native);
        s->setFirstTranspose(p);
        return outputOf(s, shape);
    }
    return node("Transpose",
                {
                    x.id
    },
                shape, {{"perm", order}});
}

GraphTensor GraphBuilder::leadingSize(const GraphTensor &x)
{
    if (x.dims.at(0) > 0)
        return integers({x.dims[0]});
    if (auto it = batches_.find(x.id); it != batches_.end())
        return it->second;
    GraphTensor result;
    if (trt_)
    {
        auto *s = trt_->addShape(*x.native)->getOutput(0);
        result = outputOf(trt_->addSlice(*s, makeDimsFromValues({0}), makeDimsFromValues({1}), makeDimsFromValues({1})),
                          {1});
    }
    else
        result = node("Shape",
                      {
                          x.id
        },
                      {1}, {{"start", int64_t(0)}, {"end", int64_t(1)}});
    batches_.emplace(x.id, result);
    return result;
}

GraphTensor GraphBuilder::shapeLike(const GraphTensor &x, OnnxDims tail)
{
    return concat({leadingSize(x), integers(std::move(tail))}, 0);
}

GraphTensor GraphBuilder::slice(const GraphTensor &x, int axis, int64_t begin, int64_t count)
{
    auto shape     = x.dims;
    shape.at(axis) = count;
    if (trt_)
    {
        auto size = shape;
        if (size[0] < 0)
            size[0] = 1;
        OnnxDims start(shape.size(), 0), stride(shape.size(), 1);
        start[axis] = begin;
        auto *s     = trt_->addSlice(*x.native, makeDimsFromValues(start), makeDimsFromValues(size),
                                     makeDimsFromValues(stride));
        if (shape[0] < 0)
            s->setInput(2, *shapeLike(x, OnnxDims(shape.begin() + 1, shape.end())).native);
        return outputOf(s, shape);
    }
    return node("Slice", {x.id, integers({begin}).id, integers({begin + count}).id, integers({axis}).id}, shape);
}

GraphTensor GraphBuilder::concat(std::vector<GraphTensor> xs, int axis)
{
    OnnxDims shape = xs.at(0).dims;
    shape[axis]    = 0;
    std::vector<std::string> ids;
    std::vector<ITensor *>   ts;
    for (auto &x : xs)
    {
        shape[axis] += x.dims[axis];
        ids.push_back(x.id);
        ts.push_back(x.native);
    }
    if (trt_)
    {
        auto *s = trt_->addConcatenation(ts.data(), int(ts.size()));
        s->setAxis(axis);
        return outputOf(s, shape);
    }
    return node("Concat", std::move(ids), shape,
                {
                    {"axis", int64_t(axis)}
    });
}

GraphTensor GraphBuilder::expandBatch(const GraphTensor &x, const GraphTensor &like)
{
    if (like.dims[0] == 1)
        return x;
    auto shape  = x.dims;
    shape[0]    = like.dims[0];
    auto target = shapeLike(like, {shape.begin() + 1, shape.end()});
    if (trt_)
    {
        OnnxDims start(shape.size(), 0), stride(shape.size(), 1);
        stride[0] = 0;
        auto *s   = trt_->addSlice(*x.native, makeDimsFromValues(start), makeDimsFromValues(x.dims),
                                   makeDimsFromValues(stride));
        s->setInput(2, *target.native);
        return outputOf(s, shape);
    }
    return node("Expand", {x.id, target.id}, shape);
}

GraphTensor GraphBuilder::matmul(const GraphTensor &a, const GraphTensor &b, bool tb)
{
    auto shape   = a.dims;
    shape.back() = b.dims[b.dims.size() - (tb ? 2 : 1)];
    if (trt_)
        return outputOf(trt_->addMatrixMultiply(*a.native, MatrixOperation::kNONE, *b.native,
                                                tb ? MatrixOperation::kTRANSPOSE : MatrixOperation::kNONE),
                        shape);
    auto rhs = b.id;
    if (tb)
    {
        OnnxDims p(b.dims.size());
        std::iota(p.begin(), p.end(), 0);
        std::iter_swap(p.end() - 2, p.end() - 1);
        rhs = transpose(b, p).id;
    }
    return node("MatMul", {a.id, rhs}, shape);
}

GraphTensor GraphBuilder::linear(const GraphTensor &a, Weights w, Weights bias, int out)
{
    auto        in = a.dims.back();
    GraphTensor y;
    if (trt_)
    {
        OnnxDims d(a.dims.size(), 1);
        d[d.size() - 2] = out;
        d.back()        = in;
        y               = matmul(a, constant(d, w), true);
    }
    else
    {
        auto wt                                     = constant({in, out}, w);
        graph_.initializers.back().transpose_matrix = true;
        y                                           = matmul(a, wt);
    }
    if (bias.count)
    {
        OnnxDims d(a.dims.size(), 1);
        d.back() = out;
        y        = binary(Binary::Add, y, constant(d, bias));
    }
    return y;
}

GraphTensor GraphBuilder::norm(const GraphTensor &x, Weights scale, Weights bias, float eps)
{
    auto     n = x.dims.back();
    OnnxDims d(trt_ ? x.dims.size() : 1, 1);
    d.back() = n;
    auto w = constant(d, scale), b = constant(d, bias);
    if (trt_)
    {
        auto axes = 1U << unsigned(x.dims.size() - 1);
#if TRT_VERSION >= 11500
        auto *s = trt_->addNormalizationV2(*x.native, *w.native, *b.native, axes);
#else
        auto *s = trt_->addNormalization(*x.native, *w.native, *b.native, axes);
#endif
        s->setEpsilon(eps);
        return outputOf(s, x.dims);
    }
    return node("LayerNormalization",
                {
                    x.id, w.id, b.id
    },
                x.dims, {{"axis", int64_t(-1)}, {"epsilon", eps}});
}

GraphTensor GraphBuilder::softmax(const GraphTensor &x, int axis)
{
    if (trt_)
    {
        auto *s = trt_->addSoftMax(*x.native);
        s->setAxes(1U << unsigned(axis));
#if NV_TENSORRT_MAJOR < 11
        if (!trt_->getFlag(NetworkDefinitionCreationFlag::kSTRONGLY_TYPED))
            s->setPrecision(DataType::kFLOAT);
#endif
        return outputOf(s, x.dims);
    }
    return node("Softmax",
                {
                    x.id
    },
                x.dims, {{"axis", int64_t(axis)}});
}

GraphTensor GraphBuilder::conv(const GraphTensor &x, Weights w, Weights b, int out, int k, int stride, int padding,
                               int groups)
{
    auto shape = x.dims;
    shape[1]   = out;
    for (int i : {2, 3}) shape[i] = (shape[i] + 2 * padding - k) / stride + 1;
    if (trt_)
    {
        auto *s = trt_->addConvolutionNd(*x.native, out, DimsHW{k, k}, w, b);
        s->setStrideNd(DimsHW{stride, stride});
        s->setPaddingNd(DimsHW{padding, padding});
        s->setNbGroups(groups);
        return outputOf(s, shape);
    }
    std::vector<std::string> args{x.id, constant({out, x.dims[1] / groups, k, k}, w).id};
    if (b.count)
        args.push_back(constant({out}, b).id);
    return node("Conv", args, shape,
                {
                    {"strides", OnnxDims{stride, stride}},
                    {"pads", OnnxDims(4, padding)},
                    {"group", int64_t(groups)}
    });
}

GraphTensor GraphBuilder::deconv(const GraphTensor &x, Weights w, Weights bias, int out, int k, int stride)
{
    auto shape = x.dims;
    shape[1]   = out;
    for (int i : {2, 3}) shape[i] = (shape[i] - 1) * stride + k;
    if (trt_)
    {
        auto *l = trt_->addDeconvolutionNd(*x.native, out, DimsHW{k, k}, w, bias);
        l->setStrideNd(DimsHW{stride, stride});
        return outputOf(l, shape);
    }
    return node("ConvTranspose",
                {
                    x.id, constant({x.dims[1], out, k, k},
                     w).id, constant({out},
                     bias).id
    },
                shape, {{"strides", OnnxDims{stride, stride}}});
}

GraphTensor GraphBuilder::gelu(const GraphTensor &x)
{
    auto rank = int(x.dims.size());
    auto erf  = unary(Unary::Erf, binary(Binary::Mul, x, scalar(rank, .7071067811865475f)));
    return binary(Binary::Mul, binary(Binary::Mul, x, scalar(rank, .5f)), binary(Binary::Add, erf, scalar(rank, 1.f)));
}

GraphTensor GraphBuilder::reduce(const GraphTensor &x, int axis, bool maximum)
{
    auto shape = x.dims;
    shape.erase(shape.begin() + axis);
    if (trt_)
        return outputOf(
            trt_->addReduce(*x.native, maximum ? ReduceOperation::kMAX : ReduceOperation::kSUM, 1U << axis, false),
            shape);
    if (maximum)
        return node("ReduceMax",
                    {
                        x.id
        },
                    shape, {{"axes", OnnxDims{axis}}, {"keepdims", int64_t(0)}});
    return node("ReduceSum",
                {
                    x.id, integers({axis}
                     ).id
    },
                shape, {{"keepdims", int64_t(0)}});
}

GraphTensor GraphBuilder::topIndices(const GraphTensor &x, int k)
{
    auto shape = x.dims;
    shape[1]   = k;
    if (trt_)
    {
#if TRT_VERSION >= 10140
        auto *l = trt_->addTopK(*x.native, TopKOperation::kMAX, k, 2, DataType::kINT32);
#else
        auto *l = trt_->addTopK(*x.native, TopKOperation::kMAX, k, 2);
#endif
        auto *t = l->getOutput(1);
        return {t->getName(), shape, t, OnnxType::Int32};
    }
    auto values = node("TopK",
                       {
                           x.id, integers({k}
                            ).id
    },
                       shape, {{"axis", int64_t(1)}});
    auto ids    = values.id + "_indices";
    graph_.nodes.back().outputs.push_back(ids);
    auto result = node("Cast",
                       {
                           ids
    },
                       shape, {{"to", int64_t(OnnxType::Int32)}});
    result.type = OnnxType::Int32;
    return result;
}

GraphTensor GraphBuilder::gatherSequence(const GraphTensor &x, const GraphTensor &ix)
{
    OnnxDims shape{ix.dims[0], ix.dims[1], x.dims[2]};
    if (trt_)
    {
        auto *l = trt_->addGather(*x.native, *ix.native, 1);
        l->setNbElementWiseDims(1);
        return outputOf(l, shape);
    }
    auto ids = node("Unsqueeze", {ix.id, integers({2}).id}, {shape[0], shape[1], 1});
    if (shape[2] != 1)
        ids = node("Expand", {ids.id, shapeLike(x, {shape[1], shape[2]}).id}, shape);
    return node("GatherElements",
                {
                    x.id, ids.id
    },
                shape, {{"axis", int64_t(1)}});
}

GraphTensor GraphBuilder::gridSample(const GraphTensor &x, const GraphTensor &grid)
{
    OnnxDims shape{x.dims[0], x.dims[1], grid.dims[1], grid.dims[2]};
    if (trt_)
    {
        auto *l = trt_->addGridSample(*x.native, *grid.native);
        l->setInterpolationMode(InterpolationMode::kLINEAR);
        l->setAlignCorners(false);
        l->setSampleMode(SampleMode::kFILL);
        return outputOf(l, shape);
    }
    return node(
        "GridSample",
        {
            x.id, grid.id
    },
        shape,
        {{"align_corners", int64_t(0)}, {"mode", std::string("bilinear")}, {"padding_mode", std::string("zeros")}});
}

GraphTensor GraphBuilder::resize(const GraphTensor &x, int h, int w)
{
    OnnxDims shape{x.dims[0], x.dims[1], h, w};
    auto     target = shape[0] > 0 ? integers(shape) : shapeLike(x, {shape[1], h, w});
    if (trt_)
    {
        auto *l = trt_->addResize(*x.native);
        l->setResizeMode(InterpolationMode::kLINEAR);
        l->setCoordinateTransformation(ResizeCoordinateTransformation::kHALF_PIXEL);
        l->setInput(1, *target.native);
        return outputOf(l, shape);
    }
    return node("Resize",
                {
                    x.id, "", "", target.id
    },
                shape,
                {{"coordinate_transformation_mode", std::string("half_pixel")}, {"mode", std::string("linear")}});
}
} // namespace irt::model::priv
