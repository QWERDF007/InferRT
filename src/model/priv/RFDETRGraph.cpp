#include "GraphBuilder.hpp"
#include "RFDETR.hpp"
#include "Weights.hpp"

#include <algorithm>
#include <cmath>

namespace irt::model {
namespace {
using priv::Binary;
using priv::Unary;
using T = priv::GraphTensor;
using priv::OnnxDims;
constexpr int   kRFDETREncoderLayers    = 12;
constexpr int   kRFDETRProjectorBlocks  = 3;
constexpr int   kRFDETRMaskDownsample   = 4;
constexpr float kLayerNormEps           = 1.0e-6F;
constexpr float kProposalBaseBoxScale   = 0.05F;
constexpr float kRFDETRSinePositionTemp = 10000.0F;
constexpr float kRFDETRTwoPi            = 6.28318530717958647692F;
// TensorRT TopK does not define a stable order for equal values.  Keep this
// perturbation below the scale of normal score changes while making the
// proposal index an explicit, deterministic secondary key.
constexpr float kRFDETRTopKTieBreakStep = 0x1.0p-21F;

struct RFDETRGeometry
{
    int batch{1};        ///< 构建时配置的 opt batch；动态 batch 时 TensorRT 图内用 -1。
    int channels{3};     ///< 输入通道数。
    int height{0};       ///< 输入高度。
    int width{0};        ///< 输入宽度。
    int patch_grid_h{0}; ///< DINO patch 网格高。
    int patch_grid_w{0}; ///< DINO patch 网格宽。
    int patches{0};      ///< patch token 数。
};

RFDETRGeometry resolveGeometry(const RFDETRSpec &spec, const IModelConfig &config)
{
    if (config.inputShapes().size() != 1)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "RF-DETR expects exactly one input tensor");
    }
    if (!config.featureOnly() && config.outputTensorNames().size() != (spec.segmentation ? 3U : 2U))
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "%s expects %zu output tensor names", spec.display_name,
                             spec.segmentation ? 3U : 2U);
    }

    const auto    &shape = config.inputShape();
    RFDETRGeometry geometry{};
    geometry.batch    = static_cast<int>(shape[0]);
    geometry.channels = static_cast<int>(shape[1]);
    geometry.height   = static_cast<int>(shape[2]);
    geometry.width    = static_cast<int>(shape[3]);

    const int divisor = spec.patch_size * spec.num_windows;
    if (geometry.channels != 3)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "RF-DETR requires RGB input, got C=%d", geometry.channels);
    }
    if (geometry.height <= 0 || geometry.width <= 0 || geometry.height % divisor != 0 || geometry.width % divisor != 0)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                             "RF-DETR input H/W must be divisible by patch_size*num_windows=%d, got H=%d W=%d", divisor,
                             geometry.height, geometry.width);
    }
    if (spec.encoder_dim % spec.encoder_heads != 0 || spec.hidden_dim % spec.self_attention_heads != 0
        || spec.hidden_dim % spec.cross_attention_heads != 0)
    {
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "RF-DETR attention dimensions are inconsistent");
    }

    geometry.patch_grid_h = geometry.height / spec.patch_size;
    geometry.patch_grid_w = geometry.width / spec.patch_size;
    geometry.patches      = geometry.patch_grid_h * geometry.patch_grid_w;
    return geometry;
}

std::vector<float> makeSinePositionTable(int channels, int height, int width)
{
    const int          num_pos_feats = channels / 2;
    std::vector<float> table(irt::checkedSizeProduct(
        {static_cast<size_t>(channels), static_cast<size_t>(height), static_cast<size_t>(width)},
        "RF-DETR sine position table"));
    std::vector<float> dim_t(static_cast<size_t>(num_pos_feats));
    for (int i = 0; i < num_pos_feats; ++i)
    {
        dim_t[static_cast<size_t>(i)] = std::pow(kRFDETRSinePositionTemp, 2.0F * std::floor(i / 2.0F) / num_pos_feats);
    }

    for (int y = 0; y < height; ++y)
    {
        const float y_embed = (static_cast<float>(y) + 1.0F) / static_cast<float>(height) * kRFDETRTwoPi;
        for (int x = 0; x < width; ++x)
        {
            const float x_embed = (static_cast<float>(x) + 1.0F) / static_cast<float>(width) * kRFDETRTwoPi;
            const int   spatial = y * width + x;
            for (int i = 0; i < num_pos_feats; ++i)
            {
                const bool  even                                         = (i % 2) == 0;
                const float py                                           = y_embed / dim_t[static_cast<size_t>(i)];
                const float px                                           = x_embed / dim_t[static_cast<size_t>(i)];
                table[static_cast<size_t>(i) * height * width + spatial] = even ? std::sin(py) : std::cos(py);
                table[static_cast<size_t>(num_pos_feats + i) * height * width + spatial]
                    = even ? std::sin(px) : std::cos(px);
            }
        }
    }
    return table;
}

class RFGraph
{
public:
    RFGraph(priv::GraphBuilder &builder, const WeightsMap &weights, const RFDETRSpec &spec, const IModelConfig &cfg)
        : g(builder)
        , weights(weights)
        , s(spec)
        , c(cfg)
        , geo(resolveGeometry(s, c))
        , d(s.hidden_dim)
        , q(s.num_queries)
    {
    }

    void build();

private:
    priv::GraphBuilder &g;
    const WeightsMap   &weights;
    const RFDETRSpec   &s;
    const IModelConfig &c;
    RFDETRGeometry      geo;
    int                 d, q;
    priv::GraphNames    features;
    std::vector<T>      levels;

    nvinfer1::Weights w(const std::string &key, int64_t count = -1) const
    {
        return requireWeight(weights, key, "RF-DETR", count);
    }

    T add(T x, T y)
    {
        return g.binary(Binary::Add, x, y);
    }

    T mul(T x, T y)
    {
        return g.binary(Binary::Mul, x, y);
    }

    T scale(T x, float factor)
    {
        return mul(x, g.scalar(int(x.dims.size()), factor));
    }

    T linear(T x, const std::string &key, int out)
    {
        return g.linear(x, w(key + ".weight", x.dims.back() * out), w(key + ".bias", out), out);
    }

    T norm(T x, const std::string &key)
    {
        return g.norm(x, w(key + ".weight", x.dims.back()), w(key + ".bias", x.dims.back()), kLayerNormEps);
    }

    T norm2d(T x, const std::string &key)
    {
        return g.transpose(norm(g.transpose(x, {0, 2, 3, 1}), key), {0, 3, 1, 2});
    }

    T conv(T x, const std::string &key, int out, int k, int stride, int pad, int groups = 1, bool bias = false)
    {
        return g.conv(x, w(key + ".weight", out * x.dims[1] / groups * k * k),
                      bias ? w(key + ".bias", out) : emptyWeights(), out, k, stride, pad, groups);
    }

    T convX(T x, const std::string &key, int out, int k, int stride = 1, bool relu = false)
    {
        auto y = norm2d(conv(x, key + ".conv", out, k, stride, k / 2), key + ".bn");
        return relu ? g.unary(Unary::Relu, y) : mul(y, g.unary(Unary::Sigmoid, y));
    }

    T mlp(T x, const std::string &key, std::initializer_list<int> outs)
    {
        int i = 0;
        for (int out : outs)
        {
            x = linear(x, key + ".layers." + std::to_string(i++), out);
            if (size_t(i) < outs.size())
                x = g.unary(Unary::Relu, x);
        }
        return x;
    }

    T attention(T query, T key, T value, int heads)
    {
        auto len = query.dims[1], dim = query.dims[2], hd = dim / heads;
        auto split = [&](T t)
        {
            return g.transpose(g.reshape(t, {0, len, heads, hd}), {0, 2, 1, 3});
        };
        auto prob = g.softmax(scale(g.matmul(split(query), split(key), true), 1.f / std::sqrt(float(hd))), 3);
        return g.reshape(g.transpose(g.matmul(prob, split(value)), {0, 2, 1, 3}), {0, len, dim});
    }

    T bbox(T delta, T ref)
    {
        auto wh = g.slice(ref, 2, 2, 2);
        return g.concat({add(mul(g.slice(delta, 2, 0, 2), wh), g.slice(ref, 2, 0, 2)),
                         mul(g.unary(Unary::Exp, g.slice(delta, 2, 2, 2)), wh)},
                        2);
    }

    std::vector<T> backbone(T image);
    void           project(const std::vector<T> &maps);
    T              sine(T ref);
    T              deform(T query, T memory, T refs, const std::string &prefix);
    T              masks(T spatial, T query);
};

std::vector<T> RFGraph::backbone(T image)
{
    const int h = geo.patch_grid_h, wid = geo.patch_grid_w, n = geo.patches, e = s.encoder_dim, nw = s.num_windows,
              wh = h / nw, ww = wid / nw, win = wh * ww + 1;
    const std::string enc = "backbone.0.encoder.encoder", emb = enc + ".embeddings.";
    auto patch = conv(image, emb + "patch_embeddings.projection", e, s.patch_size, s.patch_size, 0, 1, true);
    auto x = features["patch_embed"] = g.transpose(g.reshape(patch, {0, e, n}), {0, 2, 1});
    auto table                       = g.constant({1, n + 1, e}, w(emb + "position_embeddings", int64_t(n + 1) * e));
    auto cls                         = add(g.constant({1, 1, e}, w(emb + "cls_token", e)), g.slice(table, 1, 0, 1));
    x                                = add(x, g.slice(table, 1, 1, n));
    if (nw > 1)
        x = g.reshape(g.transpose(g.reshape(x, {0, nw, wh, nw, ww, e}), {0, 1, 3, 2, 4, 5}), {-1, wh * ww, e});
    x = features["tokens"] = g.concat({g.expandBatch(cls, x), x}, 1);
    std::vector<T> maps;
    auto           selected = [&](int i)
    {
        return std::find(s.out_feature_indexes.begin(), s.out_feature_indexes.end(), i) != s.out_feature_indexes.end();
    };
    for (int i = 0; i < kRFDETREncoderLayers; ++i)
    {
        auto pre  = enc + ".encoder.layer." + std::to_string(i);
        bool full = nw > 1 && selected(i);
        auto y    = norm(full ? g.reshape(x, {-1, nw * nw * win, e}) : x, pre + ".norm1");
        auto att  = pre + ".attention.attention.";
        y = linear(attention(linear(y, att + "query", e), linear(y, att + "key", e), linear(y, att + "value", e),
                             s.encoder_heads),
                   pre + ".attention.output.dense", e);
        if (full)
            y = g.reshape(y, {-1, win, e});
        x = add(x, mul(y, g.constant({1, 1, e}, w(pre + ".layer_scale1.lambda1", e))));
        y = linear(g.gelu(linear(norm(x, pre + ".norm2"), pre + ".mlp.fc1", 4 * e)), pre + ".mlp.fc2", e);
        x = features["backbone.block" + std::to_string(i)]
            = add(x, mul(y, g.constant({1, 1, e}, w(pre + ".layer_scale2.lambda1", e))));
        if (selected(i + 1))
        {
            auto z = g.slice(x, 1, 1, win - 1);
            if (nw > 1)
                z = g.transpose(g.reshape(z, {-1, nw, nw, wh, ww, e}), {0, 1, 3, 2, 4, 5});
            auto map = g.transpose(norm(g.reshape(z, {-1, h, wid, e}), enc + ".layernorm"), {0, 3, 1, 2});
            features["backbone.feature" + std::to_string(maps.size())] = map;
            maps.push_back(map);
        }
    }
    return maps;
}

void RFGraph::project(const std::vector<T> &maps)
{
    for (size_t i = 0; i < s.projector_scales.size(); ++i)
    {
        auto           lvl = std::to_string(i);
        auto           key = "backbone.0.projector.stages." + lvl, base = key + ".0", feat = "projector.level" + lvl;
        std::vector<T> samples;
        for (size_t j = 0; j < maps.size(); ++j)
        {
            auto      x = maps[j];
            auto      p = "backbone.0.projector.stages_sampling." + lvl + "." + std::to_string(j);
            const int e = s.encoder_dim;
            if (s.projector_scales[i] == "P3")
            {
                x = g.deconv(x, w(p + ".0.weight", int64_t(e) * e / 2 * 4), w(p + ".0.bias", e / 2), e / 2, 2, 2);
                x = g.gelu(norm2d(x, p + ".1"));
                x = g.deconv(x, w(p + ".3.weight", int64_t(e / 2) * (e / 4) * 4), w(p + ".3.bias", e / 4), e / 4, 2, 2);
            }
            else if (s.projector_scales[i] == "P5")
                x = convX(x, p + ".0", e, 3, 2, true);
            else if (s.projector_scales[i] != "P4")
                throw Exception(Status::ERROR_NOT_IMPLEMENTED, "Unsupported projector scale");
            samples.push_back(x);
        }
        auto x = features[feat + ".cat"] = g.concat(samples, 1);
        auto f                           = feat + ".c2f";
        x = features[f + ".cv1"] = convX(x, base + ".cv1", d, 1);
        std::vector<T> branches{features[f + ".left"]  = g.slice(x, 1, 0, d / 2),
                                features[f + ".right"] = g.slice(x, 1, d / 2, d / 2)};
        for (int j = 0; j < kRFDETRProjectorBlocks; ++j)
        {
            auto p = base + ".m." + std::to_string(j);
            auto z = convX(convX(branches.back(), p + ".cv1", d / 2, 3), p + ".cv2", d / 2, 3);
            branches.push_back(z);
            features[f + ".m" + std::to_string(j)] = z;
        }
        x = features[f + ".cat"] = g.concat(branches, 1);
        x = features[f + ".cv2"] = convX(x, base + ".cv2", d, 1);
        levels.push_back(features[feat] = features[feat + ".norm"] = norm2d(x, key + ".1"));
    }
}

T RFGraph::sine(T ref)
{
    int                dim = d / 2;
    std::vector<float> freq(dim), even(dim), odd(dim);
    for (int i = 0; i < dim; ++i)
    {
        freq[i] = std::pow(kRFDETRSinePositionTemp, 2.f * float(i / 2) / dim);
        odd[i]  = float(i % 2);
        even[i] = 1 - odd[i];
    }
    auto constant = [&](std::vector<float> v)
    {
        return g.constant({1, 1, dim}, g.own(std::move(v)));
    };
    auto           den = constant(std::move(freq)), a = constant(std::move(even)), b = constant(std::move(odd));
    std::vector<T> parts;
    for (int i : {1, 0, 2, 3})
    {
        auto theta = g.binary(Binary::Div, scale(g.slice(ref, 2, i, 1), kRFDETRTwoPi), den);
        parts.push_back(add(mul(g.unary(Unary::Sin, theta), a), mul(g.unary(Unary::Cos, theta), b)));
    }
    return g.concat(parts, 2);
}

T RFGraph::deform(T query, T memory, T refs, const std::string &p)
{
    int  heads = s.cross_attention_heads, hd = d / heads, L = int(levels.size()), pts = s.deform_points;
    auto seq     = memory.dims[1];
    auto v       = g.reshape(g.transpose(linear(memory, p + ".value_proj", d), {0, 2, 1}), {0, heads, hd, seq});
    auto offsets = g.reshape(linear(query, p + ".sampling_offsets", heads * L * pts * 2), {0, q, heads, L, pts, 2});
    auto prob
        = g.softmax(g.reshape(linear(query, p + ".attention_weights", heads * L * pts), {0, q, heads, L * pts}), 3);
    auto xy = g.reshape(g.slice(refs, 2, 0, 2), {0, q, 1, 1, 2}),
         wh = g.reshape(g.slice(refs, 2, 2, 2), {0, q, 1, 1, 2});
    T   sum;
    int start = 0;
    for (int i = 0; i < L; ++i)
    {
        auto h = levels[i].dims[2], wid = levels[i].dims[3];
        auto map = g.reshape(g.slice(v, 3, start, h * wid), {-1, hd, h, wid});
        start += int(h * wid);
        auto ofs  = g.reshape(g.slice(offsets, 3, i, 1), {0, q, heads, pts, 2});
        auto loc  = add(mul(scale(ofs, .5f / pts), wh), xy);
        auto grid = g.reshape(g.transpose(g.binary(Binary::Sub, scale(loc, 2.f), g.scalar(5, 1.f)), {0, 2, 1, 3, 4}),
                              {-1, q, pts, 2});
        auto a    = g.reshape(g.transpose(g.slice(prob, 3, i * pts, pts), {0, 2, 1, 3}), {-1, 1, q, pts});
        auto part = g.reduce(mul(g.gridSample(map, grid), a), 3, false);
        sum       = i ? add(sum, part) : part;
    }
    auto merged = g.transpose(g.reshape(sum, {-1, heads, hd, q}), {0, 3, 1, 2});
    return linear(g.reshape(merged, {0, q, d}), p + ".output_proj", d);
}

T RFGraph::masks(T spatial, T query)
{
    int  h = geo.height / kRFDETRMaskDownsample, wid = geo.width / kRFDETRMaskDownsample;
    auto x = g.resize(spatial, h, wid);
    for (int i = 0; i < s.decoder_layers; ++i)
    {
        auto p = "segmentation_head.blocks." + std::to_string(i);
        auto y = g.transpose(conv(x, p + ".dwconv", d, 3, 1, 1, d, true), {0, 2, 3, 1});
        y      = g.gelu(linear(norm(y, p + ".norm"), p + ".pwconv1", d));
        x      = add(x, g.transpose(y, {0, 3, 1, 2}));
    }
    const std::string p = "segmentation_head.query_features_block";
    auto y    = linear(g.gelu(linear(norm(query, p + ".norm_in"), p + ".layers.0", 4 * d)), p + ".layers.2", d);
    auto proj = linear(add(query, y), "segmentation_head.query_features_proj", d);
    x         = conv(x, "segmentation_head.spatial_features_proj", d, 1, 1, 0, 1, true);
    return add(g.reshape(g.matmul(proj, g.reshape(x, {0, d, h * wid})), {0, q, h, wid}),
               g.constant({1, 1, 1, 1}, w("segmentation_head.bias", 1)));
}

void RFGraph::build()
{
    auto image = features["input"]
        = g.input(c.inputTensorNames().at(0), {c.dynamicBatch() ? -1 : geo.batch, 3, geo.height, geo.width});
    project(backbone(image));
    std::vector<T>     ms, positions;
    std::vector<float> vals;
    for (size_t i = 0; i < levels.size(); ++i)
    {
        auto x = levels[i];
        auto h = int(x.dims[2]), wid = int(x.dims[3]);
        auto flatten = [&](T z)
        {
            return g.transpose(g.reshape(z, {0, d, h * wid}), {0, 2, 1});
        };
        ms.push_back(flatten(x));
        if (c.featureOnly()
            && std::find(c.featureTensorNames().begin(), c.featureTensorNames().end(), "pos")
                   != c.featureTensorNames().end())
            positions.push_back(
                flatten(g.expandBatch(g.constant({1, d, h, wid}, g.own(makeSinePositionTable(d, h, wid))), x)));
        for (int y = 0; y < h; ++y)
            for (int col = 0; col < wid; ++col)
            {
                float size = std::ldexp(kProposalBaseBoxScale, int(i));
                vals.insert(vals.end(), {(col + .5f) / wid, (y + .5f) / h, size, size});
            }
    }
    auto memory = features["memory"] = g.concat(ms, 1);
    if (!positions.empty())
        features["pos"] = g.concat(positions, 1);
    auto n         = memory.dims[1];
    auto proposals = features["proposals"] = g.expandBatch(g.constant({1, n, 4}, g.own(std::move(vals))), memory);
    auto classes                           = c.numClasses() + 1;
    auto enc                               = features["enc.memory"]
        = norm(linear(memory, "transformer.enc_output.0", d), "transformer.enc_output_norm.0");
    auto               logits = features["enc.class"] = linear(enc, "transformer.enc_out_class_embed.0", classes);
    auto               delta = features["enc.delta"] = mlp(enc, "transformer.enc_out_bbox_embed.0", {d, d, 4});
    auto               boxes = features["enc.boxes"] = bbox(delta, proposals);
    auto               scores = features["enc.scores"] = g.reduce(logits, 2, true);
    std::vector<float> ties(n);
    for (int64_t i = 0; i < n; ++i) ties[i] = float(i) * kRFDETRTopKTieBreakStep;
    auto selection = features["enc.selection_scores"] = add(scores, g.constant({1, n}, g.own(std::move(ties))));
    auto ix = features["enc.topk.indices"] = g.topIndices(selection, q);
    features["enc.topk.values"]            = g.reshape(g.gatherSequence(g.reshape(scores, {0, n, 1}), ix), {0, q});
    auto    chosen = features["refpoints.enc"] = g.gatherSequence(boxes, ix);
    auto    queries = w("query_feat.weight"), refs = w("refpoint_embed.weight");
    int64_t qs = int64_t(q) * d, rs = int64_t(q) * 4;
    if (queries.count < qs || queries.count % qs || refs.count % rs || queries.count / qs != refs.count / rs)
        throw Exception(Status::ERROR_INVALID_ARGUMENT,
                        "RF-DETR query and reference point weights need matching whole groups");
    queries.count = qs;
    refs.count    = rs;
    auto x = features["query"] = g.expandBatch(g.constant({1, q, d}, queries), memory);
    auto base = features["refpoints.base"] = g.expandBatch(g.constant({1, q, 4}, refs), memory);
    auto ref = features["refpoints"] = bbox(base, chosen);
    T    position;
    for (int i = 0; i < s.decoder_layers; ++i)
    {
        if (!i || !s.lite_refpoint_refine)
            position = mlp(sine(ref), "transformer.decoder.ref_point_head", {d, d});
        auto p   = "transformer.decoder.layers." + std::to_string(i);
        auto att = p + ".self_attn.";
        auto pw = w(att + "in_proj_weight", int64_t(3) * d * d), pb = w(att + "in_proj_bias", 3 * d);
        auto partial = [](nvinfer1::Weights a, int i)
        {
            a.count /= 3;
            a.values = static_cast<const float *>(a.values) + i * a.count;
            return a;
        };
        auto qk   = add(x, position);
        auto proj = [&](T z, int i)
        {
            return g.linear(z, partial(pw, i), partial(pb, i), d);
        };
        x = norm(add(x, linear(attention(proj(qk, 0), proj(qk, 1), proj(x, 2), s.self_attention_heads),
                               att + "out_proj", d)),
                 p + ".norm1");
        x = norm(add(x, deform(add(x, position), memory, ref, p + ".cross_attn")), p + ".norm2");
        x = norm(add(x, linear(g.unary(Unary::Relu, linear(x, p + ".linear1", 8 * d)), p + ".linear2", d)),
                 p + ".norm3");
        if (!s.lite_refpoint_refine && i + 1 < s.decoder_layers)
            ref = bbox(mlp(x, "bbox_embed", {d, d, 4}), ref);
    }
    x = features["decoder"]       = norm(x, "transformer.decoder.norm");
    features["refpoints.decoder"] = ref;
    features["dets"]              = bbox(mlp(x, "bbox_embed", {d, d, 4}), ref);
    features["labels"]            = linear(x, "class_embed", classes);
    if (s.segmentation)
        features["masks"] = masks(levels.front(), x);
    const std::vector<std::string> primary = s.segmentation ? std::vector<std::string>{"dets", "labels", "masks"}
                                                            : std::vector<std::string>{"dets", "labels"};
    auto                          &keys    = c.featureOnly() ? c.featureTensorNames() : primary;
    for (size_t i = 0; i < keys.size(); ++i)
    {
        auto it = features.find(keys[i]);
        if (it == features.end())
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Unknown RF-DETR feature: %s", keys[i].c_str());
        g.output(it->second, c.outputTensorNames().at(i));
    }
}
} // namespace

void RFDETRModel::buildGraph(priv::GraphBuilder &graph, const WeightsMap &weights)
{
    RFGraph(graph, weights, spec_, modelConfig()).build();
}
} // namespace irt::model
