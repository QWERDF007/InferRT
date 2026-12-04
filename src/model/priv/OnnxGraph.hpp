#pragma once
#include <inferrt/model/Export.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace irt::model::priv {
enum class OnnxType : int
{
    Float = 1,
    Int32 = 6,
    Int64 = 7
};
using OnnxDims = std::vector<int64_t>;

struct OnnxValue
{
    std::string name;
    OnnxType    type;
    OnnxDims    shape;
};

struct OnnxInitializer : OnnxValue
{
    std::string_view bytes;                   // Borrowed until serialize(); the weight store owns the backing memory.
    bool             transpose_matrix{false}; // [out,in] checkpoint storage -> [in,out] MatMul initializer.
};

struct OnnxAttr
{
    std::string                                         name;
    std::variant<int64_t, float, std::string, OnnxDims> value;
};

struct OnnxNode
{
    std::string              op;
    std::vector<std::string> inputs, outputs;
    std::vector<OnnxAttr>    attributes;
};

struct OnnxGraph
{
    explicit OnnxGraph(std::string graphName)
        : name(std::move(graphName))
    {
    }

    std::string                     name;
    std::vector<OnnxValue>          inputs, outputs;
    std::vector<OnnxInitializer>    initializers;
    std::vector<OnnxNode>           nodes;
    [[nodiscard]] INFERRT_MODEL_API std::string serialize() const;
};
} // namespace irt::model::priv
