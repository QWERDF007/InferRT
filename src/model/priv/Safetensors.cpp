#include "Safetensors.hpp"
#include "WeightScalar.hpp"

#include <inferrt/core/Tensor.hpp>
#include <rapidjson/document.h>

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <string_view>
#include <tuple>

namespace irt::model::priv
{
namespace
{
[[noreturn]] void invalid(const char *detail)
{
    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Safetensors: %s", detail);
}

std::string_view text(const rapidjson::Value &value)
{
    return {value.GetString(), value.GetStringLength()};
}

void requireUniqueMembers(const rapidjson::Value &obj)
{
    std::set<std::string_view> names;
    if (!obj.IsObject())
        invalid("expected JSON object");
    for (auto &member : obj.GetObject())
        if (!names.insert(text(member.name)).second)
            invalid("duplicate JSON key");
}

struct TensorRange
{
    std::string name;
    WeightScalar type;
    uint64_t begin, end;
    size_t count;
};
} // namespace

LoadedWeights readSafetensors(std::istream &input, uint64_t file_size)
{
    std::array<char, 8> prefix{};
    if (!input.read(prefix.data(), prefix.size()))
        invalid("truncated header length");
    const uint64_t length = readBits(prefix.data(), prefix.size(), false);
    if (!length || length > 100'000'000 || length > file_size - prefix.size())
        invalid("invalid header length");
    std::string header(static_cast<size_t>(length), '\0');
    if (!input.read(header.data(), static_cast<std::streamsize>(length)) || header.front() != '{' ||
        header.find('\0') != std::string::npos)
        invalid("invalid JSON header");
    rapidjson::Document doc;
    doc.Parse<rapidjson::kParseValidateEncodingFlag | rapidjson::kParseIterativeFlag>(header.data(), header.size());
    if (doc.HasParseError())
        invalid("invalid UTF-8 or JSON header");
    requireUniqueMembers(doc);

    static const std::map<std::string_view, WeightScalar> types{
        {"F64", WeightScalar::F64},   {"F32", WeightScalar::F32}, {"F16", WeightScalar::F16},
        {"BF16", WeightScalar::BF16}, {"I64", WeightScalar::I64}, {"I32", WeightScalar::I32},
        {"I16", WeightScalar::I16},   {"I8", WeightScalar::I8},   {"U8", WeightScalar::U8},
        {"BOOL", WeightScalar::Bool}};
    const auto payload = file_size - prefix.size() - length;
    std::vector<TensorRange> ranges;
    for (auto &member : doc.GetObject())
    {
        std::string name(text(member.name));
        const auto &desc = member.value;
        requireUniqueMembers(desc);
        if (name == "__metadata__")
        {
            for (auto &kv : desc.GetObject())
                if (!kv.value.IsString())
                    invalid("metadata must contain string values");
            continue;
        }
        if (name.empty() || !desc.HasMember("dtype") || !desc["dtype"].IsString() || !desc.HasMember("shape") ||
            !desc["shape"].IsArray() || !desc.HasMember("data_offsets") || !desc["data_offsets"].IsArray() ||
            desc["data_offsets"].Size() != 2)
            invalid("invalid tensor descriptor");
        const auto dtype = text(desc["dtype"]);
        const auto it = types.find(dtype);
        if (it == types.end())
            throw Exception(Status::ERROR_NOT_IMPLEMENTED, "Safetensors: tensor '%s' has unsupported dtype '%s'",
                            name.c_str(), std::string(dtype).c_str());
        const auto &offsets = desc["data_offsets"];
        if (!offsets[0].IsUint64() || !offsets[1].IsUint64())
            invalid("invalid tensor offsets");
        const auto begin = offsets[0].GetUint64(), end = offsets[1].GetUint64();
        if (end < begin || end > payload)
            invalid("tensor outside payload");
        const auto shape = desc["shape"].GetArray();
        bool empty = false;
        for (auto &dim : shape)
        {
            if (!dim.IsUint64())
                invalid("invalid tensor dimension");
            empty |= dim.GetUint64() == 0;
        }
        size_t count = empty ? 0 : 1;
        for (auto &dim : shape)
            count = irt::checkedSizeMul(count, dim.GetUint64(), "safetensors shape");
        if (count > (uint64_t{1} << 30) ||
            end - begin != irt::checkedSizeMul(count, scalarWidth(it->second), "safetensors bytes"))
            invalid("tensor size does not match shape or exceeds weight limit");
        ranges.push_back({std::move(name), it->second, begin, end, count});
    }
    std::sort(ranges.begin(), ranges.end(),
              [](const auto &a, const auto &b) { return std::tie(a.begin, a.end) < std::tie(b.begin, b.end); });
    uint64_t cursor = 0;
    for (const auto &r : ranges)
    {
        if (cursor != r.begin)
            invalid("overlapping ranges or gap in payload");
        cursor = r.end;
    }
    if (cursor != payload)
        invalid("unclaimed trailing data");

    LoadedWeights out;
    std::array<char, 32 * 1024> scratch{};
    for (auto &r : ranges)
    {
        std::vector<float> values(r.count);
        if (r.type == WeightScalar::F32 && std::endian::native == std::endian::little && r.count)
        {
            if (!input.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(r.end - r.begin)))
                invalid("truncated data");
        }
        else
        {
            const auto unit = scalarWidth(r.type);
            auto rest = std::span<float>(values);
            while (!rest.empty())
            {
                auto chunk = rest.first(std::min(rest.size(), scratch.size() / unit));
                if (!input.read(scratch.data(), static_cast<std::streamsize>(chunk.size() * unit)))
                    invalid("truncated data");
                decodeContiguous(chunk, scratch.data(), r.type, false);
                rest = rest.subspan(chunk.size());
            }
        }
        out.add(std::move(r.name), std::move(values));
    }
    return out;
}
} // namespace irt::model::priv
