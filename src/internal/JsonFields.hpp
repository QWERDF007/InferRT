#pragma once

#include "JsonHelpers.hpp"

#include <cmath>
#include <type_traits>
#include <vector>

namespace irt::internal::json {

using Value = rapidjson::Value;
using Allocator = rapidjson::Document::AllocatorType;

inline const Value *find(const Value &object, const char *key)
{
    if (!object.IsObject()) throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected a JSON object for '%s'", key);
    const auto it = object.FindMember(key);
    return it == object.MemberEnd() ? nullptr : &it->value;
}

inline const Value &member(const Value &object, const char *key)
{
    if (const auto *v = find(object, key)) return *v;
    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Missing JSON member '%s'", key);
}

inline auto array(const Value &v)
{
    if (!v.IsArray()) throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected a JSON array");
    return v.GetArray();
}

template<class T>
void decode(const Value &v, T &out)
{
    if constexpr (std::is_same_v<T, std::string>)
    {
        if (v.IsString()) { out.assign(v.GetString(), v.GetStringLength()); return; }
    }
    else if constexpr (std::is_floating_point_v<T>)
    {
        if (v.IsNumber() && std::isfinite(static_cast<T>(v.GetDouble()))) { out = static_cast<T>(v.GetDouble()); return; }
    }
    else if (v.Is<T>()) { out = v.Get<T>(); return; }
    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Unexpected JSON value type");
}

template<class T>
void decode(const Value &v, std::vector<T> &out)
{
    const auto values = array(v);
    out.clear();
    out.reserve(values.Size());
    for (const auto &item : values) decode(item, out.emplace_back());
}

template<class T>
T get(const Value &object, const char *key)
{
    T value;
    decode(member(object, key), value);
    return value;
}

template<class T>
void read(const Value &object, const char *key, T &out)
{
    if (const auto *v = find(object, key)) decode(*v, out);
}

inline Value encode(std::string_view s, Allocator &a)
{
    return Value(s.data(), static_cast<rapidjson::SizeType>(s.size()), a);
}

template<class T> requires std::is_arithmetic_v<T>
Value encode(T value, Allocator &) { return Value(value); }

template<class T>
Value encode(const std::vector<T> &values, Allocator &a)
{
    Value result(rapidjson::kArrayType);
    result.Reserve(static_cast<rapidjson::SizeType>(values.size()), a);
    for (const auto &v : values) result.PushBack(encode(v, a), a);
    return result;
}

template<size_t N, class T>
void add(Value &object, const char (&key)[N], const T &value, Allocator &a)
{
    object.AddMember(rapidjson::StringRef(key, N - 1), encode(value, a), a);
}

} // namespace irt::internal::json
