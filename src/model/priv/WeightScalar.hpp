#pragma once

#include <inferrt/core/Exception.hpp>

#include <bit>
#include <cstdint>
#include <cstring>
#include <span>

namespace irt::model::priv
{

enum class WeightScalar
{
    F32,
    F64,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
    Untyped
};

inline size_t scalarWidth(WeightScalar t)
{
    switch (t)
    {
    case WeightScalar::F64:
    case WeightScalar::I64:
        return 8;
    case WeightScalar::F32:
    case WeightScalar::I32:
        return 4;
    case WeightScalar::F16:
    case WeightScalar::BF16:
    case WeightScalar::I16:
        return 2;
    default:
        return 1;
    }
}

inline uint64_t readBits(const char *p, size_t n, bool big)
{
    uint64_t v = 0;
    for (size_t i = 0; i < n; ++i)
        v |= static_cast<uint64_t>(static_cast<unsigned char>(p[big ? n - i - 1 : i])) << (8 * i);
    return v;
}

inline float decodeScalar(uint64_t b, WeightScalar t)
{
    switch (t)
    {
    case WeightScalar::F32:
        return std::bit_cast<float>(static_cast<uint32_t>(b));
    case WeightScalar::F64:
        return static_cast<float>(std::bit_cast<double>(b));
    case WeightScalar::BF16:
        return std::bit_cast<float>(static_cast<uint32_t>(b << 16));
    case WeightScalar::F16: {
        uint32_t sign = static_cast<uint32_t>(b & 0x8000) << 16, mant = static_cast<uint32_t>(b & 1023),
                 exp = static_cast<uint32_t>((b >> 10) & 31);
        if (exp == 0 && mant)
        {
            exp = 113;
            while (!(mant & 1024))
            {
                mant <<= 1;
                --exp;
            }
            mant &= 1023;
        }
        else if (exp == 31)
            exp = 255;
        else if (exp)
            exp += 112;
        return std::bit_cast<float>(sign | (exp << 23) | (mant << 13));
    }
    case WeightScalar::I64:
        return static_cast<float>(std::bit_cast<int64_t>(b));
    case WeightScalar::I32:
        return static_cast<float>(std::bit_cast<int32_t>(static_cast<uint32_t>(b)));
    case WeightScalar::I16:
        return static_cast<float>(std::bit_cast<int16_t>(static_cast<uint16_t>(b)));
    case WeightScalar::I8:
        return static_cast<float>(std::bit_cast<int8_t>(static_cast<uint8_t>(b)));
    case WeightScalar::U8:
        return static_cast<float>(b);
    case WeightScalar::Bool:
        return b ? 1.f : 0.f;
    default:
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Missing tensor dtype");
    }
}

inline void decodeContiguous(std::span<float> out, const char *data, WeightScalar type, bool big)
{
    if (type == WeightScalar::F32 && big == (std::endian::native == std::endian::big))
        std::memcpy(out.data(), data, out.size_bytes());
    else
    {
        const auto unit = scalarWidth(type);
        for (auto &value : out)
        {
            value = decodeScalar(readBits(data, unit, big), type);
            data += unit;
        }
    }
}
} // namespace irt::model::priv
