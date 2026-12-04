#include "WeightLoader.hpp"

#include "TorchPickle.hpp"

#include <inferrt/core/Exception.hpp>
#include <inferrt/core/Tensor.hpp>
#include <miniz.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstring>
#include <fstream>
#include <optional>
#include <span>
#include <sstream>

namespace irt::model::priv {
namespace {
[[noreturn]] void invalid(const char *s)
{
    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Weights: %s", s);
}

size_t width(TorchDType t)
{
    switch (t)
    {
    case TorchDType::F64:
    case TorchDType::I64:
        return 8;
    case TorchDType::F32:
    case TorchDType::I32:
        return 4;
    case TorchDType::F16:
    case TorchDType::BF16:
    case TorchDType::I16:
        return 2;
    default:
        return 1;
    }
}

uint64_t bits(const char *p, size_t n, bool big)
{
    uint64_t v = 0;
    for (size_t i = 0; i < n; ++i)
        v |= static_cast<uint64_t>(static_cast<unsigned char>(p[big ? n - i - 1 : i])) << (8 * i);
    return v;
}

float decode(uint64_t b, TorchDType t)
{
    switch (t)
    {
    case TorchDType::F32:
        return std::bit_cast<float>(static_cast<uint32_t>(b));
    case TorchDType::F64:
        return static_cast<float>(std::bit_cast<double>(b));
    case TorchDType::BF16:
        return std::bit_cast<float>(static_cast<uint32_t>(b << 16));
    case TorchDType::F16:
    {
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
    case TorchDType::I64:
        return static_cast<float>(std::bit_cast<int64_t>(b));
    case TorchDType::I32:
        return static_cast<float>(std::bit_cast<int32_t>(static_cast<uint32_t>(b)));
    case TorchDType::I16:
        return static_cast<float>(std::bit_cast<int16_t>(static_cast<uint16_t>(b)));
    case TorchDType::I8:
        return static_cast<float>(std::bit_cast<int8_t>(static_cast<uint8_t>(b)));
    case TorchDType::U8:
        return static_cast<float>(b);
    case TorchDType::Bool:
        return b ? 1.f : 0.f;
    default:
        invalid("missing tensor dtype");
    }
}

using Views = std::map<std::string, std::vector<std::pair<std::string, const TorchTensor *>>>;

Views groupViews(const TorchState &state)
{
    Views groups;
    for (auto &[name, t] : state.tensors) groups[t.storage].emplace_back(name, &t);
    return groups;
}

void materialize(LoadedWeights &out, const Views::mapped_type &views, std::span<const char> data, bool big)
{
    for (const auto &[name, ptr] : views)
    {
        const auto &t = *ptr;
        size_t      n = 1, maxOffset = t.offset;
        bool        contiguous = true;
        const auto  unit = width(t.type), capacity = data.size() / unit;
        if (data.size() % unit)
            invalid("unaligned tensor storage");
        if (std::find(t.shape.begin(), t.shape.end(), 0) != t.shape.end())
        {
            out.add(name, {});
            continue;
        }
        for (size_t i = t.shape.size(); i-- > 0;)
        {
            if (t.shape[i] > 1 && t.strides[i] != n)
                contiguous = false;
            maxOffset = irt::checkedSizeAdd(
                maxOffset, irt::checkedSizeMul(t.shape[i] - 1, t.strides[i], "tensor stride"), "tensor offset");
            n = irt::checkedSizeMul(n, t.shape[i], "tensor shape");
        }
        if (maxOffset >= capacity)
            invalid("tensor view exceeds storage");
        if (n > (uint64_t{1} << 30))
            invalid("weight tensor exceeds 4 GiB");
        std::vector<float> values(n);
        if (contiguous && t.type == TorchDType::F32 && big == (std::endian::native == std::endian::big))
        {
            std::memcpy(values.data(), data.data() + t.offset * unit, n * sizeof(float));
        }
        else
        {
            for (size_t j = 0; j < n; ++j)
            {
                size_t off = t.offset;
                if (contiguous)
                    off += j;
                else
                {
                    size_t idx = j;
                    for (size_t i = t.shape.size(); i-- > 0;)
                    {
                        off += (idx % t.shape[i]) * t.strides[i];
                        idx /= t.shape[i];
                    }
                }
                values[j] = decode(bits(data.data() + off * unit, unit, big), t.type);
            }
        }
        out.add(name, std::move(values));
    }
}

// miniz reads through the same Unicode-capable stream used to identify the input format.
class Archive
{
public:
    Archive(std::istream &in, uint64_t size)
    {
        zip.m_pIO_opaque = &in;
        zip.m_pRead      = [](void *ctx, mz_uint64 off, void *buf, size_t count) -> size_t
        {
            auto &s = *static_cast<std::istream *>(ctx);
            s.clear();
            s.seekg(static_cast<std::streamoff>(off));
            s.read(static_cast<char *>(buf), static_cast<std::streamsize>(count));
            return static_cast<size_t>(s.gcount());
        };
        if (!mz_zip_reader_init(&zip, size, 0))
            invalid("invalid ZIP archive");
    }

    ~Archive()
    {
        mz_zip_reader_end(&zip);
    }

    Archive(const Archive &)            = delete;
    Archive &operator=(const Archive &) = delete;

    std::string prefix()
    {
        std::optional<std::string> found;
        for (mz_uint i = 0; i < mz_zip_reader_get_num_files(&zip); ++i)
        {
            auto len = mz_zip_reader_get_filename(&zip, i, nullptr, 0);
            if (!len)
                invalid("invalid ZIP member name");
            std::string name(len, '\0');
            mz_zip_reader_get_filename(&zip, i, name.data(), len);
            name.pop_back();
            if (name == "data.pkl" || name.ends_with("/data.pkl"))
            {
                if (found)
                    invalid("ambiguous data.pkl");
                found = name.substr(0, name.size() - 8);
            }
        }
        if (!found)
            invalid("missing data.pkl");
        return *found;
    }

    int locate(const std::string &key)
    {
        return mz_zip_reader_locate_file(&zip, key.c_str(), nullptr, MZ_ZIP_FLAG_CASE_SENSITIVE);
    }

    std::string extract(int i, uint64_t limit, bool exact = false)
    {
        mz_zip_archive_file_stat st{};
        if (i < 0 || !mz_zip_reader_file_stat(&zip, static_cast<mz_uint>(i), &st) || st.m_uncomp_size > limit
            || (exact && st.m_uncomp_size != limit))
            invalid("missing or incorrectly sized ZIP member");
        std::string data(static_cast<size_t>(st.m_uncomp_size), '\0');
        if (!mz_zip_reader_extract_to_mem(&zip, static_cast<mz_uint>(i), data.data(), data.size(), 0))
            invalid("cannot extract ZIP member");
        return data;
    }

private:
    mz_zip_archive zip{};
};

LoadedWeights loadTorchZip(std::istream &in, uint64_t size, const std::string &key)
{
    Archive            zip(in, size);
    auto               prefix = zip.prefix();
    std::istringstream pickle(zip.extract(zip.locate(prefix + "data.pkl"), 256ull << 20));
    const auto         state = readTorchState(pickle, key);
    bool               big   = false;
    if (auto i = zip.locate(prefix + "byteorder"); i >= 0)
    {
        auto order = zip.extract(i, 6);
        if (order != "big" && order != "little")
            invalid("invalid byteorder");
        big = order == "big";
    }
    LoadedWeights out;
    for (auto &[id, views] : groupViews(state))
    {
        auto s      = state.storages.at(id);
        auto length = irt::checkedSizeMul(s.count, width(s.type), "storage bytes");
        if (length > (uint64_t{4} << 30))
            invalid("weight storage exceeds 4 GiB");
        auto bytes = zip.extract(zip.locate(prefix + "data/" + id), length, true);
        materialize(out, views, bytes, big);
    }
    return out;
}

LoadedWeights loadLegacy(std::istream &in, uint64_t size, const std::string &key)
{
    bool          big   = readLegacyBigEndian(in);
    auto          state = readTorchState(in, key);
    auto          views = groupViews(state);
    auto          order = readLegacyStorageOrder(in);
    LoadedWeights out;
    for (const auto &id : order)
    {
        auto it = state.storages.find(id);
        if (it == state.storages.end())
            invalid("unknown or duplicate legacy storage key");
        std::array<char, 8> header{};
        if (!in.read(header.data(), header.size()) || bits(header.data(), 8, false) != it->second.count)
            invalid("invalid legacy storage count");
        auto length = irt::checkedSizeMul(it->second.count, width(it->second.type), "storage bytes");
        auto pos    = static_cast<uint64_t>(in.tellg());
        if (pos > size || length > size - pos)
            invalid("truncated legacy storage");
        if (auto v = views.find(id); v != views.end())
        {
            if (length > (uint64_t{4} << 30))
                invalid("weight storage exceeds 4 GiB");
            std::string data(length, '\0');
            if (!in.read(data.data(), static_cast<std::streamsize>(length)))
                invalid("truncated storage");
            materialize(out, v->second, data, big);
        }
        else
            in.seekg(static_cast<std::streamoff>(length), std::ios::cur);
        state.storages.erase(it);
    }
    if (!state.storages.empty() || static_cast<uint64_t>(in.tellg()) != size)
        invalid("legacy storage list does not match payload");
    return out;
}
} // namespace

void LoadedWeights::add(std::string name, std::vector<float> values)
{
    if (name.empty() || !tensors_.emplace(std::move(name), std::move(values)).second)
        invalid("empty or duplicate weight name");
}

WeightsMap LoadedWeights::view() const &
{
    WeightsMap map;
    for (auto &[name, v] : tensors_)
        map.emplace(name, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, v.data(),
                                            irt::checkedSizeToInt64(v.size(), "weight count")});
    return map;
}

LoadedWeights loadWeightStore(const std::filesystem::path &path, const std::string &key)
{
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input)
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot open weights: %s", path.string().c_str());
    auto end = input.tellg();
    if (end <= 0)
        invalid("empty weights file");
    auto size = static_cast<uint64_t>(end);
    input.seekg(0);
    std::array<char, 4> sig{};
    input.read(sig.data(), sig.size());
    input.clear();
    input.seekg(0);
    if (std::memcmp(sig.data(), "PK\x03\x04", 4) == 0)
        return loadTorchZip(input, size, key);
    if (static_cast<unsigned char>(sig[0]) == 0x80)
        return loadLegacy(input, size, key);
    LoadedWeights weights;
    int32_t       count;
    if (!(input >> count) || count <= 0)
        invalid("invalid .wts record count");
    for (int i = 0; i < count; ++i)
    {
        std::string name;
        int64_t     n{};
        if (!(input >> name >> n) || n < 0 || static_cast<uint64_t>(n) > size)
            invalid("invalid .wts tensor header");
        std::vector<float> values;
        values.reserve(static_cast<size_t>(n));
        std::string token;
        for (int64_t j = 0; j < n; ++j)
        {
            if (!(input >> token))
                invalid("truncated .wts record");
            uint32_t word{};
            auto [p, err] = std::from_chars(token.data(), token.data() + token.size(), word, 16);
            if (err != std::errc{} || p != token.data() + token.size())
                invalid("invalid hexadecimal weight");
            values.push_back(std::bit_cast<float>(word));
        }
        weights.add(std::move(name), std::move(values));
    }
    return weights;
}

void writeWtsFile(const LoadedWeights &weights, const std::filesystem::path &path)
{
    std::ofstream out(path, std::ios::binary);
    out << weights.tensors().size() << '\n';
    for (auto &[k, v] : weights.tensors())
    {
        if (k.find_first_of(" \t\r\n\v\f") != std::string::npos)
            invalid("weight name cannot be represented in .wts");
        out << k << ' ' << v.size();
        constexpr char             hex[] = "0123456789abcdef";
        std::array<char, 9 * 1024> block;
        size_t                     used = 0;
        for (float f : v)
        {
            const auto bits = std::bit_cast<uint32_t>(f);
            block[used++]   = ' ';
            for (int shift = 28; shift >= 0; shift -= 4) block[used++] = hex[(bits >> shift) & 15];
            if (used == block.size())
            {
                out.write(block.data(), used);
                used = 0;
            }
        }
        out.write(block.data(), static_cast<std::streamsize>(used));
        out << '\n';
    }
    out.close();
    if (!out)
        invalid("failed to write .wts file");
}
} // namespace irt::model::priv
