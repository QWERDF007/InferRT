#pragma once
#include <inferrt/core/Exception.hpp>

#include <array>
#include <bit>
#include <filesystem>
#include <fstream>
#include <random>
#include <span>
#include <vector>

namespace irt::features::patch {
// Native little-endian FP16 rows, signed ROI ids in insertion order. No compiler struct padding on disk.
static_assert(std::endian::native == std::endian::little);

inline uint64_t fingerprint(std::span<const char> bytes, uint64_t h = 14695981039346656037ull)
{
    for (unsigned char c : bytes) h = (h ^ c) * 1099511628211ull;
    return h;
}

struct PatchIndex
{
    static constexpr uint64_t magic  = 0x315844494f525449ull; // ITROIDX1
    uint64_t                  engine = 0, stride = 0;
    std::vector<int64_t>      ids;
    std::vector<char>         cls, patch, valid;

    void resize(size_t n)
    {
        ids.resize(n);
        cls.resize(n * stride * 2);
        patch.resize(cls.size() * 16);
        valid.resize(n * 16);
    }

    uint64_t checksum() const
    {
        auto h = fingerprint({reinterpret_cast<const char *>(ids.data()), ids.size() * 8});
        return fingerprint(valid, fingerprint(patch, fingerprint(cls, h)));
    }

    void save(const std::filesystem::path &path) const
    {
        auto tmp = path;
        tmp += ".tmp." + std::to_string(std::random_device{}());
        try
        {
            std::ofstream           f(tmp, std::ios::binary | std::ios::trunc);
            std::array<uint64_t, 5> hdr{magic, engine, stride, ids.size(), checksum()};
            f.write(reinterpret_cast<const char *>(hdr.data()), sizeof(hdr));
            f.write(reinterpret_cast<const char *>(ids.data()), ids.size() * 8);
            for (auto p : {&cls, &patch, &valid}) f.write(p->data(), p->size());
            f.close();
            if (!f)
                throw Exception(Status::INVALID_OPERATION, "Cannot write ROI index");
            std::filesystem::rename(tmp, path);
        }
        catch (...)
        {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            throw;
        }
    }

    void read(const std::filesystem::path &path)
    {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        auto          length = f.tellg();
        f.seekg(0);
        std::array<uint64_t, 5> hdr{};
        f.read(reinterpret_cast<char *>(hdr.data()), sizeof(hdr));
        if (!f || hdr[0] != magic || hdr[1] != engine || hdr[2] != stride || hdr[3] > INT32_MAX || !hdr[3]
            || uint64_t(length) != sizeof(hdr) + hdr[3] * (24 + 34 * stride))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Incompatible or truncated ROI index");
        resize(hdr[3]);
        f.read(reinterpret_cast<char *>(ids.data()), ids.size() * 8);
        for (auto p : {&cls, &patch, &valid}) f.read(p->data(), p->size());
        if (!f || checksum() != hdr[4])
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Damaged ROI index");
    }
};
} // namespace irt::features::patch
