#pragma once
#include <inferrt/core/Exception.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <filesystem>
#include <fstream>
#include <random>
#include <span>
#include <type_traits>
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

    // Hash each block while it is hot from I/O; the on-disk checksum covers every payload byte.
    template<class T, class Transfer>
    static void transfer(T *data, size_t bytes, uint64_t &hash, Transfer io)
    {
        auto *p = reinterpret_cast<std::conditional_t<std::is_const_v<T>, const char, char> *>(data);
        while (bytes)
        {
            const auto n = std::min<size_t>(bytes, 64 * 1024);
            io(p, n);
            hash = fingerprint({p, n}, hash);
            p += n;
            bytes -= n;
        }
    }

    void save(const std::filesystem::path &path) const
    {
        auto tmp = path;
        tmp += ".tmp." + std::to_string(std::random_device{}());
        try
        {
            std::ofstream           f(tmp, std::ios::binary | std::ios::trunc);
            std::array<uint64_t, 5> hdr{magic, engine, stride, ids.size(), 0};
            f.write(reinterpret_cast<const char *>(hdr.data()), sizeof(hdr));
            uint64_t hash  = fingerprint({});
            auto     write = [&](const char *p, size_t n)
            {
                f.write(p, n);
            };
            transfer(ids.data(), ids.size() * sizeof(int64_t), hash, write);
            for (auto p : {&cls, &patch, &valid}) transfer(p->data(), p->size(), hash, write);
            f.seekp(4 * sizeof(uint64_t));
            f.write(reinterpret_cast<const char *>(&hash), sizeof(hash));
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
        PatchIndex next{engine, stride};
        next.resize(hdr[3]);
        uint64_t hash = fingerprint({});
        auto     read = [&](char *p, size_t n)
        {
            if (!f.read(p, n))
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Incomplete ROI index");
        };
        transfer(next.ids.data(), next.ids.size() * sizeof(int64_t), hash, read);
        for (auto p : {&next.cls, &next.patch, &next.valid}) transfer(p->data(), p->size(), hash, read);
        if (hash != hdr[4])
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Damaged ROI index");
        *this = std::move(next);
    }
};
} // namespace irt::features::patch
