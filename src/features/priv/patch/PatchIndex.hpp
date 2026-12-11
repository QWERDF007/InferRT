#pragma once

#include <inferrt/core/Exception.hpp>
#include <inferrt/core/Tensor.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

namespace irt::features::patch {

inline uint64_t fingerprint(std::span<const char> bytes, uint64_t h = 14695981039346656037ull) noexcept
{
    for (unsigned char b : bytes) h = (h ^ b) * 1099511628211ull;
    return h;
}

template<class T>
uint64_t hashVector(const std::vector<T> &values, uint64_t h) noexcept
{
    return fingerprint(std::span<const char>(reinterpret_cast<const char *>(values.data()),
                                             values.size() * sizeof(T)),
                       h);
}

struct PatchIndex
{
    static constexpr uint64_t kMagic       = 0x325844494f525449ull; // "ITROIDX2"
    static constexpr uint32_t kFlagFp8     = 1u << 0;
    static constexpr uint32_t kFlagHasArea = 1u << 1;

    uint64_t               engine       = 0;
    uint64_t               stride       = 0;
    uint32_t               method       = 0;
    uint32_t               flags        = 0;
    float                  shape_weight = 0.0f;
    std::vector<int64_t>   ids;
    std::vector<uint8_t>   cls;
    std::vector<uint8_t>   patch;
    std::vector<uint8_t>   valid;
    std::vector<uint8_t>   area;
    std::vector<float>     calibration_peaks;

    size_t elemBytes() const noexcept
    {
        return (flags & kFlagFp8) ? 1u : 2u;
    }

    bool hasArea() const noexcept
    {
        return (flags & kFlagHasArea) != 0;
    }

    void resize(size_t n, bool fp8, bool has_area, size_t cal_count = 0)
    {
        flags = (fp8 ? kFlagFp8 : 0u) | (has_area ? kFlagHasArea : 0u);
        const size_t elem = elemBytes();
        const size_t cls_bytes = checkedSizeProduct({n, size_t(stride), elem}, "PatchIndex CLS");
        ids.resize(n);
        cls.resize(cls_bytes);
        patch.resize(checkedSizeMul(cls_bytes, 16u, "PatchIndex cells"));
        valid.resize(checkedSizeMul(n, 16u, "PatchIndex valid"));
        area.resize(has_area ? checkedSizeMul(n, 16u, "PatchIndex area") : 0u);
        calibration_peaks.resize(cal_count);
    }

    uint64_t computeChecksum(const std::array<uint64_t, 8> &hdr) const noexcept
    {
        uint64_t h = fingerprint(std::span<const char>(reinterpret_cast<const char *>(hdr.data()), 6 * sizeof(uint64_t)));
        h          = hashVector(ids, h);
        h          = hashVector(cls, h);
        h          = hashVector(patch, h);
        h          = hashVector(valid, h);
        h          = hashVector(area, h);
        h          = hashVector(calibration_peaks, h);
        return h;
    }

    void save(const std::filesystem::path &path) const
    {
        if (stride == 0 || (stride & 15u) != 0)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid patch stride in PatchIndex::save");
        const bool   fp8      = (flags & kFlagFp8) != 0;
        const bool   has_area = (flags & kFlagHasArea) != 0;
        const size_t n        = ids.size();
        const size_t elem     = fp8 ? 1u : 2u;
        if (cls.size() != n * size_t(stride) * elem || patch.size() != cls.size() * 16 || valid.size() != n * 16
            || area.size() != (has_area ? n * 16 : 0)
            || (!calibration_peaks.empty() && calibration_peaks.size() != 48))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Inconsistent PatchIndex buffers in save");

        uint32_t shape_bits = 0;
        std::memcpy(&shape_bits, &shape_weight, sizeof(shape_bits));
        std::array<uint64_t, 8> hdr{
            kMagic,
            engine,
            stride,
            uint64_t(n),
            (uint64_t(flags) << 32) | uint64_t(method),
            (uint64_t(calibration_peaks.size()) << 32) | uint64_t(shape_bits),
            0,
            0,
        };
        hdr[6] = computeChecksum(hdr);

        const auto parent = path.parent_path();
        if (!parent.empty())
            std::filesystem::create_directories(parent);
        const auto tmp = path.parent_path() / (path.filename().string() + ".tmp");
        auto       writeVec = [](std::ofstream &out, const auto &vec)
        {
            if (!vec.empty())
                out.write(reinterpret_cast<const char *>(vec.data()), std::streamsize(vec.size() * sizeof(vec[0])));
        };

        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out)
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed to open temporary index file: %s",
                                tmp.string().c_str());
            out.write(reinterpret_cast<const char *>(hdr.data()), sizeof(hdr));
            writeVec(out, ids);
            writeVec(out, cls);
            writeVec(out, patch);
            writeVec(out, valid);
            writeVec(out, area);
            writeVec(out, calibration_peaks);
            if (!out)
            {
                std::error_code ec;
                std::filesystem::remove(tmp, ec);
                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed writing patch index: %s", path.string().c_str());
            }
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec)
        {
            std::filesystem::remove(tmp, ec);
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed finalizing patch index %s: %s",
                            path.string().c_str(), ec.message().c_str());
        }
    }

    void read(const std::filesystem::path &path)
    {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed to open patch index: %s", path.string().c_str());
        const auto file_size = in.tellg();
        if (file_size < std::streamoff(sizeof(std::array<uint64_t, 8>)))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Patch index file is truncated: %s",
                            path.string().c_str());
        in.seekg(0);

        std::array<uint64_t, 8> hdr{};
        in.read(reinterpret_cast<char *>(hdr.data()), sizeof(hdr));
        if (!in)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Failed reading patch index header");

        const uint32_t file_method   = static_cast<uint32_t>(hdr[4] & 0xffffffffull);
        const uint32_t file_flags    = static_cast<uint32_t>(hdr[4] >> 32);
        const uint32_t file_sh_bits  = static_cast<uint32_t>(hdr[5] & 0xffffffffull);
        const size_t   file_cal_cnt  = static_cast<size_t>(hdr[5] >> 32);
        uint32_t       exp_sh_bits   = 0;
        std::memcpy(&exp_sh_bits, &shape_weight, sizeof(exp_sh_bits));

        if (hdr[0] != kMagic || hdr[1] != engine || hdr[2] != stride || hdr[7] != 0 || file_method != method
            || file_flags != flags || file_sh_bits != exp_sh_bits || (file_cal_cnt != 0 && file_cal_cnt != 48))
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Patch index metadata does not match active configuration");

        const size_t n        = static_cast<size_t>(hdr[3]);
        const bool   fp8      = (file_flags & kFlagFp8) != 0;
        const bool   has_area = (file_flags & kFlagHasArea) != 0;
        const size_t elem     = fp8 ? 1u : 2u;
        const size_t cls_bytes = checkedSizeProduct({n, size_t(stride), elem}, "PatchIndex CLS");
        const size_t expected_bytes
            = sizeof(hdr)
            + checkedSizeAdd(
                  checkedSizeAdd(checkedSizeMul(n, sizeof(int64_t), "PatchIndex ids"),
                                 checkedSizeMul(cls_bytes, 17u, "PatchIndex vectors"), "PatchIndex body"),
                  checkedSizeAdd(checkedSizeMul(n, has_area ? 32u : 16u, "PatchIndex flags"),
                                 checkedSizeMul(file_cal_cnt, sizeof(float), "PatchIndex peaks"), "PatchIndex meta"),
                  "PatchIndex file");
        if (static_cast<size_t>(file_size) != expected_bytes)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Patch index file size mismatch");

        PatchIndex next;
        next.engine       = engine;
        next.stride       = stride;
        next.method       = method;
        next.flags        = flags;
        next.shape_weight = shape_weight;
        next.resize(n, fp8, has_area, file_cal_cnt);

        auto readVec = [](std::ifstream &stream, auto &vec)
        {
            if (!vec.empty())
                stream.read(reinterpret_cast<char *>(vec.data()), std::streamsize(vec.size() * sizeof(vec[0])));
        };
        readVec(in, next.ids);
        readVec(in, next.cls);
        readVec(in, next.patch);
        readVec(in, next.valid);
        readVec(in, next.area);
        readVec(in, next.calibration_peaks);
        if (!in || next.computeChecksum(hdr) != hdr[6])
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Patch index checksum verification failed");

        *this = std::move(next);
    }
};

} // namespace irt::features::patch
