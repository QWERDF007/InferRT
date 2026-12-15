#pragma once

#include "Fnv1a.hpp"
#include "IndexGeneration.hpp"

#include <inferrt/util/FileManifest.hpp>

#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace irt::internal {

// One synchronous build request. The key lock outlives both the read lease and
// the candidate. Model construction and execution must stay outside cache error handlers.
class BuildCache
{
    using Path = std::filesystem::path;

public:
    static uint64_t key(const util::ManifestEntries &entries)
    {
        Fnv1a64 hash;
        for (const auto &[field, value] : entries)
        {
            hash.update(field);
            hash.update("=");
            hash.update(std::to_string(value.size()));
            hash.update(":");
            hash.update(value);
        }
        return hash.value();
    }

    enum class Domain { Feature, Model };

    void open(IndexFormat format, uint64_t id, const Path &base = {}, Domain domain = Domain::Feature)
    {
        try
        {
            format_ = format;
            const bool graph = format == IndexFormat::Portable;
            const bool model = domain == Domain::Model;
            budget_ = budget(graph ? "INFERRT_GRAPH_CACHE_BYTES"
                                   : model ? "INFERRT_MODEL_CACHE_BYTES" : "INFERRT_FEATURE_CACHE_BYTES");
            if (!budget_)
                return;
            root_ = (base.empty() ? userDirectory() : std::filesystem::absolute(base)) / "InferRT"
                  / (graph ? "onnx-v1" : model ? "trt-models-v1" : "trt-features-v1") / ("entry-" + std::to_string(id));
            writer_ = IndexGeneration::lockBuild(root_);
            generation_ = IndexGeneration::open(root_, format_);
        }
        catch (const std::exception &e)
        {
            writer_.reset();
            warn(e);
        }
    }

    Path payload() const { return generation_ ? generation_->payload() : Path{}; }

    void used() const
    {
        if (generation_)
            generation_->trimCache(budget_);
    }

    Path stage()
    {
        if (!writer_)
            return {};
        generation_ = IndexGeneration::stage(root_, format_);
        return generation_->payload();
    }

    template<class Verify>
    void publish(Verify verify)
    {
        if (std::filesystem::file_size(payload()) > budget_)
            return;
        generation_->seal();
        if (!verify())
            throw std::runtime_error("Incomplete build cache");
        generation_->publish();
        used();
    }

    template<class Buffer>
    Buffer read(const util::ManifestEntries &expected) const
    {
        if (!generation_)
            return {};
        try
        {
            const auto path = payload();
            const auto manifest = util::loadJsonManifest(util::manifestPathForDataFile(path));
            if (!util::manifestMatches(manifest, expected))
                return {};
            const auto size = std::filesystem::file_size(path);
            if (!size || (format_ == IndexFormat::Portable && size > INT32_MAX)
                || !util::manifestValueEquals(manifest, "payload_bytes", std::to_string(size)))
                return {};
            Buffer data(static_cast<size_t>(size), '\0');
            std::ifstream input(path, std::ios::binary);
            if (!input.read(data.data(), static_cast<std::streamsize>(size)))
                return {};
            Fnv1a64 hash;
            hash.update({data.data(), data.size()});
            if (util::manifestValueEquals(manifest, "payload_fnv1a64", std::to_string(hash.value())))
                return data;
        }
        catch (const std::exception &e)
        {
            warn(e);
        }
        return {};
    }

    void store(std::string_view data, util::ManifestEntries entries)
    {
        if (!writer_ || data.empty() || data.size() > budget_)
            return;
        try
        {
            const auto path = stage();
            std::ofstream out(path, std::ios::binary);
            out.exceptions(std::ios::badbit | std::ios::failbit);
            out.write(data.data(), static_cast<std::streamsize>(data.size()));
            out.close();
            Fnv1a64 hash;
            hash.update(data);
            const auto checksum = std::to_string(hash.value());
            entries.emplace_back("payload_fnv1a64", checksum);
            entries.emplace_back("payload_bytes", std::to_string(data.size()));
            const auto sidecar = util::manifestPathForDataFile(path);
            util::writeJsonManifest(sidecar, entries);
            publish([&] {
                return util::fileChecksum(path) == checksum
                    && util::manifestMatches(util::loadJsonManifest(sidecar), entries);
            });
        }
        catch (const std::exception &e)
        {
            warn(e);
        }
    }

private:
    static void warn(const std::exception &e)
    {
        std::fprintf(stderr, "InferRT build cache: %s\n", e.what());
    }

    static std::uintmax_t budget(const char *name)
    {
        const char *raw = std::getenv(name);
        if (!raw || !*raw)
            return 4ULL << 30;
        std::uintmax_t bytes{};
        const auto end = raw + std::char_traits<char>::length(raw);
        const auto parsed = std::from_chars(raw, end, bytes);
        if (parsed.ec != std::errc{} || parsed.ptr != end)
            throw std::invalid_argument(name);
        return bytes;
    }

    static Path userDirectory()
    {
        const auto env = [](const char *name) {
            const auto value = std::getenv(name);
            return value ? Path(value) : Path{};
        };
        auto base = env("INFERRT_CACHE_DIR");
        if (base.empty())
        {
#ifdef _WIN32
            base = env("LOCALAPPDATA");
#else
            base = env("XDG_CACHE_HOME");
            if (!base.is_absolute())
                base = env("HOME") / ".cache";
#endif
        }
        if (!base.is_absolute())
            throw std::invalid_argument("Expected an absolute user cache directory");
        return base;
    }

    IndexFormat format_{IndexFormat::Engine};
    std::uintmax_t budget_{};
    Path root_;
    std::shared_ptr<IndexGeneration::Lock> writer_;
    std::shared_ptr<IndexGeneration> generation_;
};

} // namespace irt::internal
