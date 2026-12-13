#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace irt::internal {

enum class IndexFormat
{
    Faiss,
    Dino,
    Engine,
    Portable
};

// Readers keep the generation pinned until the last in-flight search releases its snapshot.
class IndexGeneration
{
public:
    class Lock;
    // Serialize cache misses for one build request, independently of publication and reader locks.
    static std::shared_ptr<Lock> lockBuild(const std::filesystem::path &root);
    static std::shared_ptr<IndexGeneration> open(const std::filesystem::path &root, IndexFormat format);
    static std::shared_ptr<IndexGeneration> stage(const std::filesystem::path &root, IndexFormat format);

    ~IndexGeneration();
    IndexGeneration(const IndexGeneration &)            = delete;
    IndexGeneration &operator=(const IndexGeneration &) = delete;

    const std::filesystem::path &payload() const noexcept
    {
        return payload_;
    }

    bool leased() const noexcept
    {
        return static_cast<bool>(lease_);
    }

    void seal();
    void publish();
    void trimCache(std::uintmax_t budget) const noexcept;

private:
    explicit IndexGeneration(IndexFormat format);
    void reclaim(const std::filesystem::path &root, const std::filesystem::path &published) const noexcept;

    const IndexFormat format_;
    std::unique_ptr<Lock> lease_;
    std::filesystem::path payload_;
    std::string           previous_;
    enum class State { Reader, Writing, Sealed };
    State state_{State::Reader};
};

} // namespace irt::internal
