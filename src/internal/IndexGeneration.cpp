#include "IndexGeneration.hpp"

#include <inferrt/core/Exception.hpp>

#include <algorithm>
#include <array>
#include <fstream>
#include <random>
#include <string_view>
#include <system_error>
#include <vector>

#ifdef _WIN32
#    include <windows.h>
#    undef ERROR_INVALID_ARGUMENT
#else
#    include <fcntl.h>
#    include <sys/file.h>
#    include <unistd.h>

#    include <cerrno>
#endif

namespace fs = std::filesystem;

namespace irt::internal {
namespace {
constexpr std::string_view digits      = "0123456789abcdef";
constexpr size_t           maxNameSize = 41; // "gen-dino-" or "gen-onnx-" plus 32 hex digits

std::string_view prefix(IndexFormat format)
{
    if (format == IndexFormat::Portable)
        return "gen-onnx-";
    if (format == IndexFormat::Engine)
        return "gen-trt-";
    return format == IndexFormat::Dino ? "gen-dino-" : "gen-";
}

const char *payloadName(IndexFormat format)
{
    if (format == IndexFormat::Portable)
        return "model.onnx";
    if (format == IndexFormat::Engine)
        return "model.engine";
    return format == IndexFormat::Dino ? "index.json" : "index.faiss";
}

bool validName(std::string_view name, IndexFormat format)
{
    const auto start = prefix(format);
    return name.size() == start.size() + 32 && name.starts_with(start)
        && name.find_first_not_of(digits, start.size()) == name.npos;
}

// Writers predating leases used two concatenated decimal uint32 values.
// Allow reads and replacement but never reclaim these directories.
bool legacyDino(std::string_view name, IndexFormat format)
{
    return format == IndexFormat::Dino && name.starts_with("gen-") && name.size() > 4 && name.size() <= 24
        && name.find_first_not_of("0123456789", 4) == name.npos;
}

std::string nextName(IndexFormat format)
{
    std::random_device rng;
    std::string        name(prefix(format));
    const auto         size = name.size() + 32;
    while (name.size() < size)
    {
        auto n = rng();
        for (int i = 0; i < 8; ++i, n >>= 4) name += digits[n & 15];
    }
    return name;
}

[[noreturn]] void fail(const char *operation, const fs::path &path)
{
    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Index %s: %s", operation, path.string().c_str());
}

// Finish the data writes before reopening files read-only (notably the mapped IVF lists).
bool flushPath(const fs::path &path)
{
#ifdef _WIN32
    HANDLE handle = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        return false;
    const bool ok = FlushFileBuffers(handle) != FALSE;
    CloseHandle(handle);
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0)
        return false;
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
#endif
    return ok;
}

void ensureRoot(const fs::path &root)
{
    std::error_code ec;
#ifdef _WIN32
    fs::create_directories(root, ec);
    if (ec)
        fail("cannot create index directory", root);
#else
    // Sync each new name in its parent before creating anything below it.
    // A cache may create the whole hierarchy before taking its BUILD lock.
    std::vector<fs::path> missing;
    for (auto dir = root; ; dir = dir.parent_path())
    {
        const auto status = fs::status(dir, ec);
        if (fs::is_directory(status))
            break;
        if (dir == dir.root_path() || status.type() != fs::file_type::not_found)
            fail("invalid index directory", dir);
        if (dir.has_filename() && dir.filename() != "." && dir.filename() != "..")
            missing.push_back(dir);
    }
    for (auto it = missing.rbegin(); it != missing.rend(); ++it)
    {
        const auto parent = fs::canonical(it->parent_path(), ec);
        if (ec)
            fail("cannot resolve index parent", *it);
        const bool created = fs::create_directory(*it, ec);
        if (ec)
            fail("cannot create index directory", *it);
        if (!flushPath(parent))
        {
            // Only undo our own empty directory. A retry must repeat the sync.
            if (created)
                ::rmdir(it->c_str());
            fail("cannot flush index parent", parent);
        }
    }
#endif
}

std::string readMarker(const fs::path &file)
{
    if (!fs::is_regular_file(fs::symlink_status(file)))
        fail("invalid marker", file);
    std::ifstream                     stream(file, std::ios::binary);
    std::array<char, maxNameSize + 1> buffer{};
    stream.read(buffer.data(), buffer.size());
    if (!stream.eof() || stream.bad())
        fail("unreadable marker", file);
    return {buffer.data(), size_t(stream.gcount())};
}

// Empty only before the first commit. Never fall back to an arbitrary generation.
std::string current(const fs::path &root, IndexFormat format)
{
    const auto file   = root / "CURRENT";
    const auto status = fs::symlink_status(file);
    if (!fs::exists(status))
    {
        // A first build may be in flight or abandoned. Only publication consumes
        // CURRENT.next, so a generation without it means the pointer was lost.
        for (const auto &entry : fs::directory_iterator(root))
        {
            if (fs::is_directory(entry.symlink_status())
                && (validName(entry.path().filename().string(), IndexFormat::Faiss)
                    || validName(entry.path().filename().string(), IndexFormat::Dino)
                    || validName(entry.path().filename().string(), IndexFormat::Engine)
                    || validName(entry.path().filename().string(), IndexFormat::Portable))
                && !fs::exists(entry.path() / "CURRENT.next") && fs::exists(entry.path() / "LEASE"))
                fail("missing CURRENT for published generation", root);
        }
        return {};
    }
    const auto name = readMarker(file);
    if ((!validName(name, format) && !legacyDino(name, format))
        || !fs::is_directory(fs::symlink_status(root / name)))
        fail("invalid generation in", file);
    if (!legacyDino(name, format)
        && (!fs::is_regular_file(fs::symlink_status(root / name / "LEASE"))
            || fs::exists(fs::symlink_status(root / name / "CURRENT.next"))))
        fail("uncommitted generation in", file);
    return name;
}

// Only remove files owned by this format. Never traverse an unexpected subdirectory.
bool ownedFile(const fs::path &name, IndexFormat format)
{
    if (name == "LEASE" || name == "CURRENT.next" || name == "PREVIOUS")
        return true;
    if (format == IndexFormat::Engine)
        return name == "model.engine" || name == "model.manifest.json";
    if (format == IndexFormat::Portable)
        return name == "model.onnx" || name == "model.manifest.json";
    constexpr const char *faissFiles[]
        = {"index.faiss.features.tmp", "index.faiss.ivfdata", "index.faiss", "index.manifest.json"};
    constexpr const char *dinoFiles[]
        = {"index.json",        "checksums.json",     "views.npy",         "offsets.npy",
           "region_vectors.i8", "region_vectors.f32", "region_scales.f32", "region_meta.npy",
           "local_vectors.i8",  "local_vectors.f32",  "local_scales.f32",  "local_meta.npy"};
    const auto contains = [&](const auto &files)
    {
        return std::ranges::find(files, name) != std::end(files);
    };
    return format == IndexFormat::Dino ? contains(dinoFiles) : contains(faissFiles);
}

void discard(const fs::path &directory, IndexFormat format) noexcept
{
    try
    {
        if (!fs::is_directory(fs::symlink_status(directory)))
            return;
        std::vector<fs::path> files;
        for (const auto &entry : fs::directory_iterator(directory))
        {
            const auto name = entry.path().filename();
            if (!fs::is_regular_file(entry.symlink_status()) || !ownedFile(name, format))
                return;
            if (name != "LEASE" && name != "CURRENT.next")
                files.push_back(entry.path());
        }
        for (const auto &file : files) fs::remove(file);
        fs::remove(directory / "LEASE");
        fs::remove(directory / "CURRENT.next");
        fs::remove(directory);
    }
    catch (...)
    {
    } // A cleanup error must not affect the published index.
}
} // namespace

// Byte zero of LOCK serializes only resolution, reservation and publication.
// A shared LEASE per generation survives outside that critical section.
// Process exit releases both kinds of lock, including on abnormal termination.
class IndexGeneration::Lock
{
public:
    enum class Mode
    {
        Read,
        CreateRead,
        Write,
        TryReclaim
    };

    Lock(const fs::path &file, Mode mode)
    {
        const bool create    = mode == Mode::Write || mode == Mode::CreateRead;
        const bool exclusive = mode == Mode::Write || mode == Mode::TryReclaim;
        const bool attempt   = mode == Mode::TryReclaim;
#ifdef _WIN32
        handle_ = CreateFileW(file.c_str(), GENERIC_READ | (exclusive ? GENERIC_WRITE : 0),
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                              create ? OPEN_ALWAYS : OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle_ != INVALID_HANDLE_VALUE)
        {
            OVERLAPPED region{};
            if (LockFileEx(handle_,
                           (exclusive ? LOCKFILE_EXCLUSIVE_LOCK : 0) | (attempt ? LOCKFILE_FAIL_IMMEDIATELY : 0), 0, 1,
                           0, &region))
                return;
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
#else
        fd_ = ::open(file.c_str(), (exclusive ? O_RDWR : O_RDONLY) | (create ? O_CREAT : 0) | O_CLOEXEC | O_NOFOLLOW,
                     0666);
        if (fd_ >= 0)
        {
            while (::flock(fd_, (exclusive ? LOCK_EX : LOCK_SH) | (attempt ? LOCK_NB : 0)) != 0)
            {
                if (errno == EINTR)
                    continue;
                ::close(fd_);
                fd_ = -1;
                break;
            }
            if (fd_ >= 0)
                return;
        }
#endif
        if (!attempt)
            fail("cannot lock", file);
    }

    Lock(const Lock &)            = delete;
    Lock &operator=(const Lock &) = delete;
#ifdef _WIN32
    bool held() const noexcept
    {
        return handle_ != INVALID_HANDLE_VALUE;
    }

    ~Lock()
    {
        if (held())
        {
            OVERLAPPED region{};
            UnlockFileEx(handle_, 0, 1, 0, &region);
            CloseHandle(handle_);
        }
    }

private:
    HANDLE handle_{INVALID_HANDLE_VALUE};
#else
    bool held() const noexcept
    {
        return fd_ >= 0;
    }

    ~Lock()
    {
        if (held())
            ::close(fd_);
    }

private:
    int fd_{-1};
#endif
};

std::shared_ptr<IndexGeneration::Lock> IndexGeneration::lockBuild(const fs::path &root)
{
    ensureRoot(fs::absolute(root));
    return std::make_shared<Lock>(root / "BUILD", Lock::Mode::Write);
}

IndexGeneration::IndexGeneration(IndexFormat format)
    : format_(format)
{
}

std::shared_ptr<IndexGeneration> IndexGeneration::open(const fs::path &root, IndexFormat format)
{
    auto result = std::shared_ptr<IndexGeneration>(new IndexGeneration(format));
    if (format == IndexFormat::Faiss && fs::is_regular_file(root))
    {
        result->payload_ = root;
        return result;
    }
    const auto flat = [&]() -> std::shared_ptr<IndexGeneration>
    {
        if (format != IndexFormat::Dino)
            return {};
        if (fs::exists(root / "LEASE") || fs::exists(root / "CURRENT.next"))
            fail("open the index root, not a generation directory", root);
        result->payload_ = root / payloadName(format);
        return result;
    };
    const auto lock = root / "LOCK";
    if (!fs::exists(lock))
    {
        if (!fs::exists(root))
            return flat();
        const auto name = current(root, format);
        if (name.empty())
            return flat();
        if (legacyDino(name, format))
        {
            result->payload_ = root / name / payloadName(format);
            return result;
        }
        // A concurrent first commit may have created LOCK. Resolve again under it.
    }
    Lock       guard(lock, Lock::Mode::Read);
    const auto name = current(root, format);
    if (name.empty())
        return flat();
    const auto directory = root / name;
    if (!legacyDino(name, format))
        result->lease_ = std::make_unique<Lock>(directory / "LEASE", Lock::Mode::Read);
    result->payload_ = directory / payloadName(format);
    return result;
}

std::shared_ptr<IndexGeneration> IndexGeneration::stage(const fs::path &index, IndexFormat format)
{
    const auto root = fs::absolute(index);
    if (fs::is_regular_file(root))
        fail("flat index is read-only; rebuild at a new path", root);
    ensureRoot(root);
    Lock guard(root / "LOCK", Lock::Mode::Write);
    auto result       = std::shared_ptr<IndexGeneration>(new IndexGeneration(format));
    result->previous_ = current(root, format);
    // A crashed writer may have used the last available blocks or inodes.
    // Reclaim its unpublished data before reserving any space for the retry.
    result->reclaim(root, {});
    fs::path directory;
    do
    {
        directory = root / nextName(format);
    }
    while (!fs::create_directory(directory));
    result->payload_ = directory / payloadName(format);
    result->state_   = State::Writing;
    // Reserve before LEASE so even an exit in the first callback is distinguishable
    // from a committed generation whose CURRENT was later removed.
    if (!std::ofstream(directory / "CURRENT.next", std::ios::binary))
        fail("cannot reserve generation marker", directory);
    result->lease_ = std::make_unique<Lock>(directory / "LEASE", Lock::Mode::CreateRead);
    return result;
}

IndexGeneration::~IndexGeneration()
{
    if (state_ != State::Reader)
        discard(payload_.parent_path(), format_);
}

void IndexGeneration::seal()
{
    if (state_ != State::Writing)
        throw Exception(Status::INVALID_OPERATION, "Only a pending generation can be sealed");
    const auto directory = payload_.parent_path();
    const auto marker    = directory / "CURRENT.next";
    if (!fs::is_regular_file(fs::symlink_status(payload_)) || !fs::is_regular_file(fs::symlink_status(marker)))
        fail("incomplete candidate", directory);
    if (!previous_.empty())
    {
        std::ofstream previous(directory / "PREVIOUS", std::ios::binary);
        previous << previous_;
        previous.close();
        if (!previous)
            fail("cannot write predecessor", directory);
    }
    std::ofstream output(marker, std::ios::binary);
    output << directory.filename().string();
    output.close();
    if (!output)
        fail("cannot write marker", marker);

    for (const auto &entry : fs::directory_iterator(directory))
    {
        if (entry.path().filename() == "LEASE")
            continue;
        if (!fs::is_regular_file(entry.symlink_status()) || !flushPath(entry.path()))
            fail("cannot flush staged file", entry.path());
    }
#ifndef _WIN32
    if (!flushPath(directory) || !flushPath(directory.parent_path()))
        fail("cannot flush generation directory", directory);
#endif
    state_ = State::Sealed;
}

void IndexGeneration::publish()
{
    if (state_ != State::Sealed)
        throw Exception(Status::INVALID_OPERATION, "Only a sealed generation can be published");
    const auto directory   = payload_.parent_path();
    const auto root        = directory.parent_path();
    const auto marker      = directory / "CURRENT.next";
    const auto destination = root / "CURRENT";
    Lock       guard(root / "LOCK", Lock::Mode::Write);
    if (current(root, format_) != previous_)
        throw Exception(Status::INVALID_OPERATION, "Index generation changed during build");
    if (readMarker(marker) != directory.filename().string()
        || !fs::is_regular_file(fs::symlink_status(directory / "LEASE"))
        || !fs::is_regular_file(fs::symlink_status(payload_)))
        fail("invalid sealed generation", directory);
#ifdef _WIN32
    if (!MoveFileExW(marker.c_str(), destination.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        fail("cannot publish generation", root);
#else
    std::error_code ec;
    fs::rename(marker, destination, ec);
    if (ec)
        fail("cannot publish generation", root);
#endif
    state_ = State::Reader;

    // Nothing after the commit point may report a failed publish.
#ifndef _WIN32
    // The rename installed CURRENT in the root and removed CURRENT.next
    // from the generation. Persist both directory changes before cleanup.
    if (!flushPath(root) || !flushPath(directory))
        return; // Keep recovery files if durability of the directory change is uncertain.
#endif
    reclaim(root, directory);
}

// The caller holds BUILD for its own key. Never block on a second key while
// trimming: another process can be doing exactly the same thing in reverse.
void IndexGeneration::trimCache(std::uintmax_t budget) const noexcept
{
    if ((format_ != IndexFormat::Engine && format_ != IndexFormat::Portable) || state_ != State::Reader)
        return;
    struct Candidate
    {
        fs::path           directory;
        fs::file_time_type used;
        std::uintmax_t     bytes;
    };
    try
    {
        const auto active = payload_.parent_path();
        const auto owner  = active.parent_path();
        fs::last_write_time(owner / "BUILD", fs::file_time_type::clock::now());
        std::vector<Candidate> candidates;
        std::uintmax_t total = 0;
        for (const auto &item : fs::directory_iterator(owner.parent_path()))
        {
            const auto &root = item.path();
            const auto key = root.filename().string();
            if (!key.starts_with("entry-") || key.size() <= 6 || key.find_first_not_of("0123456789", 6) != std::string::npos
                || !fs::is_directory(item.symlink_status()))
                continue;
            std::error_code ec;
            if (!fs::is_regular_file(fs::symlink_status(root / "BUILD", ec))
                || !fs::is_regular_file(fs::symlink_status(root / "LOCK", ec)))
                continue;
            const auto used = fs::last_write_time(root / "BUILD");
            for (const auto &entry : fs::directory_iterator(root))
            {
                const auto &dir = entry.path();
                if (!validName(dir.filename().string(), format_) || !fs::is_directory(entry.symlink_status())
                    || !fs::is_regular_file(fs::symlink_status(dir / payloadName(format_), ec)))
                    continue;
                const auto bytes = fs::file_size(dir / payloadName(format_));
                total += bytes;
                if (dir != active)
                    candidates.push_back({dir, used, bytes});
            }
        }
        if (total <= budget)
            return;
        std::ranges::sort(candidates, {}, &Candidate::used);
        for (const auto &[dir, used, bytes] : candidates)
        {
            if (total <= budget)
                break;
            const auto root = dir.parent_path();
            std::unique_ptr<Lock> writer;
            if (root != owner)
            {
                writer = std::make_unique<Lock>(root / "BUILD", Lock::Mode::TryReclaim);
                if (!writer->held() || fs::last_write_time(root / "BUILD") != used)
                    continue;
            }
            Lock guard(root / "LOCK", Lock::Mode::TryReclaim);
            if (!guard.held() || !fs::is_directory(fs::symlink_status(dir)))
                continue;
            Lock lease(dir / "LEASE", Lock::Mode::TryReclaim);
            if (!lease.held() || !std::ranges::all_of(fs::directory_iterator(dir), [&](const auto &entry) {
                    return fs::is_regular_file(entry.symlink_status()) && ownedFile(entry.path().filename(), format_);
                }))
                continue;
            if (current(root, format_) == dir.filename().string())
            {
                // Keep CURRENT valid until all older committed generations are gone.
                // An interrupted removal then looks like an abandoned first build.
                if (std::ranges::any_of(fs::directory_iterator(root), [&](const auto &entry) {
                        return entry.path() != dir && validName(entry.path().filename().string(), format_)
                            && fs::is_directory(entry.symlink_status()) && !fs::exists(entry.path() / "CURRENT.next");
                    }))
                    continue;
                fs::rename(root / "CURRENT", dir / "CURRENT.next");
            }
            discard(dir, format_);
            if (!fs::exists(dir))
                total -= bytes;
        }
    }
    catch (...)
    {
        // A concurrent removal or unavailable directory may defer trimming to the next access.
    }
}

// Both callers hold the root writer lock. Before publication only abandoned
// candidates are eligible. After publication also retire unpinned older versions.
void IndexGeneration::reclaim(const fs::path &root, const fs::path &published) const noexcept
{
    try
    {
        for (const auto &entry : fs::directory_iterator(root))
        {
            const auto name = entry.path().filename().string();
            if (!validName(name, format_) || name == previous_ || entry.path() == published
                || !fs::is_directory(entry.symlink_status()))
                continue;
            std::error_code ec;
            if (published.empty() && !fs::is_regular_file(fs::symlink_status(entry.path() / "CURRENT.next", ec)))
                continue;
            const auto lease = entry.path() / "LEASE";
            if (!fs::is_regular_file(fs::symlink_status(lease, ec)))
                continue;
            Lock unused(lease, Lock::Mode::TryReclaim);
            if (unused.held())
                discard(entry.path(), format_);
        }
    }
    catch (...)
    {
    } // Cleanup is best effort. Never invalidate a commit or fail a build for it.
}

} // namespace irt::internal
