#include "GenerationSync.hpp"

#include <IndexGeneration.hpp>
#include <inferrt/core/Exception.hpp>

#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <sys/stat.h>

namespace fs = std::filesystem;
using irt::internal::IndexFormat;
using irt::internal::IndexGeneration;

namespace {
fs::path failDirectory;
fs::path pendingMarker;

void require(bool condition, const char *message)
{
    if (!condition)
        throw std::runtime_error(message);
}

const fs::path root = "nested/index/sync-store";
constexpr auto format = IndexFormat::Faiss;

auto prepare(const char *value)
{
    auto writer = IndexGeneration::stage(root, format);
    std::ofstream stream(writer->payload());
    stream << value;
    stream.close();
    require(bool(stream), "payload write failed");
    writer->seal();
    return writer;
}

std::string readCurrent()
{
    auto reader = IndexGeneration::open(root, format);
    require(reader && reader->leased(), "no committed generation");
    std::string value;
    std::ifstream stream(reader->payload());
    std::getline(stream, value);
    require(stream.eof() && !stream.fail(), "unreadable generation");
    return value;
}
} // namespace

extern "C" int __real_fsync(int fd);
extern "C" int __wrap_fsync(int fd);

extern "C" int __wrap_fsync(int fd)
{
    if (!pendingMarker.empty())
    {
        struct stat marker{};
        std::_Exit(stat(pendingMarker.c_str(), &marker) == -1 && errno == ENOENT ? 75 : 76);
    }
    struct stat info{}, target{};
    if (!failDirectory.empty() && stat(failDirectory.c_str(), &target) == 0 && fstat(fd, &info) == 0
        && info.st_dev == target.st_dev && info.st_ino == target.st_ino)
    {
        failDirectory.clear();
        errno = EIO;
        return -1;
    }
    return __real_fsync(fd);
}

void checkSync(std::string_view mode)
{
    if (mode == "sync-create" || mode == "sync-cache")
    {
        require(fs::create_directory(mode), "expected a fresh test directory");
        fs::current_path(mode);
        const auto build = [mode] {
            std::shared_ptr<IndexGeneration::Lock> lock;
            if (mode == "sync-cache")
                lock = IndexGeneration::lockBuild(fs::absolute(root));
            prepare("first")->publish();
        };
        for (const auto *parent : {".", "nested", "nested/index"})
        {
            for (int attempt = 0; attempt < 2; ++attempt)
            {
                failDirectory = parent;
                try
                {
                    build();
                    throw std::runtime_error("published without persisting a parent directory");
                }
                catch (const irt::Exception &)
                {
                    require(failDirectory.empty() && !fs::exists(root / "CURRENT"), "unexpected first publication failure");
                }
            }
        }
        build();
        require(readCurrent() == "first", "first publication retry failed");
        return;
    }
    if (mode == "sync-first")
    {
        require(!fs::exists(root), "expected a fresh store");
        prepare("new")->publish();
        std::_Exit(75);
    }
    if (mode == "sync-init")
    {
        require(!fs::exists(root), "expected a fresh store");
        prepare("old")->publish();
        return;
    }
    if (mode == "sync-before" || mode == "sync-renamed" || mode == "sync-after")
    {
        require(readCurrent() == "old", "expected previous payload");
        auto writer = prepare("new");
        if (mode == "sync-before")
            std::_Exit(75);
        if (mode == "sync-renamed")
            pendingMarker = writer->payload().parent_path() / "CURRENT.next";
        writer->publish();
        require(pendingMarker.empty(), "missing post-rename sync");
        std::_Exit(75);
    }
    if (mode == "sync-old" || mode == "sync-either" || mode == "sync-new")
    {
        const auto value = readCurrent();
        std::cout << "Recovered payload: " << value << '\n';
        require((value == "old" && mode != "sync-new") || (value == "new" && mode != "sync-old"),
                "unexpected recovered payload");
        prepare("retry")->publish();
        require(readCurrent() == "retry", "recovered store cannot commit");
        return;
    }
    require(mode == "sync-source" || mode == "sync-destination", "unknown sync mode");
    require(fs::create_directory(mode), "expected a fresh test directory");
    fs::current_path(mode);
    require(!fs::exists(root), "expected fresh sync workspace");
    auto first = prepare("first");
    const auto backup = first->payload();
    first->publish();
    first.reset();
    prepare("old")->publish();
    require(fs::exists(backup), "expected a previous generation");
    auto writer = prepare("new");
    failDirectory = mode == "sync-source" ? writer->payload().parent_path() : root;
    writer->publish();
    require(readCurrent() == "new", "post-commit failure hid the new generation");
    require(fs::exists(backup), "reclaimed backup after incomplete directory sync");
    require(failDirectory.empty(), "directory sync failure was not exercised");
    prepare("retry")->publish();
    require(!fs::exists(backup), "later commit did not resume reclamation");
}
