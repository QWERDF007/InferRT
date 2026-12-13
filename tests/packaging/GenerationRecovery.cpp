#ifdef INFERRT_TEST_SYNC
#    include "GenerationSync.hpp"
#endif

#include <IndexGeneration.hpp>
#include <inferrt/core/Exception.hpp>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using irt::internal::IndexFormat;
using irt::internal::IndexGeneration;

namespace {
void require(bool ok, const char *message)
{
    if (!ok)
        throw std::runtime_error(message);
}

template<class Operation>
void mustReject(Operation operation, const char *message)
{
    try
    {
        operation();
    }
    catch (const irt::Exception &)
    {
        return;
    }
    throw std::runtime_error(message);
}

void write(const fs::path &path, std::string_view value)
{
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << value;
    out.close();
}

std::string read(const fs::path &path)
{
    std::string text;
    require(bool(std::ifstream(path, std::ios::binary) >> text), "unreadable payload");
    return text;
}

void check(const fs::path &root, IndexFormat format, std::string_view expected)
{
    auto current = IndexGeneration::open(root, format);
    require(current && current->leased() && read(current->payload()) == expected, "wrong published payload");
}

void noCandidate(const fs::path &root)
{
    for (const auto &item : fs::directory_iterator(root))
        if (item.is_directory())
            require(!fs::exists(item.path() / "CURRENT.next"), "abandoned candidate retained");
}

void fill(const fs::path &file)
{
    // This mode is opt-in and writes at most 2 MiB on a private 1 MiB tmpfs.
    const auto root = file.parent_path();
    require(fs::space(root).capacity == 1024 * 1024, "expected a capped test filesystem");
    std::ofstream out(file, std::ios::binary);
    out << std::string(2 * 1024 * 1024, 'x');
    out.close();
    require(!out && fs::space(root).available == 0, "volume did not fill");
}

void diskFull(const fs::path &root, IndexFormat format)
{
    auto candidate = IndexGeneration::stage(root, format);
    const auto payload = candidate->payload();
    write(payload, "new");
    const auto filler = payload.parent_path() / "fill";
    fill(filler);
    mustReject([&] { candidate->seal(); }, "seal accepted a failed metadata write");
    check(root, format, "good");
    fs::remove(filler);
    mustReject([&] { candidate->publish(); }, "failed seal was publishable");
    candidate.reset();
    noCandidate(root);
    check(root, format, "good");
}
} // namespace

int main(int argc, char **argv) try
{
    require(argc >= 2, "expected a mode");
    const std::string_view mode = argv[1];
#ifdef INFERRT_TEST_SYNC
    if (mode.starts_with("sync-"))
    {
        checkSync(mode);
        return 0;
    }
#endif
    const bool singleStore = mode == "full-exit" || mode == "full-resume";
    require(argc == (singleStore ? 3 : 2), "invalid store selection");
    std::vector<std::shared_ptr<IndexGeneration>> pending;
    for (auto format : {IndexFormat::Faiss, IndexFormat::Dino, IndexFormat::Engine, IndexFormat::Portable})
    {
        const auto root = fs::absolute("store-" + std::to_string(static_cast<int>(format)));
        if (singleStore && root.filename() != argv[2])
            continue;
        if (mode == "init")
        {
            require(!fs::exists(root), "expected new root");
            auto first = IndexGeneration::stage(root, format);
            write(first->payload(), "old");
            first->seal();
            first->publish();
        }
        else if (mode == "interrupt")
        {
            auto candidate = IndexGeneration::stage(root, format);
            write(candidate->payload(), "interrupted");
            candidate->seal();
            pending.push_back(std::move(candidate));
        }
        else if (mode == "resume")
        {
            auto old = IndexGeneration::open(root, format);
            require(old && read(old->payload()) == "old", "crash displaced old payload");
            mustReject([&] { old->seal(); }, "reader could rewrite the published marker");
            auto next = IndexGeneration::stage(root, format);
            write(next->payload(), "good");
            next->seal();
            next->publish();
            require(read(old->payload()) == "old", "pinned reader lost its payload");
            noCandidate(root);
            check(root, format, "good");
        }
        else if (mode == "full")
            diskFull(root, format);
        else if (mode == "full-exit")
        {
            auto next = IndexGeneration::stage(root, format);
            fill(next->payload());
            std::_Exit(74);
        }
        else if (mode == "full-resume")
        {
            require(fs::space(root).available == 0, "expected an abandoned full volume");
            check(root, format, "good");
            // A retry must recover enough space before creating a new generation.
            auto next = IndexGeneration::stage(root, format);
            write(next->payload(), "good");
            next->seal();
            next->publish();
            noCandidate(root);
            check(root, format, "good");
            return 0;
        }
        else if (mode == "invalid")
        {
            auto next = IndexGeneration::stage(root, format);
            write(next->payload(), "invalid");
            mustReject([&] { next->publish(); }, "unsealed candidate was publishable");
            next->seal();
            mustReject([&] { next->seal(); }, "duplicate seal accepted");
            write(next->payload().parent_path() / "CURRENT.next", "broken");
            mustReject([&] { next->publish(); }, "corrupt pointer was publishable");
            check(root, format, "good");
        }
        else if (mode == "reopen")
        {
            noCandidate(root);
            check(root, format, "good");
            auto next = IndexGeneration::stage(root, format);
            mustReject([&] { next->seal(); }, "missing payload accepted");
            write(next->payload(), "latest");
            next->seal();
            fs::remove(next->payload());
            mustReject([&] { next->publish(); }, "missing sealed payload accepted");
            check(root, format, "good");
        }
        else
            throw std::runtime_error("unknown mode");
    }
    require(!singleStore, "unknown store");
    if (mode == "interrupt")
        std::_Exit(73);
    return 0;
}
catch (const std::exception &error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
