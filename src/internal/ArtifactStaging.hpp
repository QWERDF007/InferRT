#pragma once

#include <inferrt/core/Exception.hpp>

#include <filesystem>
#include <fstream>
#include <random>

namespace irt::internal {

// Each writer owns a private directory beside the destination. Never truncate a sibling .tmp.
class ArtifactStaging
{
public:
    explicit ArtifactStaging(const std::filesystem::path &parent)
    {
        if (!parent.empty())
            std::filesystem::create_directories(parent);
        std::random_device random;
        do
        {
            dir_     = parent / (".inferrt-stage-" + std::to_string(random()));
            data     = dir_ / "data.engine";
            manifest = dir_ / "data.manifest.json";
        }
        while (!std::filesystem::create_directory(dir_));
    }

    ArtifactStaging(const ArtifactStaging &)            = delete;
    ArtifactStaging &operator=(const ArtifactStaging &) = delete;

    ~ArtifactStaging()
    {
        std::error_code ec;
        std::filesystem::remove(data, ec);
        std::filesystem::remove(manifest, ec);
        std::filesystem::remove(dir_, ec);
    }

    template<class Write>
    void write(Write emit) const
    {
        std::ofstream out(data, std::ios::binary);
        if (!out)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot open staged file");
        emit(out);
        out.close();
        if (!out)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot finish staged file");
    }

    static void publish(const std::filesystem::path &source, const std::filesystem::path &target)
    {
        std::error_code ec;
        std::filesystem::rename(source, target, ec);
        if (ec)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot publish %s: %s", target.string().c_str(),
                            ec.message().c_str());
    }

    std::filesystem::path data, manifest;

private:
    std::filesystem::path dir_;
};

} // namespace irt::internal
