#include <inferrt/util/FileManifest.hpp>

#include "JsonHelpers.hpp"
#include "Fnv1a.hpp"

#include <array>
#include <fstream>
#include <chrono>
#include <inferrt/core/Exception.hpp>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <sstream>


namespace fs = std::filesystem;

namespace irt::util {
namespace {

std::string normalizeExtension(std::string_view extension)
{
    if (extension.empty())
    {
        return {};
    }

    std::string normalized(extension);
    if (normalized.front() != '.')
    {
        normalized.insert(normalized.begin(), '.');
    }
    return normalized;
}

} // namespace

std::string fileChecksum(const fs::path &path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot open file: %s", path.string().c_str());
    std::array<char, 65536> buffer;
    internal::Fnv1a64 hash;
    while (in.read(buffer.data(), buffer.size()) || in.gcount())
        hash.update({buffer.data(), static_cast<size_t>(in.gcount())});
    if (!in.eof())
        throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot read file: %s", path.string().c_str());
    return std::to_string(hash.value());
}

FileStamp readFileStamp(const fs::path &path)
{
    std::error_code ec;
    const auto size = fs::file_size(path, ec);
    if (!ec)
    {
        const auto modified = fs::last_write_time(path, ec);
        if (!ec) return {size, modified};
    }
    throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot stat %s: %s", path.string().c_str(), ec.message().c_str());
}

std::string timestampFileStem()
{
    const auto now       = std::chrono::system_clock::now();
    const auto seconds   = std::chrono::time_point_cast<std::chrono::seconds>(now);
    const auto millis    = std::chrono::duration_cast<std::chrono::milliseconds>(now - seconds).count();
    const auto time_tnow = std::chrono::system_clock::to_time_t(now);

    std::tm local_time{};
#if defined(_WIN32)
    localtime_s(&local_time, &time_tnow);
#else
    localtime_r(&time_tnow, &local_time);
#endif

    std::ostringstream stream;
    stream << std::put_time(&local_time, "%Y%m%d_%H%M%S") << '_' << std::setw(3) << std::setfill('0') << millis;
    return stream.str();
}

fs::path manifestPathForDataFile(const fs::path &data_path)
{
    auto manifest_path = data_path;
    manifest_path.replace_extension(".manifest.json");
    return manifest_path;
}

fs::path ensureFileExtension(const fs::path &path, std::string_view expected_extension)
{
    const auto extension = normalizeExtension(expected_extension);
    if (path.empty() || extension.empty())
    {
        return path;
    }

    auto with_extension = path;
    if (with_extension.extension() != extension)
    {
        with_extension.replace_extension(extension);
    }
    return with_extension;
}

fs::path resolveOutputFilePath(const fs::path &requested_path, const fs::path &default_directory,
                               std::string_view expected_extension)
{
    const auto extension = normalizeExtension(expected_extension);
    std::error_code ec;
    const bool requested_is_directory = !requested_path.empty() && fs::is_directory(requested_path, ec);
    if (requested_path.empty() || !requested_path.has_filename() || requested_is_directory)
    {
        const fs::path directory = requested_path.empty()
                                     ? (default_directory.empty() ? fs::current_path() : default_directory)
                                     : requested_path;
        return directory / (timestampFileStem() + extension);
    }

    return ensureFileExtension(requested_path, extension);
}

fs::path deriveOutputFilePathFromSource(const fs::path &source_path, std::string_view expected_extension)
{
    const auto extension = normalizeExtension(expected_extension);
    if (source_path.empty() || !source_path.has_stem())
    {
        return fs::current_path() / (timestampFileStem() + extension);
    }

    auto output_path = source_path;
    output_path.replace_extension(extension);
    return output_path;
}

void writeJsonManifest(const fs::path &path, const ManifestEntries &entries)
{
    rapidjson::Document doc(rapidjson::kObjectType);
    auto &allocator = doc.GetAllocator();
    for (const auto &[key, value] : entries)
    {
        doc.AddMember(rapidjson::Value(key.data(), static_cast<rapidjson::SizeType>(key.size()), allocator),
                      rapidjson::Value(value.data(), static_cast<rapidjson::SizeType>(value.size()), allocator), allocator);
    }
    internal::json::writeJsonFile(path, doc);
}

ManifestMap loadJsonManifest(const fs::path &path)
{
    std::error_code ec;
    const bool present = fs::exists(path, ec);
    if (ec) throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot access manifest %s: %s", path.string().c_str(), ec.message().c_str());
    if (!present) return {};
    const auto doc = internal::json::parseJsonFile(path);
    if (!doc.IsObject()) throw Exception(Status::ERROR_INVALID_ARGUMENT, "Expected manifest object: %s", path.string().c_str());
    ManifestMap manifest;
    for (const auto &member : doc.GetObject())
    {
        if (!member.value.IsString()) throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid manifest field %s in %s", member.name.GetString(), path.string().c_str());
        manifest.emplace(std::string(member.name.GetString(), member.name.GetStringLength()),
                         std::string(member.value.GetString(), member.value.GetStringLength()));
    }
    return manifest;
}

std::string manifestValue(const ManifestMap &manifest, const std::string &key)
{
    const auto it = manifest.find(key);
    return it == manifest.end() ? std::string{} : it->second;
}

bool manifestHasValue(const ManifestMap &manifest, const std::string &key)
{
    return manifest.find(key) != manifest.end();
}

bool manifestValueEquals(const ManifestMap &manifest, const std::string &key, const std::string &expected)
{
    const auto it = manifest.find(key);
    return it != manifest.end() && it->second == expected;
}

bool manifestMatches(const ManifestMap &manifest, const ManifestEntries &expected)
{
    for (const auto &[key, value] : expected)
    {
        if (!manifestValueEquals(manifest, key, value))
        {
            return false;
        }
    }
    return true;
}

} // namespace irt::util
