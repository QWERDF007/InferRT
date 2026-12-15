#pragma once

#include <inferrt/core/Exception.hpp>
#include <rapidjson/document.h>
#include <rapidjson/error/en.h>
#include <rapidjson/prettywriter.h>
#include <rapidjson/stringbuffer.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>

namespace irt::internal::json {

inline rapidjson::Document parseJsonString(std::string_view text, const char *context)
{
    rapidjson::Document doc;
    doc.Parse(text.data(), text.size());
    if (doc.HasParseError())
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "%s at byte %zu: %s", context, doc.GetErrorOffset(),
                        rapidjson::GetParseError_En(doc.GetParseError()));
    return doc;
}

inline rapidjson::Document parseJsonFile(const std::filesystem::path &path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input) throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot read %s", path.string().c_str());
    const std::string text{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    return parseJsonString(text, path.string().c_str());
}

inline std::string dumpJson(const rapidjson::Value &value)
{
    rapidjson::StringBuffer buffer;
    rapidjson::PrettyWriter<rapidjson::StringBuffer> writer(buffer);
    writer.SetIndent(' ', 2);
    value.Accept(writer);
    return {buffer.GetString(), buffer.GetSize()};
}

inline void writeJsonFile(const std::filesystem::path &path, const rapidjson::Value &value)
{
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
    static std::atomic<uint64_t> counter{0};
    const uint64_t               seq = counter.fetch_add(1, std::memory_order_relaxed);
    const std::filesystem::path  tmp = path.string() + ".tmp." + std::to_string(seq);
    const std::string            body = dumpJson(value);
    {
        std::ofstream output(tmp, std::ios::binary | std::ios::trunc);
        if (!output)
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot open temp JSON file %s", tmp.string().c_str());
        output.write(body.data(), static_cast<std::streamsize>(body.size()));
        output.put('\n');
        output.flush();
        if (!output)
        {
            std::error_code ec;
            output.close();
            std::filesystem::remove(tmp, ec);
            throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot write %s", tmp.string().c_str());
        }
    }
    std::error_code rename_ec;
    std::filesystem::rename(tmp, path, rename_ec);
    if (rename_ec)
    {
        std::error_code cleanup_ec;
        std::filesystem::remove(tmp, cleanup_ec);
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Cannot atomically replace %s: %s",
                        path.string().c_str(), rename_ec.message().c_str());
    }
}

} // namespace irt::internal::json
