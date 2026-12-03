#include <inferrt/util/CheckError.hpp>

#include <cstdarg>
#include <sstream>

namespace irt::util {

namespace detail {

const char *GetCheckMessage(char *buf, int bufsize)
{
    // NVCV_ASSERT(buf != nullptr);
    (void)buf;
    (void)bufsize;

    return "";
}

char *GetCheckMessage(char *buf, int bufsize, const char *fmt, ...)
{
    // NVCV_ASSERT(buf != nullptr);
    // NVCV_ASSERT(fmt != nullptr);

    va_list va;
    va_start(va, fmt);

    vsnprintf(buf, bufsize - 1, fmt, va);

    va_end(va);

    return buf;
}

std::string FormatErrorMessage(const std::string_view &errname, const std::string_view &callstr,
                                const std::string_view &msg)
{
    // TODO: avoid heap memory allocation here
    std::ostringstream ss;
    ss << "[ ";

    // 如果有完整的调用语句，直接打印完整语句（包括参数）
    if (!callstr.empty())
    {
        ss << callstr << " - ";
    }

    ss << errname << " ]: ";
    if (!msg.empty())
    {
        ss << msg;
    }

    return ss.str();
}

} // namespace detail


} // namespace irt::util