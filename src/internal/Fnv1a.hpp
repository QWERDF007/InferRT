#pragma once

#include <cstdint>
#include <string_view>

namespace irt::internal {

// Incremental FNV-1a for persisted content identities. Byte order is supplied by the caller.
class Fnv1a64
{
public:
    void update(std::string_view bytes) noexcept
    {
        for (unsigned char byte : bytes)
            value_ = (value_ ^ byte) * 1099511628211ULL;
    }

    uint64_t value() const noexcept
    {
        return value_;
    }

private:
    uint64_t value_{14695981039346656037ULL};
};

} // namespace irt::internal
