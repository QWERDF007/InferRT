#pragma once

/**
 * @file DinoByteLruCache.hpp
 * @brief 共享字节预算线程安全 LRU 缓存模板（P2-24）。
 */

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

namespace irt::features::priv {

template<class Value>
class DinoByteLruCache final
{
public:
    explicit DinoByteLruCache(const uint64_t budget_bytes) noexcept
        : budget_bytes_(budget_bytes)
    {
    }

    std::shared_ptr<const Value> find(const std::string &key)
    {
        std::lock_guard lock(mutex_);
        const auto      it = entries_.find(key);
        if (it == entries_.end())
        {
            ++misses_;
            return nullptr;
        }
        order_.splice(order_.begin(), order_, it->second.order);
        ++hits_;
        return it->second.value;
    }

    void insert(const std::string &key, std::shared_ptr<const Value> value, const uint64_t item_bytes)
    {
        if (value == nullptr || item_bytes > budget_bytes_)
        {
            return;
        }

        std::lock_guard lock(mutex_);
        const auto      existing = entries_.find(key);
        if (existing != entries_.end())
        {
            order_.erase(existing->second.order);
            bytes_ -= existing->second.bytes;
            entries_.erase(existing);
        }

        order_.push_front(key);
        entries_.emplace(key, Entry{std::move(value), item_bytes, order_.begin()});
        bytes_ += item_bytes;
        evictLocked();
    }

    size_t hits() const noexcept
    {
        std::lock_guard lock(mutex_);
        return hits_;
    }

    size_t misses() const noexcept
    {
        std::lock_guard lock(mutex_);
        return misses_;
    }

    uint64_t bytes() const noexcept
    {
        std::lock_guard lock(mutex_);
        return bytes_;
    }

    uint64_t budgetBytes() const noexcept
    {
        return budget_bytes_;
    }

private:
    void evictLocked()
    {
        while (bytes_ > budget_bytes_ && !order_.empty())
        {
            const auto &victim = order_.back();
            const auto  it     = entries_.find(victim);
            if (it != entries_.end())
            {
                bytes_ -= it->second.bytes;
                entries_.erase(it);
            }
            order_.pop_back();
        }
    }

    struct Entry
    {
        std::shared_ptr<const Value>     value{};
        uint64_t                         bytes{0};
        std::list<std::string>::iterator order{};
    };

    const uint64_t                         budget_bytes_{0};
    mutable std::mutex                     mutex_{};
    uint64_t                               bytes_{0};
    size_t                                 hits_{0};
    size_t                                 misses_{0};
    std::list<std::string>                 order_{};
    std::unordered_map<std::string, Entry> entries_{};
};

} // namespace irt::features::priv
