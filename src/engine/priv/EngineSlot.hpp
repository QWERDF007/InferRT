#pragma once

#include "EngineTypes.hpp"
#include "EngineRuntimePlan.hpp"

#include <inferrt/engine/InferenceEngine.hpp>

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace irt::engine::priv {

inline void validateDeviceMemoryBudget(const size_t limit, const size_t session_bytes, const size_t arena_bytes)
{
    if (limit && (session_bytes > limit || arena_bytes > limit - session_bytes))
        throw irt::Exception(irt::Status::ERROR_OUT_OF_MEMORY,
                             "Device memory budget %zu exceeded (sessions %zu, arenas %zu bytes)",
                             limit, session_bytes, arena_bytes);
}

void initializeEngineSlot(Slot &slot, const EngineConfig &config,
                          const std::shared_ptr<const PipelinePlan> &pipeline,
                          int fixed_batch_size,
                          size_t &device_arena_bytes,
                          std::unordered_map<int, size_t> &device_arena_bytes_by_device, size_t reserved_activation_bytes);

} // namespace irt::engine::priv
