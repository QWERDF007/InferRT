#pragma once

#include "WeightLoader.hpp"

#include <cstdint>
#include <istream>

namespace irt::model::priv
{
LoadedWeights readSafetensors(std::istream &input, uint64_t file_size);
} // namespace irt::model::priv
