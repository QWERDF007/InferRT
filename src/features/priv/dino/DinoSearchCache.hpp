#pragma once

#include "DinoFeatureCache.hpp"
#include "DinoIndexStore.hpp"
#include "DinoIngest.hpp"

namespace irt::features::priv {

// A search holds this generation through the last resolver/progress callback.
struct DinoSearchSnapshot final
{
    explicit DinoSearchSnapshot(const std::filesystem::path &root);

    DinoIndexReader      reader;
    DinoImageCache       images;
    DinoFeatureGridCache features;
};

} // namespace irt::features::priv
