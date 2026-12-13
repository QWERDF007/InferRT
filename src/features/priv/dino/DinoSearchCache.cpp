#include "DinoSearchCache.hpp"

namespace irt::features::priv {

DinoSearchSnapshot::DinoSearchSnapshot(const std::filesystem::path &root)
    : reader(root)
    , images(256ULL * 1024 * 1024)
    , features(256ULL * 1024 * 1024)
{
}

} // namespace irt::features::priv
