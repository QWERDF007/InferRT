#pragma once

/**
 * @file DinoProfile.hpp
 * @brief DINO profile validation and serialization.
 */

#include <inferrt/features/DinoRegionSearch.hpp>

#include <string>

namespace irt::features::priv {

/**
 * @brief 每候选空间峰值的硬上限。
 *
 * 峰值在滑动过程中按行独立收集，行内用定长数组承载，因此上限必须是编译期常量；profile 超出该值
 * 会被拒绝，而不是被静默截断。
 */
constexpr int kDinoMaxPeaksPerCandidate = 8;


/** @brief Validate semantic configuration; throws irt::Exception on invalid values. */
void dinoValidateConfig(const DinoRegionSearchConfig &config);

/** @brief Resolve encoder raster edge from patch size. */
int dinoResolveEncoderEdge(const DinoRegionSearchConfig &config, int patch_size);

/** @brief 计算补全刚体模板使用的验证槽位数量。 */
INFERRT_FEATURES_API size_t dinoSelectVerificationSlots(size_t sparse_count, size_t rigid_count, size_t max_peaks,
                                                        size_t budget) noexcept;

} // namespace irt::features::priv
