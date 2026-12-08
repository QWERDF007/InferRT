#pragma once

/**
 * @file RoiFeature.hpp
 * @brief ROI 特征提取共用的数据结构与配置。
 */

#include <inferrt/features/FeatureConfig.hpp>

#include <cstdint>
#include <filesystem>
#include <vector>

namespace irt::features {

/// 默认 ROI 特征模型名称。
inline constexpr const char *kDefaultRoiFeatureModelName = "dinov3_vits16";

/// 默认 ROI 特征张量名称。
inline constexpr const char *kDefaultRoiFeatureName = "x_norm_patchtokens";

/**
 * @brief 原图像素坐标系下的 ROI 框。
 */
struct RoiFeatureBox
{
    float x1{0.0f}; ///< 左上角 x 坐标。
    float y1{0.0f}; ///< 左上角 y 坐标。
    float x2{0.0f}; ///< 右下角 x 坐标。
    float y2{0.0f}; ///< 右下角 y 坐标。
};

/**
 * @brief ROI 特征提取输入条目。
 */
struct RoiFeaturePoint { float x{0}, y{0}; };

struct RoiFeatureItem
{
    int64_t               roi_id{0};  ///< 调用方提供的 ROI 唯一 ID。
    std::filesystem::path image_path; ///< ROI 所属图像路径。
    RoiFeatureBox         roi;        ///< 原图坐标系下的 ROI。
    // Empty: rectangle roi. Nonempty: polygon is authoritative; bbox is derived.
    std::vector<RoiFeaturePoint> polygon;
};

struct RoiFeatureWorkStats {
    bool available{false}; // True when semantic feature extraction has run on this instance.
    size_t decoded_images{0};
    size_t encoded_views{0};
    size_t forward_batches{0};
};


/**
 * @brief ROI 语义裁剪与模型特征提取共用配置。
 */
struct RoiFeatureConfig : public FeatureExtractionConfig
{
    RoiFeatureConfig()
    {
        model_name   = kDefaultRoiFeatureModelName;
        feature_name = kDefaultRoiFeatureName;
    }

    int patch_size{16};                     // DINOv2: 14; DINOv3: 16.
    float crop_margin{0.05f};               // Fraction per side in original coordinates.
    float background_keep{1.0f};            // 1=natural context; .25 is an optional ablation.
    float spatial_weight{0.0f};             // 0 => D; >0 => 5D. Same setting for all ROIs.
    int max_detail_views{0};                // 0 default; 2 or 3 adds bounded narrow-ROI views.
    float detail_weight{0.25f};

};

} // namespace irt::features
