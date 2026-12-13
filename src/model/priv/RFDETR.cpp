#include "RFDETR.hpp"

#include <inferrt/model/ModelFactory.h>

namespace irt::model {
namespace {
constexpr int kDefaultImageSize     = 224;
constexpr int kRFDETRDefaultClasses = 90;

bool usesDefaultImageNetInputShape(const IModelConfig &config)
{
    if (config.inputShapes().size() != 1)
    {
        return false;
    }
    const auto &shape = config.inputShape();
    return shape.rank() == 4 && shape[0] == 1 && shape[1] == 3 && shape[2] == kDefaultImageSize
        && shape[3] == kDefaultImageSize;
}

RFDETRSpec makeDetectionSpec(const char *display_name, int resolution, int patch_size, int num_windows, int encoder_dim,
                             int encoder_heads, int hidden_dim, int decoder_layers, int self_heads, int cross_heads,
                             int deform_points, std::vector<int> out_features,
                             std::vector<std::string> projector_scales, int num_queries = 300, int num_select = 300,
                             bool lite_refpoint_refine = true)
{
    return {display_name,
            resolution,
            patch_size,
            num_windows,
            encoder_dim,
            encoder_heads,
            hidden_dim,
            decoder_layers,
            self_heads,
            cross_heads,
            deform_points,
            num_queries,
            num_select,
            std::move(out_features),
            std::move(projector_scales),
            false,
            lite_refpoint_refine};
}

/**
 * @brief 生成 RF-DETR 实例分割模型规格。
 */
RFDETRSpec makeSegmentationSpec(const char *display_name, int resolution, int patch_size, int num_windows,
                                int decoder_layers, int num_queries, int num_select)
{
    return {
        display_name, resolution, patch_size,    num_windows, 384,  6,   256, decoder_layers, 8, 16, 2,
        num_queries,  num_select, {3, 6, 9, 12},
           {"P4"},
           true, true
    };
}

class RFDETRBase : public RFDETRModel
{
public:
    RFDETRBase()
        : RFDETRModel(makeDetectionSpec("RFDETRBase", 560, 14, 4, 384, 6, 256, 3, 8, 16, 2, {2, 5, 8, 11}, {"P4"}))
    {
    }

    static const char *key() noexcept
    {
        return "rfdetr_base";
    }
};

class RFDETRNano : public RFDETRModel
{
public:
    RFDETRNano()
        : RFDETRModel(makeDetectionSpec("RFDETRNano", 384, 16, 2, 384, 6, 256, 2, 8, 16, 2, {3, 6, 9, 12}, {"P4"}))
    {
    }

    static const char *key() noexcept
    {
        return "rfdetr_nano";
    }
};

class RFDETRSmall : public RFDETRModel
{
public:
    RFDETRSmall()
        : RFDETRModel(makeDetectionSpec("RFDETRSmall", 512, 16, 2, 384, 6, 256, 3, 8, 16, 2, {3, 6, 9, 12}, {"P4"}))
    {
    }

    static const char *key() noexcept
    {
        return "rfdetr_small";
    }
};

class RFDETRMedium : public RFDETRModel
{
public:
    RFDETRMedium()
        : RFDETRModel(makeDetectionSpec("RFDETRMedium", 576, 16, 2, 384, 6, 256, 4, 8, 16, 2, {3, 6, 9, 12}, {"P4"}))
    {
    }

    static const char *key() noexcept
    {
        return "rfdetr_medium";
    }
};

class RFDETRLarge : public RFDETRModel
{
public:
    RFDETRLarge()
        : RFDETRModel(makeDetectionSpec("RFDETRLarge", 704, 16, 2, 384, 6, 256, 4, 8, 16, 2, {3, 6, 9, 12}, {"P4"}))
    {
    }

    static const char *key() noexcept
    {
        return "rfdetr_large";
    }
};

class RFDETRLargeDeprecated : public RFDETRModel
{
public:
    RFDETRLargeDeprecated()
        : RFDETRModel(makeDetectionSpec("RFDETRLargeDeprecated", 560, 14, 4, 768, 12, 384, 3, 12, 24, 4, {2, 5, 8, 11},
                                        {"P3", "P5"}))
    {
    }

    static const char *key() noexcept
    {
        return "rfdetr_large_deprecated";
    }
};

class RFDETRSegPreview : public RFDETRModel
{
public:
    RFDETRSegPreview()
        : RFDETRModel(makeSegmentationSpec("RFDETRSegPreview", 432, 12, 2, 4, 200, 200))
    {
    }

    static const char *key() noexcept
    {
        return "rfdetr_seg_preview";
    }
};

class RFDETRSegNano : public RFDETRModel
{
public:
    RFDETRSegNano()
        : RFDETRModel(makeSegmentationSpec("RFDETRSegNano", 312, 12, 1, 4, 100, 100))
    {
    }

    static const char *key() noexcept
    {
        return "rfdetr_seg_nano";
    }
};

class RFDETRSegSmall : public RFDETRModel
{
public:
    RFDETRSegSmall()
        : RFDETRModel(makeSegmentationSpec("RFDETRSegSmall", 384, 12, 2, 4, 100, 100))
    {
    }

    static const char *key() noexcept
    {
        return "rfdetr_seg_small";
    }
};

class RFDETRSegMedium : public RFDETRModel
{
public:
    RFDETRSegMedium()
        : RFDETRModel(makeSegmentationSpec("RFDETRSegMedium", 432, 12, 2, 5, 200, 200))
    {
    }

    static const char *key() noexcept
    {
        return "rfdetr_seg_medium";
    }
};

class RFDETRSegLarge : public RFDETRModel
{
public:
    RFDETRSegLarge()
        : RFDETRModel(makeSegmentationSpec("RFDETRSegLarge", 504, 12, 2, 5, 200, 200))
    {
    }

    static const char *key() noexcept
    {
        return "rfdetr_seg_large";
    }
};

class RFDETRSegXLarge : public RFDETRModel
{
public:
    RFDETRSegXLarge()
        : RFDETRModel(makeSegmentationSpec("RFDETRSegXLarge", 624, 12, 2, 6, 300, 300))
    {
    }

    static const char *key() noexcept
    {
        return "rfdetr_seg_xlarge";
    }
};

class RFDETRSeg2XLarge : public RFDETRModel
{
public:
    RFDETRSeg2XLarge()
        : RFDETRModel(makeSegmentationSpec("RFDETRSeg2XLarge", 768, 12, 2, 6, 300, 300))
    {
    }

    static const char *key() noexcept
    {
        return "rfdetr_seg_2xlarge";
    }
};

#define INFERRT_RFDETR_ALIAS_CLASS(CLASS_NAME, BASE_CLASS, KEY_LITERAL) \
    class CLASS_NAME : public BASE_CLASS                                \
    {                                                                   \
    public:                                                             \
        using AliasOf = BASE_CLASS;                                     \
        static const char *key() noexcept                               \
        {                                                               \
            return KEY_LITERAL;                                         \
        }                                                               \
    }

INFERRT_RFDETR_ALIAS_CLASS(RFDETRBaseHyphenAlias, RFDETRBase, "rfdetr-base");
INFERRT_RFDETR_ALIAS_CLASS(RFDETRNanoHyphenAlias, RFDETRNano, "rfdetr-nano");
INFERRT_RFDETR_ALIAS_CLASS(RFDETRSmallHyphenAlias, RFDETRSmall, "rfdetr-small");
INFERRT_RFDETR_ALIAS_CLASS(RFDETRMediumHyphenAlias, RFDETRMedium, "rfdetr-medium");
INFERRT_RFDETR_ALIAS_CLASS(RFDETRLargeHyphenAlias, RFDETRLarge, "rfdetr-large");
INFERRT_RFDETR_ALIAS_CLASS(RFDETRLargeDeprecatedHyphenAlias, RFDETRLargeDeprecated, "rfdetr-large-deprecated");
INFERRT_RFDETR_ALIAS_CLASS(RFDETRSegPreviewHyphenAlias, RFDETRSegPreview, "rfdetr-seg-preview");
INFERRT_RFDETR_ALIAS_CLASS(RFDETRSegNanoHyphenAlias, RFDETRSegNano, "rfdetr-seg-nano");
INFERRT_RFDETR_ALIAS_CLASS(RFDETRSegSmallHyphenAlias, RFDETRSegSmall, "rfdetr-seg-small");
INFERRT_RFDETR_ALIAS_CLASS(RFDETRSegMediumHyphenAlias, RFDETRSegMedium, "rfdetr-seg-medium");
INFERRT_RFDETR_ALIAS_CLASS(RFDETRSegLargeHyphenAlias, RFDETRSegLarge, "rfdetr-seg-large");
INFERRT_RFDETR_ALIAS_CLASS(RFDETRSegXLargeHyphenAlias, RFDETRSegXLarge, "rfdetr-seg-xlarge");
INFERRT_RFDETR_ALIAS_CLASS(RFDETRSeg2XLargeHyphenAlias, RFDETRSeg2XLarge, "rfdetr-seg-2xlarge");
INFERRT_RFDETR_ALIAS_CLASS(RFDETRSegXXLargeAlias, RFDETRSeg2XLarge, "rfdetr_seg_xxlarge");
INFERRT_RFDETR_ALIAS_CLASS(RFDETRSegXXLargeHyphenAlias, RFDETRSeg2XLarge, "rfdetr-seg-xxlarge");

} // namespace

void RFDETRModel::normalizeModelConfig(IModelConfig &config) const
{
    if (usesDefaultImageNetInputShape(config))
    {
        config.setInputShape(irt::Shape{1, 3, spec_.resolution, spec_.resolution});
    }
    if (config.numClasses() == 1000)
    {
        config.setNumClasses(kRFDETRDefaultClasses);
    }
    if (config.outputTensorNames() == std::vector<std::string>{"output"})
    {
        config.setOutputTensorNames(spec_.segmentation ? std::vector<std::string>{"dets", "labels", "masks"}
                                                       : std::vector<std::string>{"dets", "labels"});
    }
}

} // namespace irt::model
INFERRT_REGISTER_MODEL(RFDETRBase)
INFERRT_REGISTER_MODEL(RFDETRBaseHyphenAlias)
INFERRT_REGISTER_MODEL(RFDETRNano)
INFERRT_REGISTER_MODEL(RFDETRNanoHyphenAlias)
INFERRT_REGISTER_MODEL(RFDETRSmall)
INFERRT_REGISTER_MODEL(RFDETRSmallHyphenAlias)
INFERRT_REGISTER_MODEL(RFDETRMedium)
INFERRT_REGISTER_MODEL(RFDETRMediumHyphenAlias)
INFERRT_REGISTER_MODEL(RFDETRLarge)
INFERRT_REGISTER_MODEL(RFDETRLargeHyphenAlias)
INFERRT_REGISTER_MODEL(RFDETRLargeDeprecated)
INFERRT_REGISTER_MODEL(RFDETRLargeDeprecatedHyphenAlias)
INFERRT_REGISTER_MODEL(RFDETRSegPreview)
INFERRT_REGISTER_MODEL(RFDETRSegPreviewHyphenAlias)
INFERRT_REGISTER_MODEL(RFDETRSegNano)
INFERRT_REGISTER_MODEL(RFDETRSegNanoHyphenAlias)
INFERRT_REGISTER_MODEL(RFDETRSegSmall)
INFERRT_REGISTER_MODEL(RFDETRSegSmallHyphenAlias)
INFERRT_REGISTER_MODEL(RFDETRSegMedium)
INFERRT_REGISTER_MODEL(RFDETRSegMediumHyphenAlias)
INFERRT_REGISTER_MODEL(RFDETRSegLarge)
INFERRT_REGISTER_MODEL(RFDETRSegLargeHyphenAlias)
INFERRT_REGISTER_MODEL(RFDETRSegXLarge)
INFERRT_REGISTER_MODEL(RFDETRSegXLargeHyphenAlias)
INFERRT_REGISTER_MODEL(RFDETRSeg2XLarge)
INFERRT_REGISTER_MODEL(RFDETRSeg2XLargeHyphenAlias)
INFERRT_REGISTER_MODEL(RFDETRSegXXLargeAlias)
INFERRT_REGISTER_MODEL(RFDETRSegXXLargeHyphenAlias)
