#include "Fp8Block.cuh"

#include <NvInfer.h>

#include <cmath>
#include <cstring>
#include <new>

namespace irt::features::patch {
namespace {

using namespace nvinfer1;

template<bool Patch>
class RoiBlock final : public IPluginV3,
                       public IPluginV3OneCore,
                       public IPluginV3OneBuild,
                       public IPluginV3OneRuntime
{
    Fp8BlockParams        p_;
    PluginField           field_;
    PluginFieldCollection fields_;

public:
    explicit RoiBlock(Fp8BlockParams cfg)
        : p_(cfg)
        , field_{"scales", p_.a, PluginFieldType::kFLOAT32, Patch ? 1 : 11}
        , fields_{1, &field_}
    {
    }

    IPluginCapability *getCapabilityInterface(PluginCapabilityType t) noexcept override
    {
        switch (t)
        {
        case PluginCapabilityType::kCORE:
            return static_cast<IPluginV3OneCore *>(this);
        case PluginCapabilityType::kBUILD:
            return static_cast<IPluginV3OneBuild *>(this);
        case PluginCapabilityType::kRUNTIME:
            return static_cast<IPluginV3OneRuntime *>(this);
        default:
            return nullptr;
        }
    }

    IPluginV3 *clone() noexcept override
    {
        return new (std::nothrow) RoiBlock(p_);
    }

    char const *getPluginName() const noexcept override
    {
        return Patch ? "DinoRoiPatch" : "DinoRoiBlockH";
    }

    char const *getPluginVersion() const noexcept override
    {
        return "1";
    }

    char const *getPluginNamespace() const noexcept override
    {
        return "";
    }

    int32_t getNbOutputs() const noexcept override
    {
        return 1;
    }

    int32_t getOutputDataTypes(DataType *out, int32_t, DataType const *, int32_t) const noexcept override
    {
        out[0] = DataType::kHALF;
        return 0;
    }

    int32_t getOutputShapes(DimsExprs const *in, int32_t, DimsExprs const *, int32_t, DimsExprs *out, int32_t,
                            IExprBuilder &) noexcept override
    {
        out[0] = in[0];
        if constexpr (Patch)
            out[0].d[2] = in[2].d[0];
        return 0;
    }

    bool supportsFormatCombination(int32_t i, DynamicPluginTensorDesc const *io, int32_t, int32_t) noexcept override
    {
        if (io[i].desc.format != TensorFormat::kLINEAR)
            return false;
        if constexpr (Patch)
            return io[i].desc.type == (i == 0 ? DataType::kFP8 : i == 1 ? DataType::kINT32 : DataType::kHALF);
        return io[i].desc.type == (i == 3 ? DataType::kINT32 : i == 4 ? DataType::kFLOAT : DataType::kHALF);
    }

    int32_t configurePlugin(DynamicPluginTensorDesc const *, int32_t, DynamicPluginTensorDesc const *,
                            int32_t) noexcept override
    {
        return 0;
    }

    size_t getWorkspaceSize(DynamicPluginTensorDesc const *in, int32_t, DynamicPluginTensorDesc const *,
                            int32_t) const noexcept override
    {
        const auto d = in[0].desc.dims;
        if constexpr (Patch)
            return 0;
        const int rows = (d.d[1] > 0 ? int(d.d[1]) : 77) * (d.d[0] > 0 ? int(d.d[0]) : 50);
        const int dim  = d.d[2] > 0 ? int(d.d[2]) : 768;
        return fp8BlockScratchBytes(rows, dim);
    }

    int32_t onShapeChange(PluginTensorDesc const *, int32_t, PluginTensorDesc const *, int32_t) noexcept override
    {
        return 0;
    }

    IPluginV3 *attachToContext(IPluginResourceContext *) noexcept override
    {
        return clone();
    }

    int32_t enqueue(PluginTensorDesc const *in, PluginTensorDesc const *, void const *const *x, void *const *y, void *ws,
                    cudaStream_t s) noexcept override
    {
        const auto d = in[0].dims;
        if constexpr (Patch)
            return runFp8Patch(p_.a[0], int(d.d[0] * d.d[1]), int(in[2].dims.d[0]), x, y[0], s);
        return runFp8Block(p_, int(d.d[0]), int(d.d[1]), int(d.d[2]), x, y[0], ws, s);
    }

    PluginFieldCollection const *getFieldsToSerialize() noexcept override
    {
        return &fields_;
    }
};

template<bool Patch>
class Creator final : public IPluginCreatorV3One
{
    PluginField           f_{"scales", nullptr, PluginFieldType::kFLOAT32, Patch ? 1 : 11};
    PluginFieldCollection fc_{1, &f_};

public:
    char const *getPluginName() const noexcept override
    {
        return Patch ? "DinoRoiPatch" : "DinoRoiBlockH";
    }

    char const *getPluginVersion() const noexcept override
    {
        return "1";
    }

    char const *getPluginNamespace() const noexcept override
    {
        return "";
    }

    PluginFieldCollection const *getFieldNames() noexcept override
    {
        return &fc_;
    }

    IPluginV3 *createPlugin(char const *, PluginFieldCollection const *p, TensorRTPhase) noexcept override
    {
        for (int i = 0; i < p->nbFields; ++i)
        {
            const auto f = p->fields[i];
            if (!std::strcmp(f.name, "scales") && f.type == PluginFieldType::kFLOAT32 && f.length == (Patch ? 1 : 11))
            {
                Fp8BlockParams b{};
                std::memcpy(b.a, f.data, size_t(f.length) * sizeof(float));
                for (int j = 0; j < f.length; ++j)
                    if (!(b.a[j] > 0.0f && std::isfinite(b.a[j])))
                        return nullptr;
                return new (std::nothrow) RoiBlock<Patch>(b);
            }
        }
        return nullptr;
    }
};

} // namespace

bool registerFp8Blocks(nvinfer1::IPluginRegistry &registry)
{
    static Creator<false> block;
    static Creator<true>  patch;
    return registry.registerCreator(block, "") && registry.registerCreator(patch, "");
}

} // namespace irt::features::patch
