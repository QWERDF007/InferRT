#include "Fp8Block.cuh"

namespace irt::features::patch {

bool fp8FusedSupported() noexcept
{
    return false;
}

size_t fp8BlockScratchBytes(int, int) noexcept
{
    return 0;
}

int runFp8Block(const Fp8BlockParams &, int, int, int, void const *const *, void *, void *, cudaStream_t)
{
    return -1;
}

int runFp8LocalRows(const Fp8BlockParams &, int, int, int, void const *const *, void *, void *, cudaStream_t,
                    const int2 *, int, int)
{
    return -1;
}

int runFp8Patch(float, int, int, void const *const *, void *, cudaStream_t)
{
    return -1;
}

bool registerFp8Blocks(nvinfer1::IPluginRegistry &)
{
    return false;
}

} // namespace irt::features::patch
