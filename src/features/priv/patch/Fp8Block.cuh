#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>

namespace nvinfer1 {
class IPluginRegistry;
}

namespace irt::features::patch {

struct Fp8BlockParams
{
    float a[11]{};
};

bool   fp8FusedSupported() noexcept;
size_t fp8BlockScratchBytes(int rows, int dim) noexcept;

int runFp8Block(const Fp8BlockParams &params, int batch, int seq, int dim, void const *const *inputs, void *output,
                void *workspace, cudaStream_t stream);

int runFp8LocalRows(const Fp8BlockParams &params, int tiles, int rows, int dim, void const *const *inputs, void *output,
                    void *workspace, cudaStream_t stream, const int2 *segments, int n32, int n64);

int runFp8Patch(float scale, int rows, int dim, void const *const *inputs, void *output, cudaStream_t stream);

bool registerFp8Blocks(nvinfer1::IPluginRegistry &registry);

} // namespace irt::features::patch
