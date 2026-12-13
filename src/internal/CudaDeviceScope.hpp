#pragma once

#if INFERRT_BUILD_TENSORRT
#    include <cuda_runtime_api.h>
#    include <inferrt/model/Utils.hpp>
#else
#    include <inferrt/core/Exception.hpp>
#endif

namespace irt::model::internal {
// A negative device denotes a host-only path. Destructors must not throw on CUDA teardown.
class CudaDeviceScope
{
public:
    struct Cleanup {};
#if INFERRT_BUILD_TENSORRT
    explicit CudaDeviceScope(int device)
    {
        checkCuda(select(device), "Select CUDA device");
    }

    CudaDeviceScope(int device, Cleanup) noexcept
    {
        (void)select(device);
    }

    ~CudaDeviceScope()
    {
        if (restore_ >= 0)
            (void)cudaSetDevice(restore_);
    }

private:
    cudaError_t select(int device) noexcept
    {
        if (device < 0)
            return cudaSuccess;
        int previous;
        auto status = cudaGetDevice(&previous);
        if (status != cudaSuccess || previous == device)
            return status;
        status = cudaSetDevice(device);
        if (status == cudaSuccess)
            restore_ = previous;
        return status;
    }

    int restore_{-1};
#else
    explicit CudaDeviceScope(int device)
    {
        if (device >= 0)
            throw Exception(Status::ERROR_NOT_IMPLEMENTED, "This component has no CUDA execution support");
    }
    CudaDeviceScope(int, Cleanup) noexcept {}
#endif

public:
    CudaDeviceScope(const CudaDeviceScope &) = delete;
    CudaDeviceScope &operator=(const CudaDeviceScope &) = delete;
};
} // namespace irt::model::internal
