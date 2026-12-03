#pragma once

#include <cuda_runtime_api.h>
#include <inferrt/util/CheckError.hpp>

namespace irt::util {

template<> inline bool CheckSucceeded(cudaError_t err) { return err == cudaSuccess; }

template<> inline IRTStatus TranslateError(cudaError_t err)
{
    switch (err)
    {
    case cudaSuccess:               return IRT_SUCCESS;
    case cudaErrorMemoryAllocation: return IRT_ERROR_OUT_OF_MEMORY;
    case cudaErrorNotReady:         return IRT_ERROR_NOT_READY;
    case cudaErrorInvalidValue:     return IRT_ERROR_INVALID_ARGUMENT;
    default:                        return IRT_ERROR_INTERNAL;
    }
}

template<> inline void PreprocessError(cudaError_t) { cudaGetLastError(); }

template<> inline const char *ToString(cudaError_t err, const char **description)
{
    if (description) *description = cudaGetErrorString(err);
    return cudaGetErrorName(err);
}

} // namespace irt::util
