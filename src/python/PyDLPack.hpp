#pragma once

/**
 * @file PyDLPack.hpp
 * @brief Python ops 与 model 绑定共享的 DLPack 视图检验与设备辅助工具（P2-19）。
 */

#ifdef INFERRT_ENABLE_CUDA
#include <cuda_runtime_api.h>
#endif
#include <dlpack/dlpack.h>
#include <inferrt/core/Exception.hpp>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace irt::python::dlpack {

namespace py = pybind11;

inline bool hasDLPackProtocol(const py::handle &object)
{
    return PyObject_HasAttrString(object.ptr(), "__dlpack__") == 1;
}

inline py::object callDLPack(const py::handle &object, uintptr_t stream_ptr)
{
    py::object method = py::reinterpret_steal<py::object>(PyObject_GetAttrString(object.ptr(), "__dlpack__"));
    if (!method)
    {
        throw py::error_already_set();
    }

    py::tuple args(0);
    py::dict  kwargs;
    if (stream_ptr != 0)
    {
        kwargs[py::str("stream")] = py::int_(stream_ptr);
    }

    PyObject *result = PyObject_Call(method.ptr(), args.ptr(), kwargs.ptr());
    if (result == nullptr)
    {
        throw py::error_already_set();
    }
    return py::reinterpret_steal<py::object>(result);
}

inline DLManagedTensor *dlpackCapsulePointer(const py::handle &capsule)
{
    if (!PyCapsule_CheckExact(capsule.ptr()))
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT,
                             "DLPack provider must return a PyCapsule from __dlpack__()");
    }

    auto *managed_tensor = static_cast<DLManagedTensor *>(PyCapsule_GetPointer(capsule.ptr(), "dltensor"));
    if (managed_tensor == nullptr)
    {
        throw py::error_already_set();
    }
    return managed_tensor;
}

inline std::vector<int64_t> dlShapeToVector(const DLTensor &tensor)
{
    if (tensor.ndim < 0)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "DLPack tensor rank is invalid");
    }
    if (tensor.ndim > 0 && tensor.shape == nullptr)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "DLPack tensor shape pointer is null");
    }

    std::vector<int64_t> shape;
    shape.reserve(static_cast<size_t>(tensor.ndim));
    for (int32_t i = 0; i < tensor.ndim; ++i)
    {
        if (tensor.shape[i] < 0)
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "DLPack tensor has negative dimension at %d", i);
        }
        shape.push_back(tensor.shape[i]);
    }
    return shape;
}

inline bool isCompactRowMajor(const DLTensor &tensor)
{
    if (tensor.strides == nullptr || tensor.ndim <= 1)
    {
        return true;
    }

    int64_t expected_stride = 1;
    for (int32_t i = tensor.ndim - 1; i >= 0; --i)
    {
        if (tensor.shape[i] == 0)
        {
            return true;
        }
        if (tensor.shape[i] != 1 && tensor.strides[i] != expected_stride)
        {
            return false;
        }
        if (tensor.shape[i] < 0
            || expected_stride > std::numeric_limits<int64_t>::max() / std::max<int64_t>(tensor.shape[i], 1))
        {
            throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "DLPack tensor stride calculation overflows");
        }
        expected_stride *= tensor.shape[i];
    }
    return true;
}

inline bool dlDeviceIsHost(const DLDevice &device) noexcept
{
    return device.device_type == kDLCPU || device.device_type == kDLCUDAHost;
}

inline bool dlDeviceIsCuda(const DLDevice &device) noexcept
{
    return device.device_type == kDLCUDA || device.device_type == kDLCUDAManaged;
}

inline int currentCudaDevice()
{
#ifdef INFERRT_ENABLE_CUDA
    int               device = 0;
    const cudaError_t err    = cudaGetDevice(&device);
    if (err != cudaSuccess)
    {
        throw irt::Exception(irt::Status::ERROR_DEVICE, "Failed to query current CUDA device: %s",
                             cudaGetErrorString(err));
    }
    return device;
#else
    throw irt::Exception(irt::Status::ERROR_DEVICE, "CUDA support is disabled");
#endif
}

} // namespace irt::python::dlpack
