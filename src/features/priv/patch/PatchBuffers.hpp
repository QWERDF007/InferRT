#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <inferrt/core/Exception.hpp>

#include <cstddef>
#include <string>
#include <utility>

namespace irt::features::patch {

inline void checkGpu(cudaError_t err)
{
    if (err != cudaSuccess)
        throw Exception(Status::ERROR_DEVICE, "%s", cudaGetErrorString(err));
}

inline void checkBlas(cublasStatus_t status, const char *context = "cuBLAS failure")
{
    if (status != CUBLAS_STATUS_SUCCESS)
        throw Exception(Status::ERROR_DEVICE, "%s (%d)", context, static_cast<int>(status));
}

class PatchDeviceBuffer
{
public:
    PatchDeviceBuffer() = default;
    PatchDeviceBuffer(const PatchDeviceBuffer &) = delete;
    PatchDeviceBuffer &operator=(const PatchDeviceBuffer &) = delete;

    PatchDeviceBuffer(PatchDeviceBuffer &&other) noexcept
        : data_(std::exchange(other.data_, nullptr))
        , cap_(std::exchange(other.cap_, 0))
    {
    }

    PatchDeviceBuffer &operator=(PatchDeviceBuffer &&other) noexcept
    {
        if (this != &other)
        {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            cap_  = std::exchange(other.cap_, 0);
        }
        return *this;
    }

    ~PatchDeviceBuffer()
    {
        reset();
    }

    void reset() noexcept
    {
        if (data_)
        {
            cudaFree(data_);
            data_ = nullptr;
            cap_  = 0;
        }
    }

    void swap(PatchDeviceBuffer &other) noexcept
    {
        std::swap(data_, other.data_);
        std::swap(cap_, other.cap_);
    }

    void *need(size_t bytes, bool keep = false, cudaStream_t stream = nullptr)
    {
        if (bytes > cap_)
        {
            void *next = nullptr;
            checkGpu(cudaMalloc(&next, bytes));
            if (data_)
            {
                if (keep && cap_ > 0)
                {
                    const auto err = cudaMemcpyAsync(next, data_, cap_, cudaMemcpyDeviceToDevice, stream);
                    if (err != cudaSuccess)
                    {
                        cudaFree(next);
                        checkGpu(err);
                    }
                }
                cudaFree(data_);
            }
            data_ = next;
            cap_  = bytes;
        }
        return data_;
    }

    template<class T>
    T *as(size_t count, bool keep = false, cudaStream_t stream = nullptr)
    {
        return static_cast<T *>(need(sizeof(T) * count, keep, stream));
    }

    void *data() const noexcept
    {
        return data_;
    }

    size_t capacity() const noexcept
    {
        return cap_;
    }

private:
    void  *data_{nullptr};
    size_t cap_{0};
};

class PatchPinnedBuffer
{
public:
    PatchPinnedBuffer() = default;
    PatchPinnedBuffer(const PatchPinnedBuffer &) = delete;
    PatchPinnedBuffer &operator=(const PatchPinnedBuffer &) = delete;

    PatchPinnedBuffer(PatchPinnedBuffer &&other) noexcept
        : data_(std::exchange(other.data_, nullptr))
        , cap_(std::exchange(other.cap_, 0))
    {
    }

    PatchPinnedBuffer &operator=(PatchPinnedBuffer &&other) noexcept
    {
        if (this != &other)
        {
            reset();
            data_ = std::exchange(other.data_, nullptr);
            cap_  = std::exchange(other.cap_, 0);
        }
        return *this;
    }

    ~PatchPinnedBuffer()
    {
        reset();
    }

    void reset() noexcept
    {
        if (data_)
        {
            cudaFreeHost(data_);
            data_ = nullptr;
            cap_  = 0;
        }
    }

    uint8_t *reserve(size_t bytes)
    {
        if (bytes > cap_)
        {
            reset();
            if (bytes > 0)
            {
                checkGpu(cudaMallocHost(reinterpret_cast<void **>(&data_), bytes));
                cap_ = bytes;
            }
        }
        return data_;
    }

    uint8_t *data() const noexcept
    {
        return data_;
    }

private:
    uint8_t *data_{nullptr};
    size_t   cap_{0};
};

struct PatchStream
{
    cudaStream_t s{nullptr};

    PatchStream()
    {
        checkGpu(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    }

    PatchStream(const PatchStream &) = delete;
    PatchStream &operator=(const PatchStream &) = delete;

    PatchStream(PatchStream &&other) noexcept
        : s(std::exchange(other.s, nullptr))
    {
    }

    PatchStream &operator=(PatchStream &&other) noexcept
    {
        if (this != &other)
        {
            reset();
            s = std::exchange(other.s, nullptr);
        }
        return *this;
    }

    ~PatchStream()
    {
        reset();
    }

    void reset() noexcept
    {
        if (s)
        {
            cudaStreamDestroy(s);
            s = nullptr;
        }
    }
};

} // namespace irt::features::patch
