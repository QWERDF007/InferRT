#pragma once

#include <inferrt/core/Tensor.hpp>

#include <cstring>
#include <span>
#include <type_traits>

namespace irt {

namespace detail {

template<typename T>
struct CoreDataTypeTraits
{
    static constexpr bool supported = false;
};

template<>
struct CoreDataTypeTraits<uint8_t>
{
    static constexpr bool           supported = true;
    static constexpr TensorDataType value     = TensorDataType::U8;
};

template<>
struct CoreDataTypeTraits<int8_t>
{
    static constexpr bool           supported = true;
    static constexpr TensorDataType value     = TensorDataType::I8;
};

/** IEEE-754 half-precision (FP16) storage represented as 16-bit unsigned bit patterns. */
template<>
struct CoreDataTypeTraits<uint16_t>
{
    static constexpr bool           supported = true;
    static constexpr TensorDataType value     = TensorDataType::F16;
};

template<>
struct CoreDataTypeTraits<float>
{
    static constexpr bool           supported = true;
    static constexpr TensorDataType value     = TensorDataType::F32;
};

template<>
struct CoreDataTypeTraits<int32_t>
{
    static constexpr bool           supported = true;
    static constexpr TensorDataType value     = TensorDataType::I32;
};

template<>
struct CoreDataTypeTraits<int64_t>
{
    static constexpr bool           supported = true;
    static constexpr TensorDataType value     = TensorDataType::I64;
};

template<>
struct CoreDataTypeTraits<bool>
{
    static constexpr bool           supported = true;
    static constexpr TensorDataType value     = TensorDataType::Bool;
};

} // namespace detail

/**
 * @brief 持有宿主机连续内存与完整张量元信息的强类型张量值对象。
 *
 * 支持全部 7 种核心数据类型（``U8``/``I8``/``F16``/``F32``/``I32``/``I64``/``Bool``）
 * 与任意秩具体形状（``Shape``）；其中 ``F16`` 以 ``uint16_t`` IEEE-754 半精度位模式读写。
 * 可按值存储于 ``InferenceResult::tensors`` 与 ``TypedTensorInputMap`` 中，并支持零拷贝导出 ``BufferView``。
 */
class HostTensor final
{
public:
    HostTensor() = default;

    /**
     * @brief 按指定张量描述符分配零初始化宿主机连续缓冲。
     * @param desc 张量描述符（内存域自动规范为 ``MemoryKind::HOST``，须包含非空具体形状与受支持数据类型）。
     */
    explicit HostTensor(TensorDesc desc)
        : desc_(std::move(desc))
    {
        desc_.memory_kind = MemoryKind::HOST;
        desc_.validate("HostTensor");
        storage_.resize(desc_.byteSize(), std::byte{0});
    }

    /**
     * @brief 从原始字节块构造宿主张量。
     * @param desc 张量描述符（内存域自动规范为 ``MemoryKind::HOST``）。
     * @param src 源数据指针（``bytes > 0`` 时不得为空）。
     * @param bytes 源字节数，须严格等于 ``desc.byteSize()``。
     * @return 拷贝了源字节的 ``HostTensor`` 实例。
     */
    [[nodiscard]] static HostTensor fromBytes(TensorDesc desc, const void *src, const size_t bytes)
    {
        desc.memory_kind = MemoryKind::HOST;
        desc.validate("HostTensor");
        const size_t expected_bytes = desc.byteSize();
        if (bytes != expected_bytes)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "HostTensor byte count mismatch: expected %zu, got %zu", expected_bytes, bytes);
        }
        if (bytes > 0 && src == nullptr)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "HostTensor source pointer must not be null");
        }
        HostTensor tensor;
        tensor.desc_ = std::move(desc);
        tensor.storage_.resize(bytes);
        if (bytes > 0)
        {
            std::memcpy(tensor.storage_.data(), src, bytes);
        }
        return tensor;
    }

    /**
     * @brief 从强类型连续视图构造宿主张量。
     * @tparam T 元素类型（``uint8_t``/``int8_t``/``uint16_t``/``float``/``int32_t``/``int64_t``/``bool``）。
     * @param shape 目标具体形状，其元素总数须等于 ``values.size()``。
     * @param values 源数据视图。
     * @param layout 张量布局，默认 ``TensorLayout::Opaque``（兼容任意秩）。
     * @return 构造完成的 ``HostTensor`` 实例。
     */
    template<typename T>
    [[nodiscard]] static HostTensor fromSpan(Shape shape, std::span<const T> values,
                                             const TensorLayout layout = TensorLayout::Opaque)
    {
        using CleanT = std::remove_cv_t<T>;
        static_assert(detail::CoreDataTypeTraits<CleanT>::supported,
                      "HostTensor::fromSpan requires a supported core tensor scalar type");
        static_assert(!std::is_same_v<CleanT, bool> || sizeof(bool) == 1,
                      "HostTensor requires 1-byte bool representation");
        TensorDesc desc{detail::CoreDataTypeTraits<CleanT>::value, layout, MemoryKind::HOST, std::move(shape)};
        desc.validate("HostTensor");
        const size_t expected_elements = desc.elementCount();
        if (values.size() != expected_elements)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "HostTensor element count mismatch: shape expects %zu, got %zu", expected_elements,
                                 values.size());
        }
        const size_t bytes = desc.byteSize();
        return fromBytes(std::move(desc), values.data(), bytes);
    }

    /**
     * @brief 从 ``std::vector<T>`` 构造宿主张量（安全支持 ``std::vector<bool>`` 特化）。
     * @tparam T 元素类型（``uint8_t``/``int8_t``/``uint16_t``/``float``/``int32_t``/``int64_t``/``bool``）。
     * @param shape 目标具体形状，其元素总数须等于 ``values.size()``。
     * @param values 源数据向量。
     * @param layout 张量布局，默认 ``TensorLayout::Opaque``（兼容任意秩）。
     * @return 构造完成的 ``HostTensor`` 实例。
     */
    template<typename T>
    [[nodiscard]] static HostTensor fromVector(Shape shape, const std::vector<T> &values,
                                               const TensorLayout layout = TensorLayout::Opaque)
    {
        using CleanT = std::remove_cv_t<T>;
        static_assert(detail::CoreDataTypeTraits<CleanT>::supported,
                      "HostTensor::fromVector requires a supported core tensor scalar type");
        if constexpr (std::is_same_v<CleanT, bool>)
        {
            TensorDesc desc{TensorDataType::Bool, layout, MemoryKind::HOST, std::move(shape)};
            desc.validate("HostTensor");
            const size_t expected_elements = desc.elementCount();
            if (values.size() != expected_elements)
            {
                throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                     "HostTensor element count mismatch: shape expects %zu, got %zu", expected_elements,
                                     values.size());
            }
            HostTensor tensor;
            tensor.desc_ = std::move(desc);
            tensor.storage_.resize(expected_elements);
            for (size_t index = 0; index < expected_elements; ++index)
            {
                tensor.storage_[index] = values[index] ? std::byte{1} : std::byte{0};
            }
            return tensor;
        }
        else
        {
            return fromSpan<CleanT>(std::move(shape), std::span<const CleanT>(values.data(), values.size()), layout);
        }
    }

    [[nodiscard]] bool              empty() const noexcept { return storage_.empty(); }
    [[nodiscard]] const TensorDesc &desc() const noexcept { return desc_; }
    [[nodiscard]] TensorDataType    dataType() const noexcept { return desc_.data_type; }
    [[nodiscard]] const Shape      &shape() const noexcept { return desc_.shape; }
    [[nodiscard]] size_t            elementCount() const { return desc_.shape.empty() ? 0U : desc_.elementCount(); }
    [[nodiscard]] size_t            byteSize() const noexcept { return storage_.size(); }
    [[nodiscard]] void             *data() noexcept { return storage_.empty() ? nullptr : storage_.data(); }
    [[nodiscard]] const void       *data() const noexcept { return storage_.empty() ? nullptr : storage_.data(); }

    /**
     * @brief 以只读强类型视图访问张量底层元素，校验类型与字节大小完全匹配。
     * @tparam T 期望元素类型（``uint16_t`` 对应 ``F16``）。
     * @return 只读 ``std::span<const T>`` 视图。
     * @throws irt::Exception 当 ``T`` 与张量 ``dataType()`` 不匹配或存储为空/大小不一致时抛出。
     */
    template<typename T>
    [[nodiscard]] std::span<const T> asSpan() const
    {
        using CleanT = std::remove_cv_t<T>;
        static_assert(detail::CoreDataTypeTraits<CleanT>::supported,
                      "HostTensor::asSpan requires a supported core tensor scalar type");
        static_assert(!std::is_same_v<CleanT, bool> || sizeof(bool) == 1,
                      "HostTensor requires 1-byte bool representation");
        constexpr TensorDataType expected = detail::CoreDataTypeTraits<CleanT>::value;
        if (desc_.data_type != expected)
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "HostTensor data type mismatch: expected %.*s, actual %.*s",
                                 static_cast<int>(dataTypeToString(expected).size()),
                                 dataTypeToString(expected).data(),
                                 static_cast<int>(dataTypeToString(desc_.data_type).size()),
                                 dataTypeToString(desc_.data_type).data());
        }
        const size_t count = elementCount();
        const size_t bytes = checkedSizeMul(count, sizeof(CleanT), "HostTensor span bytes");
        if (bytes != storage_.size())
        {
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT,
                                 "HostTensor storage size (%zu) does not match element span (%zu)", storage_.size(),
                                 bytes);
        }
        return std::span<const CleanT>(reinterpret_cast<const CleanT *>(data()), count);
    }

    /**
     * @brief 以可写强类型视图访问张量底层元素。
     * @tparam T 期望元素类型（``uint16_t`` 对应 ``F16``）。
     * @return 可写 ``std::span<T>`` 视图。
     */
    template<typename T>
    [[nodiscard]] std::span<T> asMutableSpan()
    {
        const auto view = static_cast<const HostTensor *>(this)->asSpan<T>();
        return std::span<T>(const_cast<T *>(view.data()), view.size());
    }

    /**
     * @brief 导出指向当前宿主张量存储的只读/借用 ``BufferView``（不发生数据拷贝）。
     * @param tensor_name 可选张量名称。
     * @return 单请求（``capacity_batch == 1``）的 ``BufferView``；空张量返回空视图。
     */
    [[nodiscard]] BufferView asBufferView(std::string tensor_name = {}) const
    {
        return BufferView{const_cast<void *>(data()),
                          desc_,
                          storage_.size(),
                          storage_.empty() ? 0 : 1,
                          storage_.size(),
                          std::move(tensor_name)};
    }

private:
    TensorDesc             desc_{};
    std::vector<std::byte> storage_;
};

} // namespace irt
