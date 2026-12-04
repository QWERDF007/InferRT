#include "OnnxGraph.hpp"

#include <inferrt/core/Exception.hpp>

#include <bit>
#include <cstring>
#include <limits>
#include <type_traits>

namespace irt::model::priv {
namespace {
// Measure submessages once in preorder, then write directly into a single exact-size ModelProto.
// The first pass never dereferences weight data (including models over the protobuf size limit).
class ProtoWriter
{
public:
    std::string encode(const OnnxGraph &graph)
    {
        model(graph);
        std::string bytes(position_, '\0');
        destination_ = bytes.data();
        position_    = 0;
        model(graph);
        return bytes;
    }

private:
    void raw(const void *data, size_t length)
    {
        if (length > static_cast<size_t>(INT32_MAX) - position_)
            throw irt::Exception(Status::ERROR_INVALID_ARGUMENT, "Embedded ONNX exceeds the 2 GiB protobuf limit");
        if (destination_ && length)
            std::memcpy(destination_ + position_, data, length);
        position_ += length;
    }

    void varint(uint64_t value)
    {
        uint8_t buffer[10];
        size_t  n = 0;
        while (value >= 128)
        {
            buffer[n++] = uint8_t(value) | 0x80;
            value >>= 7;
        }
        buffer[n++] = static_cast<uint8_t>(value);
        raw(buffer, n);
    }

    void integer(unsigned field, int64_t value)
    {
        varint(field << 3);
        varint(static_cast<uint64_t>(value));
    }

    void bytes(unsigned field, std::string_view value)
    {
        varint(field << 3 | 2);
        varint(value.size());
        raw(value.data(), value.size());
    }

    template<class Body>
    void message(unsigned field, Body body)
    {
        varint(field << 3 | 2);
        if (destination_)
        {
            varint(sizes_[next_++]);
            body();
        }
        else
        {
            const auto index = sizes_.size(), start = position_;
            sizes_.push_back(0);
            body();
            sizes_[index] = position_ - start;
            varint(sizes_[index]);
        }
    }

    void valueInfo(unsigned field, const OnnxValue &v)
    {
        message(field,
                [&]
                {
                    bytes(1, v.name);
                    message(2,
                            [&]
                            {
                                message(1,
                                        [&]
                                        {
                                            integer(1, int(v.type));
                                            message(2,
                                                    [&]
                                                    {
                                                        for (auto d : v.shape)
                                                            message(1,
                                                                    [&]
                                                                    {
                                                                        if (d < 0)
                                                                            bytes(2, "batch");
                                                                        else
                                                                            integer(1, d);
                                                                    });
                                                    });
                                        });
                            });
                });
    }

    void attribute(const OnnxAttr &attr)
    {
        bytes(1, attr.name);
        std::visit(
            [&](const auto &v)
            {
                using T = std::decay_t<decltype(v)>;
                if constexpr (std::is_same_v<T, int64_t>)
                {
                    integer(3, v);
                    integer(20, 2);
                }
                else if constexpr (std::is_same_v<T, float>)
                {
                    varint(2 * 8 + 5);
                    raw(&v, 4);
                    integer(20, 1);
                }
                else if constexpr (std::is_same_v<T, std::string>)
                {
                    bytes(4, v);
                    integer(20, 3);
                }
                else
                {
                    for (auto i : v) integer(8, i);
                    integer(20, 7);
                }
            },
            attr.value);
    }

    void model(const OnnxGraph &g)
    {
        static_assert(std::endian::native == std::endian::little);
        integer(1, 8);
        bytes(2, "InferRT");
        message(
            7,
            [&]
            {
                for (auto &n : g.nodes)
                    message(1,
                            [&]
                            {
                                for (auto &i : n.inputs) bytes(1, i);
                                for (auto &o : n.outputs) bytes(2, o);
                                bytes(3, n.outputs.front());
                                bytes(4, n.op);
                                for (auto &a : n.attributes) message(5, [&] { attribute(a); });
                            });
                bytes(2, g.name);
                for (auto &t : g.initializers)
                    message(
                        5,
                        [&]
                        {
                            if (t.transpose_matrix
                                && (t.type != OnnxType::Float || t.shape.size() != 2 || t.shape[0] <= 0
                                    || t.shape[1] <= 0
                                    || uint64_t(t.shape[0]) > t.bytes.size() / sizeof(float) / uint64_t(t.shape[1])
                                    || uint64_t(t.shape[0]) * uint64_t(t.shape[1]) * sizeof(float) != t.bytes.size()))
                                throw Exception(Status::ERROR_INVALID_ARGUMENT, "Invalid transposed initializer %s",
                                                t.name.c_str());
                            for (auto d : t.shape) integer(1, d);
                            integer(2, int(t.type));
                            bytes(8, t.name);
                            if (!t.transpose_matrix || !destination_)
                                bytes(9, t.bytes);
                            else
                            {
                                varint(9 * 8 + 2);
                                varint(t.bytes.size());
                                const auto  rows = t.shape.at(0), cols = t.shape.at(1);
                                const auto *source = reinterpret_cast<const float *>(t.bytes.data());
                                char       *out    = destination_ + position_;
                                for (int64_t i = 0; i < rows; ++i)
                                    for (int64_t j = 0; j < cols; ++j)
                                        std::memcpy(out + (i * cols + j) * sizeof(float), source + j * rows + i,
                                                    sizeof(float));
                                position_ += t.bytes.size();
                            }
                        });
                for (auto &i : g.inputs) valueInfo(11, i);
                for (auto &o : g.outputs) valueInfo(12, o);
            });
        message(8, [&] { integer(2, 17); });
    }

    std::vector<size_t> sizes_;
    size_t              position_ = 0, next_ = 0;
    char               *destination_ = nullptr;
};
} // namespace

std::string OnnxGraph::serialize() const
{
    return ProtoWriter{}.encode(*this);
}
} // namespace irt::model::priv
