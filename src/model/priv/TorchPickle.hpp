#pragma once

#include <cstdint>
#include <istream>
#include <map>
#include <string>
#include <vector>

namespace irt::model::priv {

enum class TorchDType
{
    F32,
    F64,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
    Untyped
};

struct TorchStorage
{
    TorchDType type;
    uint64_t   count;
};

struct TorchTensor
{
    std::string           storage;
    TorchDType            type;
    uint64_t              offset;
    std::vector<uint64_t> shape, strides;
};

struct TorchState
{
    std::map<std::string, TorchStorage> storages;
    std::map<std::string, TorchTensor>  tensors;
};

TorchState               readTorchState(std::istream &stream, const std::string &key);
bool                     readLegacyBigEndian(std::istream &stream);
std::vector<std::string> readLegacyStorageOrder(std::istream &stream);

} // namespace irt::model::priv
