#include "TorchPickle.hpp"

#include <inferrt/core/Exception.hpp>

#include <algorithm>
#include <bit>
#include <deque>
#include <limits>
#include <optional>
#include <unordered_map>

namespace irt::model::priv {
namespace {
[[noreturn]] void invalid(const char *message)
{
    throw Exception(Status::ERROR_INVALID_ARGUMENT, "PyTorch pickle: %s", message);
}

[[noreturn]] void unsupported(const std::string &name)
{
    throw Exception(Status::ERROR_NOT_IMPLEMENTED, "Unsupported PyTorch %s", name.c_str());
}

using Ref = size_t;
enum class Kind
{
    Inert,
    Int,
    Big,
    Text,
    Global,
    Tuple,
    List,
    Dict,
    Set,
    Storage,
    UnsupportedTensor,
    Tensor
};

struct Value
{
    Kind                       kind;
    int64_t                    number{};
    std::string                text;
    std::vector<Ref>           items;
    std::optional<TorchTensor> tensor;

    explicit Value(Kind k)
        : kind(k)
    {
    }
};

WeightScalar dtype(const std::string &global)
{
    static const std::map<std::string, WeightScalar> types = {
        {          "torch.FloatStorage",     WeightScalar::F32},
        {               "torch.float32",     WeightScalar::F32},
        {         "torch.DoubleStorage",     WeightScalar::F64},
        {               "torch.float64",     WeightScalar::F64},
        {           "torch.HalfStorage",     WeightScalar::F16},
        {               "torch.float16",     WeightScalar::F16},
        {       "torch.BFloat16Storage",    WeightScalar::BF16},
        {              "torch.bfloat16",    WeightScalar::BF16},
        {           "torch.LongStorage",     WeightScalar::I64},
        {                 "torch.int64",     WeightScalar::I64},
        {            "torch.IntStorage",     WeightScalar::I32},
        {                 "torch.int32",     WeightScalar::I32},
        {          "torch.ShortStorage",     WeightScalar::I16},
        {                 "torch.int16",     WeightScalar::I16},
        {           "torch.CharStorage",      WeightScalar::I8},
        {                  "torch.int8",      WeightScalar::I8},
        {           "torch.ByteStorage",      WeightScalar::U8},
        {                 "torch.uint8",      WeightScalar::U8},
        {           "torch.BoolStorage",    WeightScalar::Bool},
        {                  "torch.bool",    WeightScalar::Bool},
        {"torch.storage.UntypedStorage", WeightScalar::Untyped},
        {        "torch.UntypedStorage", WeightScalar::Untyped}
    };
    const auto it = types.find(global);
    if (it == types.end())
        unsupported("dtype " + global);
    return it->second;
}

// All references are indices, including memo aliases. Cyclic metadata never owns or recursively visits itself.
class Pickle
{
public:
    explicit Pickle(std::istream &input)
        : in(input)
        , start(input.tellg())
    {
    }

    const Value &at(Ref r) const
    {
        return arena.at(r);
    }

    std::map<std::string, TorchStorage> storages;

    std::optional<Ref> field(Ref d, const std::string &key) const
    {
        const auto &v = at(d);
        if (v.kind == Kind::Dict)
            for (size_t i = 0; i < v.items.size(); i += 2)
                if (at(v.items[i]).kind == Kind::Text && at(v.items[i]).text == key)
                    return v.items[i + 1];
        return {};
    }

    std::string key(Ref r) const
    {
        if (at(r).kind == Kind::Int)
            return std::to_string(at(r).number);
        if (at(r).kind != Kind::Text)
            invalid("expected storage identifier");
        return at(r).text;
    }

    Ref read();

private:
    std::istream                     &in;
    std::streampos                    start;
    std::deque<Value>                 arena;
    std::vector<Ref>                  stack;
    std::unordered_map<uint64_t, Ref> memo;
    static constexpr Ref              mark = std::numeric_limits<Ref>::max();
    uint64_t                          pos{}, frameEnd{};
    static constexpr uint64_t         maxMetadata = 256ULL << 20;

    void readBytes(char *out, uint64_t n)
    {
        if (n > maxMetadata - pos || (frameEnd && n > frameEnd - pos) || !in.read(out, static_cast<std::streamsize>(n)))
            invalid("truncated or oversized metadata");
        pos += n;
    }

    uint64_t word(unsigned n)
    {
        unsigned char bytes[8]{};
        readBytes(reinterpret_cast<char *>(bytes), n);
        uint64_t v = 0;
        for (unsigned i = 0; i < n; ++i) v |= uint64_t(bytes[i]) << (8 * i);
        return v;
    }

    std::string bytes(uint64_t n)
    {
        if (n > maxMetadata - pos)
            invalid("oversized byte string");
        std::string s;
        while (n)
        {
            char block[4096];
            auto len = std::min<uint64_t>(sizeof(block), n);
            readBytes(block, len);
            s.append(block, static_cast<size_t>(len));
            n -= len;
        }
        return s;
    }

    std::string line()
    {
        std::string s;
        for (;;)
        {
            auto c = word(1);
            if (c == '\n')
                return s;
            s += static_cast<char>(c);
        }
    }

    Ref make(Kind k)
    {
        if (arena.size() >= 1000000)
            invalid("metadata node limit");
        arena.emplace_back(k);
        return arena.size() - 1;
    }

    Ref top() const
    {
        if (stack.empty() || stack.back() == mark)
            invalid("stack underflow");
        return stack.back();
    }

    Ref pop()
    {
        auto r = top();
        stack.pop_back();
        return r;
    }

    std::vector<Ref> marked()
    {
        auto it = std::find(stack.rbegin(), stack.rend(), mark);
        if (it == stack.rend())
            invalid("missing mark");
        std::vector<Ref> items(it.base(), stack.end());
        stack.erase(it.base() - 1, stack.end());
        return items;
    }

    Ref container(Kind k, std::vector<Ref> items)
    {
        if (k == Kind::Dict && items.size() % 2)
            invalid("incomplete mapping");
        auto r         = make(k);
        arena[r].items = std::move(items);
        return r;
    }

    void append(Kind k, std::vector<Ref> items)
    {
        auto &v = arena[top()];
        if (v.kind == Kind::Inert)
            return;
        if (v.kind != k || (k == Kind::Dict && items.size() % 2))
            invalid("invalid container");
        v.items.insert(v.items.end(), items.begin(), items.end());
    }

    Ref text(Kind k, std::string s)
    {
        auto r        = make(k);
        arena[r].text = std::move(s);
        return r;
    }

    Ref integer(int64_t n)
    {
        auto r          = make(Kind::Int);
        arena[r].number = n;
        return r;
    }

    uint64_t natural(Ref r) const
    {
        if (at(r).kind != Kind::Int || at(r).number < 0)
            invalid("invalid tensor dimension");
        return static_cast<uint64_t>(at(r).number);
    }

    std::vector<uint64_t> dims(Ref r) const
    {
        if (at(r).kind != Kind::Tuple)
            invalid("expected dimensions");
        std::vector<uint64_t> d;
        for (auto x : at(r).items) d.push_back(natural(x));
        return d;
    }

    Ref persistent(Ref pid);
    Ref reduce(Ref fn, Ref args);
};

Ref Pickle::persistent(Ref pid)
{
    const auto &a = at(pid).items;
    if (at(pid).kind != Kind::Tuple || a.size() < 5 || at(a[0]).text != "storage")
        unsupported("persistent object");
    if (a.size() > 5 && at(a[5]).kind != Kind::Inert)
        unsupported("legacy storage view");
    const auto   name = key(a[2]);
    TorchStorage s{dtype(at(a[1]).text), natural(a[4])};
    const auto [it, ok] = storages.emplace(name, s);
    if (!ok && (it->second.count != s.count || it->second.type != s.type))
        invalid("conflicting shared storage");
    return text(Kind::Storage, name);
}

Ref Pickle::reduce(Ref fn, Ref args)
{
    if (at(args).kind != Kind::Tuple)
        invalid("expected reducer arguments");
    const auto *a    = &at(args).items;
    std::string name = at(fn).kind == Kind::Global ? at(fn).text : std::string{};
    if (name == "collections.OrderedDict")
    {
        std::vector<Ref> pairs;
        if (!a->empty())
        {
            if (a->size() != 1)
                invalid("invalid OrderedDict");
            for (auto pair : at(a->front()).items)
            {
                const auto &p = at(pair).items;
                if (p.size() != 2)
                    invalid("invalid OrderedDict pair");
                pairs.insert(pairs.end(), p.begin(), p.end());
            }
        }
        return container(Kind::Dict, std::move(pairs));
    }
    if (name == "torch._utils._rebuild_parameter" || name == "torch._utils._rebuild_parameter_with_state")
    {
        if (a->empty() || (at(a->front()).kind != Kind::Tensor && at(a->front()).kind != Kind::UnsupportedTensor))
            invalid("invalid Parameter");
        return a->front();
    }
    if (name == "torch._tensor._rebuild_from_type_v2")
    {
        if (a->size() < 3 || at((*a)[0]).kind != Kind::Global || at((*a)[2]).kind != Kind::Tuple)
            invalid("invalid tensor subclass");
        name = at((*a)[0]).text;
        a    = &at((*a)[2]).items;
    }
    if (name != "torch._utils._rebuild_tensor" && name != "torch._utils._rebuild_tensor_v2"
        && name != "torch._utils._rebuild_tensor_v3")
        return name.starts_with("torch._utils._rebuild_") ? text(Kind::UnsupportedTensor, name) : make(Kind::Inert);
    if (a->size() < 4 || at((*a)[0]).kind != Kind::Storage)
        invalid("invalid tensor rebuild");
    const auto storage = at((*a)[0]).text;
    auto       type    = storages.at(storage).type;
    if (name == "torch._utils._rebuild_tensor_v3")
    {
        if (a->size() < 7)
            invalid("missing tensor dtype");
        type = dtype(at((*a)[6]).text);
    }
    if (type == WeightScalar::Untyped)
        unsupported("untyped tensor without dtype");
    TorchTensor t{storage, type, natural((*a)[1]), dims((*a)[2]), dims((*a)[3])};
    if (t.shape.size() != t.strides.size())
        invalid("shape/stride rank mismatch");
    auto r          = make(Kind::Tensor);
    arena[r].tensor = std::move(t);
    return r;
}

Ref Pickle::read()
{
    if (word(1) != 0x80)
        invalid("missing protocol header");
    const auto protocol = word(1);
    if (protocol < 2 || protocol > 5)
        unsupported("pickle protocol " + std::to_string(protocol));
    for (;;)
    {
        if (frameEnd == pos)
            frameEnd = 0;
        const auto op = word(1);
        switch (op)
        {
        case '.':
            if (stack.size() != 1 || (frameEnd && frameEnd != pos))
                invalid("invalid STOP");
            return top();
        case 0x95:
        {
            if (frameEnd)
                invalid("nested frame");
            auto n = word(8);
            if (n > maxMetadata - pos)
                invalid("invalid frame length");
            frameEnd = pos + n;
            break;
        }
        case '(':
            stack.push_back(mark);
            break;
        case '0':
            if (stack.empty())
                invalid("POP on empty stack");
            stack.pop_back();
            break;
        case '1':
            (void)marked();
            break;
        case '2':
            stack.push_back(top());
            break;
        case 'N':
            stack.push_back(make(Kind::Inert));
            break;
        case 0x88:
        case 0x89:
            stack.push_back(integer(op == 0x88));
            break;
        case 'J':
            stack.push_back(integer(std::bit_cast<int32_t>(static_cast<uint32_t>(word(4)))));
            break;
        case 'K':
        case 'M':
            stack.push_back(integer(static_cast<int64_t>(word(op == 'K' ? 1 : 2))));
            break;
        case 0x8a:
        case 0x8b:
        {
            auto n = word(op == 0x8a ? 1 : 4);
            if (n > 8)
            {
                stack.push_back(text(Kind::Big, bytes(n)));
                break;
            }
            auto v = word(static_cast<unsigned>(n));
            if (n && n < 8 && (v & (uint64_t{1} << (n * 8 - 1))))
                v |= ~uint64_t{} << (8 * n);
            stack.push_back(integer(std::bit_cast<int64_t>(v)));
            break;
        }
        case 'G':
            (void)word(8);
            stack.push_back(make(Kind::Inert));
            break;
        case 'X':
        case 'U':
        case 'T':
        case 0x8c:
        case 0x8d:
            stack.push_back(text(Kind::Text, bytes(word(op == 0x8d ? 8 : op == 'U' || op == 0x8c ? 1 : 4))));
            break;
        case 'C':
        case 'B':
        case 0x8e:
        case 0x96:
            (void)bytes(word(op == 'C' ? 1 : op == 'B' ? 4 : 8));
            stack.push_back(make(Kind::Inert));
            break;
        case 'c':
        {
            auto module = line();
            auto member = line();
            stack.push_back(text(Kind::Global, module + "." + member));
            break;
        }
        case 0x93:
        {
            auto member = pop();
            auto module = pop();
            if (at(member).kind != Kind::Text || at(module).kind != Kind::Text)
                invalid("invalid STACK_GLOBAL");
            stack.push_back(text(Kind::Global, at(module).text + "." + at(member).text));
            break;
        }
        case 'q':
        case 'r':
        case 0x94:
        {
            auto id  = op == 0x94 ? memo.size() : word(op == 'q' ? 1 : 4);
            memo[id] = top();
            break;
        }
        case 'h':
        case 'j':
        {
            auto it = memo.find(word(op == 'h' ? 1 : 4));
            if (it == memo.end())
                invalid("missing memo reference");
            stack.push_back(it->second);
            break;
        }
        case ')':
        case ']':
        case '}':
        case 0x8f:
            stack.push_back(make(op == ')'   ? Kind::Tuple
                                 : op == ']' ? Kind::List
                                 : op == '}' ? Kind::Dict
                                             : Kind::Set));
            break;
        case 't':
        case 'l':
        case 'd':
        case 0x91:
            stack.push_back(container(op == 't'   ? Kind::Tuple
                                      : op == 'l' ? Kind::List
                                      : op == 'd' ? Kind::Dict
                                                  : Kind::Set,
                                      marked()));
            break;
        case 0x85:
        case 0x86:
        case 0x87:
        {
            std::vector<Ref> tuple(static_cast<size_t>(op - 0x84));
            for (auto it = tuple.rbegin(); it != tuple.rend(); ++it) *it = pop();
            stack.push_back(container(Kind::Tuple, std::move(tuple)));
            break;
        }
        case 'a':
        {
            auto value = pop();
            append(Kind::List, {value});
            break;
        }
        case 's':
        {
            auto value = pop();
            auto k     = pop();
            append(Kind::Dict, {k, value});
            break;
        }
        case 'e':
        case 'u':
        case 0x90:
        {
            auto seq = marked();
            append(op == 'u' ? Kind::Dict : op == 'e' ? Kind::List : Kind::Set, std::move(seq));
            break;
        }
        case 'Q':
        {
            auto pid = pop();
            stack.push_back(persistent(pid));
            break;
        }
        case 'R':
        {
            auto args = pop();
            auto fn   = pop();
            stack.push_back(reduce(fn, args));
            break;
        }
        case 0x81:
        case 0x92:
        {
            if (op == 0x92)
                (void)pop();
            (void)pop();
            (void)pop();
            stack.push_back(make(Kind::Inert));
            break;
        }
        case 'b':
            (void)pop();
            (void)top();
            break; // Object attributes are not model parameters.
        default:
            throw Exception(Status::ERROR_NOT_IMPLEMENTED, "Unsupported PyTorch pickle opcode 0x%02x at offset %lld",
                            static_cast<unsigned>(op), static_cast<long long>(start) + static_cast<long long>(pos) - 1);
        }
        if (stack.size() > 1000000 || memo.size() > 1000000)
            invalid("metadata stack or memo limit");
    }
}
} // namespace

TorchState readTorchState(std::istream &in, const std::string &key)
{
    Pickle     p(in);
    auto       root = p.read();
    TorchState result{std::move(p.storages), {}};
    auto       select = [&](Ref r)
    {
        const auto &d = p.at(r);
        if (d.kind != Kind::Dict)
            return false;
        for (size_t i = 0; i < d.items.size(); i += 2)
        {
            const auto &k = p.at(d.items[i]), &v = p.at(d.items[i + 1]);
            if (k.kind == Kind::Text && v.kind == Kind::UnsupportedTensor)
                unsupported("tensor " + k.text + " (" + v.text + ")");
            if (k.kind == Kind::Text && v.kind == Kind::Tensor && !result.tensors.emplace(k.text, *v.tensor).second)
                invalid("duplicate tensor name");
        }
        return !result.tensors.empty();
    };
    if (!key.empty())
    {
        auto sub = p.field(root, key);
        if (!sub || !select(*sub))
            invalid("requested state dictionary not found");
    }
    else if (!select(root))
    {
        for (auto name :
             {"model", "state_dict", "model_state_dict", "ema", "model_ema", "teacher", "student", "module"})
        {
            auto sub = p.field(root, name);
            if (!sub)
                continue;
            if (select(*sub))
                break;
            for (auto nested : {"module", "state_dict"})
            {
                auto s = p.field(*sub, nested);
                if (s && select(*s))
                    break;
            }
            if (!result.tensors.empty())
                break;
        }
    }
    if (result.tensors.empty())
        invalid("no supported model state dictionary");
    return result;
}

bool readLegacyBigEndian(std::istream &in)
{
    Pickle      magic(in);
    const auto &m = magic.at(magic.read());
    if (m.kind != Kind::Big || m.text != std::string("\x6c\xfc\x9c\x46\xf9\x20\x6a\xa8\x50\x19", 10))
        invalid("invalid legacy magic");
    Pickle      protocol(in);
    const auto &v = protocol.at(protocol.read());
    if (v.kind != Kind::Int || v.number != 1001)
        invalid("unsupported legacy format version");
    Pickle info(in);
    auto   endian = info.field(info.read(), "little_endian");
    if (!endian || info.at(*endian).kind != Kind::Int || (info.at(*endian).number != 0 && info.at(*endian).number != 1))
        invalid("invalid legacy byte order");
    return !info.at(*endian).number;
}

std::vector<std::string> readLegacyStorageOrder(std::istream &in)
{
    Pickle      p(in);
    const auto &v = p.at(p.read());
    if (v.kind != Kind::List && v.kind != Kind::Tuple)
        invalid("missing legacy storage list");
    std::vector<std::string> keys;
    for (auto r : v.items) keys.push_back(p.key(r));
    return keys;
}
} // namespace irt::model::priv
