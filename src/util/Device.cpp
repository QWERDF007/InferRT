#include <cpuinfo.h>
#include <inferrt/util/Device.hpp>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace irt::util {
namespace {

// Driver ABI for the unversioned nvmlDeviceGetMemoryInfo entry point.
struct NvmlMemory { unsigned long long total, free, used; };
struct NvmlDevice;

class NvmlSession
{
#ifdef _WIN32
    HMODULE library_ = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    template<class Fn> Fn load(const char *name) const
    {
        return library_ ? reinterpret_cast<Fn>(GetProcAddress(library_, name)) : nullptr;
    }
#else
    void *library_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    template<class Fn> Fn load(const char *name) const
    {
        return library_ ? reinterpret_cast<Fn>(dlsym(library_, name)) : nullptr;
    }
#endif
    using Status = int;
    Status (*init_)() = load<decltype(init_)>("nvmlInit_v2");
    Status (*shutdown_)() = load<decltype(shutdown_)>("nvmlShutdown");
    Status (*getCount_)(unsigned *) = load<decltype(getCount_)>("nvmlDeviceGetCount_v2");
    Status (*getHandle_)(unsigned, NvmlDevice **) = load<decltype(getHandle_)>("nvmlDeviceGetHandleByIndex_v2");
    Status (*getName_)(NvmlDevice *, char *, unsigned) = load<decltype(getName_)>("nvmlDeviceGetName");
    Status (*getMemory_)(NvmlDevice *, NvmlMemory *) = load<decltype(getMemory_)>("nvmlDeviceGetMemoryInfo");
    bool ready_ = init_ && shutdown_ && getCount_ && getHandle_ && getName_ && getMemory_ && init_() == 0;

public:
    NvmlSession() = default;
    NvmlSession(const NvmlSession &) = delete;
    NvmlSession &operator=(const NvmlSession &) = delete;
    ~NvmlSession()
    {
        if (ready_) shutdown_();
        if (library_)
        {
#ifdef _WIN32
            FreeLibrary(library_);
#else
            dlclose(library_);
#endif
        }
    }

    std::vector<std::string> names() const
    {
        unsigned count = 0;
        if (!ready_ || getCount_(&count) != 0) return {};
        std::vector<std::string> result(count);
        for (unsigned i = 0; i < count; ++i)
        {
            NvmlDevice *device = nullptr;
            char name[96]{};
            if (getHandle_(i, &device) == 0 && getName_(device, name, sizeof(name)) == 0) result[i] = name;
        }
        return result;
    }

    uint64_t memory(uint32_t index) const
    {
        NvmlDevice *device = nullptr;
        NvmlMemory info{};
        return ready_ && getHandle_(index, &device) == 0 && getMemory_(device, &info) == 0 ? info.total : 0;
    }
};

const NvmlSession &nvmlSession()
{
    static const NvmlSession session;
    return session;
}

} // namespace

std::vector<std::string> getGPUDeviceNames()
{
    return nvmlSession().names();
}

std::string getCPUDeviceName()
{
    static const bool initialized = cpuinfo_initialize();
    if (!initialized || cpuinfo_get_packages_count() == 0) return {};
    const auto *package = cpuinfo_get_package(0);
    return package ? package->name : "";
}

uint64_t getGPUDeviceMemory(uint32_t index)
{
    return nvmlSession().memory(index);
}

} // namespace irt::util
