#include <inferrt/core/Exception.hpp>
#include <inferrt/model/ModelFactory.h>
#include <inferrt/model/ModelFeatures.hpp>
#include "priv/BuildPrecision.hpp"
#include "priv/ONNXModel.hpp"

#include <algorithm>
#include <cctype>
#include <iostream>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <vector>

namespace irt::model {

bool isModelWeightsFile(const std::filesystem::path &path)
{
    auto ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".pt" || ext == ".pth" || ext == ".wts" || ext == ".safetensors";
}

namespace {

struct ModelRegistration
{
    ModelCreator creator;
    ModelInfo    info;
};

using ModelRegistry = std::map<std::string, ModelRegistration>;

struct RegistryHolder
{
    std::shared_mutex mutex;
    ModelRegistry     registry;
};

RegistryHolder &GetRegistryHolder()
{
    static RegistryHolder holder;
    return holder;
}

std::string normalizeModelName(const std::string &name)
{
    const auto first = name.find_first_not_of(" \t\n\r");
    if (first == std::string::npos)
    {
        return "";
    }
    const auto  last    = name.find_last_not_of(" \t\n\r");
    std::string trimmed = name.substr(first, last - first + 1);
    std::transform(trimmed.begin(), trimmed.end(), trimmed.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return trimmed;
}

} // namespace

ModelRegistrar::ModelRegistrar(const std::string &name, ModelCreator creator, PatchTokenMetadata patch_tokens)
{
    RegisterModel(name, creator, patch_tokens);
}

static bool registerModel(ModelInfo info, ModelCreator creator)
{
    info.key = normalizeModelName(info.key);
    if (info.key.empty() || !creator)
        return false;
    info.canonical_key = info.canonical_key.empty() ? info.key : normalizeModelName(info.canonical_key);
    if (info.canonical_key.empty())
        return false;
    if (info.patch_tokens && (info.patch_tokens->patch_size <= 0 || info.patch_tokens->channels <= 0))
        info.patch_tokens.reset();

    auto            &holder = GetRegistryHolder();
    std::unique_lock lock(holder.mutex);
    const auto       key      = info.key;
    auto [it, inserted] = holder.registry.emplace(key, ModelRegistration{creator, std::move(info)});
    if (!inserted)
    {
        std::cerr << "[InferRT::model] Duplicate model registration ignored for key '" << key
                  << "' (existing canonical='" << it->second.info.canonical_key << "', new canonical='"
                  << info.canonical_key << "')" << std::endl;
    }
    return inserted;
}

ModelRegistrar::ModelRegistrar(ModelInfo info, ModelCreator creator)
{
    registerModel(std::move(info), creator);
}

bool RegisterModel(const std::string &name, ModelCreator creator, PatchTokenMetadata patch_tokens)
{
    ModelInfo info;
    info.key          = name;
    info.patch_tokens = patch_tokens;
    return registerModel(std::move(info), creator);
}

ModelInfo describeModel(const std::string &name)
{
    const auto       normalized = normalizeModelName(name);
    auto            &holder     = GetRegistryHolder();
    std::shared_lock lock(holder.mutex);
    const auto       it = holder.registry.find(normalized);
    if (it == holder.registry.end())
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unknown model: %s", name.c_str());
    return it->second.info;
}

std::vector<ModelInfo> listModels()
{
    auto                  &holder = GetRegistryHolder();
    std::shared_lock       lock(holder.mutex);
    std::vector<ModelInfo> models;
    models.reserve(holder.registry.size());
    for (const auto &entry : holder.registry) models.push_back(entry.second.info);
    return models;
}

ModelBuildPreview previewModelBuild(const std::string &name, const IModelConfig &config)
{
    auto info = describeModel(name);
    const auto external = info.build == ModelBuild::ExternalGraph;
    if (info.build == ModelBuild::Unavailable || info.build == ModelBuild::Undeclared)
        throw Exception(Status::ERROR_NOT_IMPLEMENTED, "No declared build path for %s", info.key.c_str());
    if (info.build == ModelBuild::TensorRT && config.runtime().backend() != ModelRuntime::Backend::TensorRT)
        throw Exception(Status::ERROR_NOT_IMPLEMENTED, "No portable graph for %s", info.key.c_str());

    // Reuse the registered variant's normalization, validation and compiled backend selection.
    auto model = CreateModel(info.key, std::make_unique<IModelConfig>(config));
    const auto &resolved = model->modelConfig();
    if (external && resolved.runtime().backend() == ModelRuntime::Backend::TensorRT)
        ONNXModel::validateTensorRTBuild(resolved);
    ModelBuildPreview preview{std::move(info), resolved.runtime(), resolved.precision(),
                              priv::buildPrecisionPolicy(resolved, external), {}, {}, {}};
    if (!external)
    {
        preview.input_names = resolved.inputTensorNames();
        preview.input_shapes = resolved.inputShapes();
        preview.output_names = resolved.outputTensorNames();
    }
    return preview;
}

std::vector<std::string> modelFeatureNames(const std::string &model_key)
{
    const auto       normalized = normalizeModelName(model_key);
    auto            &holder     = GetRegistryHolder();
    std::shared_lock lock(holder.mutex);
    auto             it = holder.registry.find(normalized);
    return it == holder.registry.end() ? std::vector<std::string>{} : it->second.info.features;
}

bool isSupportedModel(const std::string &name)
{
    if (name.empty())
    {
        return false;
    }

    const std::string                   normalized = normalizeModelName(name);
    auto                               &holder     = GetRegistryHolder();
    std::shared_lock<std::shared_mutex> lock(holder.mutex);
    return holder.registry.find(normalized) != holder.registry.end();
}

std::vector<std::string> getRegisteredModelNames()
{
    auto                               &holder = GetRegistryHolder();
    std::shared_lock<std::shared_mutex> lock(holder.mutex);

    std::vector<std::string> names;
    names.reserve(holder.registry.size());
    for (const auto &[name, creator] : holder.registry)
    {
        (void)creator;
        names.push_back(name);
    }
    return names;
}

PatchTokenMetadata describePatchTokens(const std::string &name)
{
    const std::string                   normalized = normalizeModelName(name);
    auto                               &holder     = GetRegistryHolder();
    std::shared_lock<std::shared_mutex> lock(holder.mutex);
    const auto                          it = holder.registry.find(normalized);
    if (it == holder.registry.end())
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Unknown backbone model: %s", name.c_str());
    }
    const auto metadata = it->second.info.patch_tokens;
    if (!metadata)
    {
        throw irt::Exception(irt::Status::ERROR_INVALID_ARGUMENT, "Model '%s' does not declare patch-token metadata",
                             name.c_str());
    }
    return *metadata;
}

std::unique_ptr<IModel> CreateModel(const std::string &name, std::unique_ptr<IModelConfig> config)
{
    if (name.empty())
    {
        return nullptr;
    }

    const std::string normalized = normalizeModelName(name);
    ModelCreator      creator    = nullptr;

    {
        auto                               &holder = GetRegistryHolder();
        std::shared_lock<std::shared_mutex> lock(holder.mutex);
        const auto                          it = holder.registry.find(normalized);
        if (it == holder.registry.end())
        {
            return nullptr;
        }
        creator = it->second.creator;
    }

    if (creator == nullptr)
    {
        throw irt::Exception(irt::Status::ERROR_INTERNAL, "Model creator for '%s' is null", name.c_str());
    }

    auto model = creator();
    if (model == nullptr)
    {
        throw irt::Exception(irt::Status::ERROR_INTERNAL, "Model creator for '%s' returned nullptr", name.c_str());
    }

    if (config)
    {
        model->setModelConfig(std::move(config));
    }
    return model;
}

} // namespace irt::model
