#pragma once

#include "ModelFactory.hpp"

namespace irt::model::detail {

template<class Model>
const char *canonicalModelKey()
{
    if constexpr (requires { typename Model::AliasOf; })
        return canonicalModelKey<typename Model::AliasOf>();
    else if constexpr (requires { Model::canonicalKey(); })
        return Model::canonicalKey();
    else
        return Model::key();
}

template<class Model>
ModelInfo registeredModelInfo()
{
    ModelInfo info;
    info.key           = Model::key();
    info.canonical_key = canonicalModelKey<Model>();
    if constexpr (requires {
                      Model::buildPath;
                      Model::dynamicBatch;
                  })
    {
        info.build = Model::buildPath;
        if (info.build == ModelBuild::TensorRT || info.build == ModelBuild::Portable)
            info.dynamic_batch = Model::dynamicBatch;
    }
    if constexpr (requires { Model::patchTokenSpec(); })
    {
        const auto spec   = Model::patchTokenSpec();
        info.patch_tokens = PatchTokenMetadata{spec.patch_size, spec.embed_dim};
        if constexpr (requires { Model::commonFeatures(spec); })
            info.features = Model::commonFeatures(spec);
    }
    else if constexpr (requires { Model::commonFeatures(); })
        info.features = Model::commonFeatures();
    return info;
}

} // namespace irt::model::detail

/**
 * @brief 注册模型实现类到全局模型工厂。
 *
 * MODEL_CLASS 必须位于 irt::model 命名空间内，继承自模型内部实现基类，
 * 并提供静态成员函数 key() 作为注册名称。该宏通常放在模型实现的 .cpp 文件中。
 * 可选静态 patchTokenSpec() 提供含 patch_size/embed_dim 的结构规格；注册时不构造模型。
 *
 * @param MODEL_CLASS 模型实现类名。
 */
#define INFERRT_REGISTER_MODEL(MODEL_CLASS)                                                             \
    namespace {                                                                                         \
    std::unique_ptr<::irt::model::IModel> Create##MODEL_CLASS()                                         \
    {                                                                                                   \
        return ::irt::model::IModel::fromImplementation(std::make_unique<::irt::model::MODEL_CLASS>()); \
    }                                                                                                   \
    [[maybe_unused]] const ::irt::model::ModelRegistrar registered_##MODEL_CLASS(                       \
        ::irt::model::detail::registeredModelInfo<::irt::model::MODEL_CLASS>(), &Create##MODEL_CLASS);  \
    }
