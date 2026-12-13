#pragma once

#include "IModel.hpp"

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace irt::model {

/**
 * @brief 公共模型对象的创建函数类型。
 *
 * 具体模型实现只在库内通过注册宏包装为 `IModel`，注册表不暴露私有
 * 实现类型或后端句柄。
 */
using ModelCreator = std::unique_ptr<IModel> (*)();

/** @brief 静态 patch-token 输出规格；零值表示模型未声明 patch-token 输出。 */
struct PatchTokenMetadata
{
    int patch_size{0};
    int channels{0};
};

/// Topology declared by the model. No runtime loading, hardware probe or artifact validation.
enum class ModelBuild
{
    Undeclared,    ///< Creator registered without a topology declaration.
    TensorRT,      ///< Native tensor weights to TensorRT.
    Portable,      ///< Native tensor weights to TensorRT or a portable graph.
    ExternalGraph, ///< Ports and shapes come from an external graph.
    Unavailable    ///< Registered name without a native implementation.
};

struct ModelInfo
{
    std::string                       key;
    std::string                       canonical_key;
    ModelBuild                        build{ModelBuild::Undeclared};
    std::optional<bool>               dynamic_batch; ///< Native TensorRT build only. Absent if not applicable.
    std::optional<PatchTokenMetadata> patch_tokens;
    std::vector<std::string>          features; ///< Common feature keys, not an exhaustive layer list.
};

/// Returns an owned snapshot. Unknown names throw ERROR_INVALID_ARGUMENT.
INFERRT_MODEL_API ModelInfo describeModel(const std::string &name);
/// Includes aliases in the same order as getRegisteredModelNames().
INFERRT_MODEL_API std::vector<ModelInfo> listModels();

/// What the builder controls. This does not measure kernel arithmetic or specify port types.
enum class PrecisionPolicy
{
    Float32NoTF32, ///< Native TensorRT floating point graph, TF32 tactics disabled.
    AllowFloat16,  ///< TensorRT may choose FP16 tactics.
    GraphTypes,    ///< Precision follows the graph without a builder override.
    InferenceHint  ///< OpenVINO receives a precision hint.
};

struct ModelBuildPreview
{
    ModelInfo model;
    ModelRuntime runtime;
    ModelPrecision requested_precision{ModelPrecision::FP32};
    PrecisionPolicy precision_policy{PrecisionPolicy::GraphTypes};
    std::vector<std::string> input_names;
    std::vector<Shape> input_shapes;
    std::vector<std::string> output_names;
};

/// Resolve a build request without weights. External graph ports remain empty until the graph is read.
INFERRT_MODEL_API ModelBuildPreview previewModelBuild(const std::string &name, const IModelConfig &config = {});

/**
 * @brief 模型注册器。
 *
 * 该类通常配合静态对象或注册宏使用，在程序启动时将模型名称与创建函数加入全局工厂表。
 */
class INFERRT_MODEL_API ModelRegistrar
{
public:
    /**
     * @brief 注册一个模型创建器。
     * @param name 模型注册名称。
     * @param creator 模型创建函数。
     * @param patch_tokens 静态 patch-token 输出规格；未提供表示不支持该输出。
     */
    ModelRegistrar(const std::string &name, ModelCreator creator, PatchTokenMetadata patch_tokens = {});
    ModelRegistrar(ModelInfo info, ModelCreator creator);
};

/**
 * @brief 向全局模型注册表注册模型。
 * @param name 模型注册名称。
 * @param creator 模型创建函数。
 * @param patch_tokens 静态 patch-token 输出规格；未提供表示不支持该输出。
 * @return 注册成功返回 true；名称重复或创建函数无效时返回 false。
 */
INFERRT_MODEL_API bool RegisterModel(const std::string &name, ModelCreator creator,
                                     PatchTokenMetadata patch_tokens = {});

/**
 * @brief 查询模型名称是否已注册。
 * @param name 模型名称，查找时会进行大小写归一化。
 * @return 已注册返回 true，否则返回 false。
 */
INFERRT_MODEL_API bool isSupportedModel(const std::string &name);

/** @brief Whether the artifact needs the registered network to interpret its weights. */
INFERRT_MODEL_API bool isModelWeightsFile(const std::filesystem::path &path);

/**
 * @brief 获取当前全局模型注册表中的模型名称。
 * @return 已注册模型名称列表。
 */
INFERRT_MODEL_API std::vector<std::string> getRegisteredModelNames();

/**
 * @brief 查询注册模型的静态 patch-token 规格，不创建模型、后端或读取权重。
 * @throws irt::Exception 模型未注册或未声明 patch-token 输出。
 */
INFERRT_MODEL_API PatchTokenMetadata describePatchTokens(const std::string &name);

/**
 * @brief 根据名称创建模型对象。
 * @param name 模型名称，查找时会进行大小写归一化。
 * @param config 模型初始配置；为空时使用默认配置。
 * @return 成功时返回模型对象，失败时返回 nullptr。
 */
INFERRT_MODEL_API std::unique_ptr<IModel> CreateModel(const std::string &name, std::unique_ptr<IModelConfig> config
                                                                               = std::make_unique<IModelConfig>());

} // namespace irt::model
