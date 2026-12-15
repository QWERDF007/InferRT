"""Model catalog queries need neither weights nor an inference session."""

import json
import shutil

import numpy as np
import pytest

from helpers.model_integration import require_file, resolve_model_file
from helpers.vision import ensure_module_path


@pytest.fixture(scope="module")
def sdk(build_dir):
    ensure_module_path(build_dir)
    import inferrt

    return inferrt


@pytest.mark.parametrize("model", ["dinov3_vits16", "onnx", "resnet18"])
def test_generic_fp8_rejected_before_loading(sdk, model):
    config = sdk.ModelConfig()
    config.precision = sdk.ModelPrecision.FP8
    with pytest.raises(sdk.InferRTError, match="FP8"):
        sdk.create_model(model, config)


@pytest.mark.parametrize("entry", ["preview_model_build", "create_model"])
@pytest.mark.parametrize("key,shape,outputs,reason", [
    ("yolov5", [1, 3, 641, 640], None, "32"),
    ("yolov8", [1, 1, 640, 640], None, "channels"),
    ("yolov8", [1, 3, 524288, 524288], None, "grid"),
    ("yolov8n", None, ["p3", "p4"], "3 output"),
    ("yolov8-seg", None, ["p3", "p4", "p5"], "4 output"),
    ("vit", [2, 3, 224, 224], None, "batch"),
    ("vit", [1, 4, 224, 224], None, "channels"),
    ("vit", [1, 3, 224, 225], None, "patch size 16"),
    ("vit", [1, 3, 1048576, 1048576], None, "token"),
    ("vit", None, ["cls", "extra"], "1 output"),
    ("edge_sam", None, ["masks"], "3 output"),
])
def test_native_contract_rejected_before_weights(sdk, entry, key, shape, outputs, reason):
    config = sdk.ModelConfig()
    if shape:
        config.input_shape = shape
    if outputs:
        config.output_tensor_names = outputs
    with pytest.raises(sdk.InferRTError, match=reason):
        getattr(sdk, entry)(key, config)


@pytest.mark.parametrize("entry", ["preview_model_build", "create_model"])
def test_native_contract_sam_checks_all_inputs(sdk, entry):
    config = sdk.ModelConfig()
    shapes = sdk.preview_model_build("sam2").input_shapes
    shapes[1][1] //= 2
    config.input_shapes = shapes
    with pytest.raises(sdk.InferRTError, match="point_coords"):
        getattr(sdk, entry)("sam2", config)
    shapes = sdk.preview_model_build("sam2").input_shapes
    shapes[0][3] += 2**32
    config.input_shapes = shapes
    with pytest.raises(sdk.InferRTError, match="dimension|size"):
        getattr(sdk, entry)("sam2", config)


@pytest.mark.parametrize("key,feature", [
    ("yolov8", "yolo.model.15"), ("yolov8-seg", "yolo.model.15"), ("edge_sam", "image_embedding"),
])
def test_native_contract_keeps_single_feature_output(sdk, key, feature):
    config = sdk.ModelConfig()
    config.feature_only = True
    config.feature_tensor_names = [feature]
    assert sdk.preview_model_build(key, config).output_names == ["output"]
    sdk.create_model(key, config)


@pytest.mark.parametrize("entry", ["preview_model_build", "create_model"])
@pytest.mark.parametrize("key,bad_feature", [("yolov5", "yolo.model.15"), ("yolov8", "yolo.model.17"),
                                             ("yolov8-seg", "yolo.model.22.cv3.3.0")])
def test_native_contract_rejects_unknown_yolo_layer(sdk, entry, key, bad_feature):
    config = sdk.ModelConfig()
    config.feature_only = True
    config.feature_tensor_names = [bad_feature]
    with pytest.raises(sdk.InferRTError, match=bad_feature):
        getattr(sdk, entry)(key, config)


def test_native_contract_yolo_catalog(sdk):
    assert sdk.describe_model("yolov5n").features == ["yolo.model.17", "yolo.model.20", "yolo.model.23"]
    for key in ["yolov8", "yolov8-seg"]:
        config = sdk.ModelConfig()
        config.feature_only = True
        config.feature_tensor_names = ["yolo.model.15", "yolo.model.22.cv3.2.2"]
        config.output_tensor_names = ["p3", "cls"]
        preview = sdk.preview_model_build(key, config)
        assert set(config.feature_tensor_names) <= set(preview.model.features)
        assert preview.output_names == ["p3", "cls"]


def test_model_error_after_importing_ops(irt_module, ops_module):
    with pytest.raises(irt_module.InferRTError):
        irt_module.create_model("unknown", irt_module.ModelConfig())


def test_native_contract_vit_rejects_unused_input(sdk):
    config = sdk.ModelConfig()
    config.input_tensor_names = ["image", "aux"]
    config.input_shapes = [config.input_shape, [1, 1, 1, 1]]
    with pytest.raises(sdk.InferRTError, match="one input"):
        sdk.preview_model_build("vit", config)


@pytest.mark.integration
@pytest.mark.parametrize("key,layer", [("yolov5n", 17), ("yolov8n", 15)])
def test_native_contract_feature_preview_matches_yolo_engine(sdk, model_root, tmp_path, key, layer):
    source = require_file(model_root / key[:-1] / key / f"{key}.wts", key)
    config = sdk.ModelConfig()
    config.input_shape = [1, 3, 320, 512]
    config.feature_only = True
    config.feature_tensor_names = [f"yolo.model.{layer}"]
    preview = sdk.preview_model_build(key, config)
    model = sdk.create_model(key, config)
    model.build(str(shutil.copyfile(source, tmp_path / source.name)))
    assert list(model.input_tensor_names()) == preview.input_names
    assert list(model.output_tensor_names()) == preview.output_names
    assert list(model.tensor_shape(preview.input_names[0])) == preview.input_shapes[0]
    feature = model.forward_features(np.zeros(config.input_shape, dtype=np.float32))
    assert isinstance(feature, np.ndarray)
    assert feature.shape == (1, 64, 40, 64)
    assert np.isfinite(feature).all()


def test_build_preview_resolves_native_ports_without_mutating_request(sdk):
    config = sdk.ModelConfig()
    config.precision = sdk.ModelPrecision.FP16
    preview = sdk.preview_model_build("yolov8-seg", config)
    assert preview.model.canonical_key == "yolov8n_seg"
    assert preview.input_shapes == [[1, 3, 640, 640]]
    assert preview.output_names == ["output0", "output1", "output2", "proto"]
    assert preview.requested_precision == sdk.ModelPrecision.FP16
    assert preview.precision_policy in (sdk.PrecisionPolicy.FLOAT32_NO_TF32, sdk.PrecisionPolicy.ALLOW_FLOAT16)
    assert config.input_shape == [1, 3, 224, 224]
    assert config.output_tensor_names == ["output"]
    sam = sdk.preview_model_build("sam2")
    assert sam.input_names == ["image", "point_coords", "point_labels", "mask_input", "has_mask_input"]
    assert sam.output_names == ["masks", "iou_predictions", "low_res_masks"]
    assert len(sam.input_shapes) == 5
    graph = sdk.preview_model_build("onnx")
    assert graph.input_shapes == graph.input_names == graph.output_names == []
    assert graph.precision_policy == sdk.PrecisionPolicy.GRAPH_TYPES


@pytest.mark.integration
def test_engine_manifest_distinguishes_policy_and_actual_ports(model_cache, sdk, model_root, tmp_path):
    source = require_file(model_root / "resnet/resnet18-f37072fd.pth", "ResNet-18")
    weights = shutil.copyfile(source, tmp_path / source.name)
    config = sdk.ModelConfig()
    config.precision = sdk.ModelPrecision.FP16
    model = sdk.create_model("resnet18", config)
    model.build_or_load(str(weights))
    path = model_cache()
    manifest = json.loads(path.read_text(encoding="utf8"))
    assert manifest["requested_precision"] == "FP16"
    preview = sdk.preview_model_build("resnet18", config)
    assert manifest["precision_policy"] == preview.precision_policy.name
    assert manifest["compute_precision"] == "unknown"
    assert manifest["input_dtypes"] == model.tensor_dtype(preview.input_names[0]) == "float32"
    assert manifest["output_dtypes"] == model.tensor_dtype(preview.output_names[0]) == "float32"
    stamp = path.stat().st_mtime_ns
    sdk.create_model("resnet18", config).build_or_load(str(weights))
    assert path.stat().st_mtime_ns == stamp


def test_strict_precision_refuses_unverifiable_requests_and_bare_engine(sdk, tmp_path):
    config = sdk.ModelConfig()
    assert not config.strict_precision
    config.strict_precision = True
    config.precision = sdk.ModelPrecision.FP16
    for make in [sdk.preview_model_build, sdk.create_model]:
        with pytest.raises(sdk.InferRTError, match="FP16"):
            make("dinov3_vits16", config)
    config.precision = sdk.ModelPrecision.FP32
    with pytest.raises(sdk.InferRTError, match="FP32"):
        sdk.create_model("onnx", config)
    preview = sdk.preview_model_build("resnet18", config)
    assert preview.precision_policy == sdk.PrecisionPolicy.FLOAT32_NO_TF32
    model = sdk.create_model("resnet18", config)
    with pytest.raises(sdk.InferRTError, match="strict"):
        model.load(str(tmp_path / "missing.engine"))


def test_build_preview_checks_backend_and_features(sdk):
    config = sdk.ModelConfig()
    config.runtime = "onnxruntime:cpu"
    with pytest.raises(sdk.InferRTError, match="portable"):
        sdk.preview_model_build("resnet18", config)
    if not sdk.onnxruntime_enabled:
        with pytest.raises(sdk.InferRTError, match="disabled"):
            sdk.preview_model_build("dinov3_vits16", config)
    else:
        assert sdk.preview_model_build("dinov3_vits16", config).precision_policy == sdk.PrecisionPolicy.GRAPH_TYPES
    config.runtime = "openvino:cpu"
    if not sdk.openvino_enabled:
        with pytest.raises(sdk.InferRTError, match="disabled"):
            sdk.preview_model_build("dinov3_vits16", config)
    else:
        assert sdk.preview_model_build("dinov3_vits16", config).precision_policy == sdk.PrecisionPolicy.INFERENCE_HINT
    config.runtime = "tensorrt:0"
    config.feature_only = True
    config.feature_tensor_names = ["x_norm_clstoken"]
    config.output_tensor_names = ["embedding"]
    assert sdk.preview_model_build("dinov3_vits16", config).output_names == ["embedding"]
    with pytest.raises(sdk.InferRTError, match="feature"):
        sdk.preview_model_build("onnx", config)


def test_registered_names_have_typed_build_contracts(sdk):
    keys = sdk.get_registered_model_names()
    models = sdk.list_models()
    assert [m.key for m in models] == keys
    assert all(m.build != sdk.ModelBuild.UNDECLARED for m in models)
    for m in models:
        canonical = sdk.describe_model(m.canonical_key)
        assert canonical.canonical_key == canonical.key
        assert (m.build, m.dynamic_batch, m.features) == (
            canonical.build, canonical.dynamic_batch, canonical.features)
    dino = sdk.describe_model("  VIT_SMALL_PATCH14_REG4_DINOV2 ")
    assert dino.canonical_key == "dinov2_vits14_reg"
    assert dino.build == sdk.ModelBuild.PORTABLE
    assert dino.dynamic_batch and "x_norm_regtokens" in dino.features
    assert dino.patch_tokens.patch_size == 14 and dino.patch_tokens.channels == 384
    assert sdk.describe_model("vit_small_patch16_dinov3_qkvb").canonical_key == "vit_small_patch16_dinov3"
    assert sdk.describe_model("vit_small_patch16_dinov3").canonical_key != "dinov3_vits16"
    assert sdk.describe_model("sam3").build == sdk.ModelBuild.UNAVAILABLE
    assert sdk.describe_model("onnx").build == sdk.ModelBuild.EXTERNAL_GRAPH
    assert sdk.describe_model("onnx").dynamic_batch is None
    assert sdk.describe_model("sam2").dynamic_batch
    assert sdk.describe_model("vit").dynamic_batch is False
    assert sdk.describe_model("yolov8-seg").canonical_key == "yolov8n_seg"
    assert sdk.describe_model("rfdetr-seg-xxlarge").canonical_key == "rfdetr_seg_2xlarge"
    assert sdk.describe_model("resnet18").patch_tokens is None
    with pytest.raises(sdk.InferRTError, match="Unknown"):
        sdk.describe_model("resnet_missing")


@pytest.mark.parametrize(("name", "feature"), [
    ("dinov2_vits14", "x_norm_regtokens"),
    ("vit_small_patch14_dinov2", "extra_tokens"),
    ("dinov2_vits14_reg4", "x_storage_tokens"),
    ("dinov3_vits16", "x_norm_regtokens"),
    ("lingbot-vision-vit-small", "blocks.12"),
    ("dinov3_vits16", "block01"),
])
def test_invalid_feature_fails_before_loading_weights(sdk, name, feature):
    config = sdk.ModelConfig()
    config.feature_only = True
    config.feature_tensor_names = [feature]
    with pytest.raises(sdk.InferRTError, match=feature):
        sdk.create_model(name, config)


def test_catalog_contains_only_features_accepted_by_the_variant(sdk):
    for key, expected in [
        ("dinov2_vits14", "block11"),
        ("vit_small_patch14_reg4_dinov2", "extra_tokens"),
        ("lingbot-vision-vit-small", "blocks.11"),
        ("dinov3_vits16", "x_storage_tokens"),
        ("alexnet", "pool3"),
        ("vgg11", "block5"),
        ("googlenet", "avgpool"),
    ]:
        features = sdk.describe_model(key).features
        assert expected in features
        for feature in features:
            config = sdk.ModelConfig()
            config.feature_only = True
            config.feature_tensor_names = [feature]
            sdk.create_model(key, config)
    assert sdk.describe_model("onnx").features == []


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(("key", "source", "edge", "extras"), [
    ("dinov2_vits14", "dinov2/dinov2_vits14.wts", 518, None),
    ("vit_small_patch14_reg4_dinov2", "dinov2/dinov2_vits14_reg4.wts", 518, "x_norm_regtokens"),
    ("dinov3_vits16", "dinov3/dinov3_vits16.wts", 224, "x_storage_tokens"),
])
def test_declared_dino_features_are_real_graph_outputs(sdk, model_root, tmp_path, key, source, edge, extras):
    name = source.split("/")[-1]
    weights = resolve_model_file(model_root, (source, f"dinov2/{name[:-4]}_pretrain/{name}"), key)
    features = sdk.describe_model(key).features
    config = sdk.ModelConfig()
    config.feature_only = True
    config.feature_tensor_names = features
    outputs = {f"out_{i}": feature for i, feature in enumerate(features)}
    config.output_tensor_names = list(outputs)
    model = sdk.create_model(key, config)
    model.build(str(shutil.copyfile(weights, tmp_path / weights.name)))
    image = np.random.default_rng(31).standard_normal((1, 3, edge, edge), dtype=np.float32)
    result = model.forward_features(image)
    assert result.keys() == outputs.keys()
    tensors = {outputs[k]: value for k, value in result.items()}
    assert all(np.isfinite(value).all() for value in tensors.values())
    np.testing.assert_array_equal(tensors["input"], image)
    np.testing.assert_array_equal(tensors["block11"], tensors["blocks.11"])
    np.testing.assert_array_equal(tensors["cls"], tensors["x_norm_clstoken"])
    assert tensors["x_norm_patchtokens"].shape == (1, 1369 if edge == 518 else 196, 384)
    if extras:
        assert tensors[extras].shape == (1, 4, 384)
        np.testing.assert_array_equal(tensors["extra_tokens"], tensors[extras])
    else:
        assert "extra_tokens" not in tensors

@pytest.mark.parametrize("task", ["Classifier", "Detector", "InstanceSegmenter"])
def test_image_tasks_refuse_unverified_engine_precision(sdk, task, tmp_path):
    with pytest.raises(sdk.InferRTError, match="precision"):
        getattr(sdk, task).load(str(tmp_path / "missing.engine"), runtime="tensorrt:0",
                                precision=sdk.ModelPrecision.FP16, strict_precision=True)
