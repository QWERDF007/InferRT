import json
import os
import shutil

import numpy as np
import pytest

from helpers.model_integration import require_file


def test_same_path_replacement_with_unchanged_timestamp(irt_module, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setenv("INFERRT_CACHE_DIR", str(cache))
    foreign = tmp_path / "graph.engine"
    foreign.write_bytes(b"unrelated")
    onnx = pytest.importorskip("onnx")
    helper = onnx.helper
    port = lambda name: helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 1, 2, 2])

    def run(path, bias):
        add = helper.make_node("Add", ["x", "bias"], ["y"])
        value = helper.make_tensor("bias", onnx.TensorProto.FLOAT, [1], [bias])
        graph = helper.make_graph([add], "cache", [port("x")], [port("y")], [value])
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), path)
        os.utime(path, (1700000000, 1700000000))
        config = irt_module.ModelConfig()
        config.input_shapes = [[1, 1, 2, 2]]
        config.input_tensor_names = ["x"]
        config.output_tensor_names = ["y"]
        model = irt_module.create_model("onnx", config)
        model.build_or_load(str(path))
        image = np.ones((1, 1, 2, 2), dtype=np.float32)
        output = np.empty_like(image)
        model.infer({"x": image}, {"y": output})
        return output.item(0)

    path = tmp_path / "graph.onnx"
    assert [run(path, 1), run(path, 8), run(tmp_path / "new.onnx", 8)] == [2, 9, 9]
    assert foreign.read_bytes() == b"unrelated"
    assert not (tmp_path / "graph.manifest.json").exists()
    manifests = list(cache.rglob("*.manifest.json"))
    assert len(manifests) == 2
    # A valid engine from another graph must not be accepted with the original manifest.
    engines = [p.with_name("model.engine") for p in manifests]
    left, right = [p.read_bytes() for p in engines]
    assert left != right
    engines[0].write_bytes(right)
    engines[1].write_bytes(left)
    assert [run(path, 1), run(path, 8)] == [2, 9]
    manifests = list(cache.rglob("*.manifest.json"))
    assert foreign.read_bytes() == b"unrelated"
    manifest = json.loads(manifests[0].read_text(encoding="utf8"))
    assert manifest["precision_policy"] == "GRAPH_TYPES"
    assert manifest["resolved_inputs"] == "x" and manifest["resolved_outputs"] == "y"
    assert manifest["input_dtypes"] == manifest["output_dtypes"] == "float32"


@pytest.mark.integration
@pytest.mark.parametrize("features", [True, False])
def test_cache_does_not_alias_external_tensor_data(irt_module, tmp_path, monkeypatch, features):
    onnx = pytest.importorskip("onnx")
    monkeypatch.setenv("INFERRT_CACHE_DIR", str(tmp_path / "cache"))
    helper = onnx.helper
    port = lambda name: helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 1, 2, 2])
    bias = onnx.numpy_helper.from_array(np.array([1], dtype=np.float32), "bias")
    add = helper.make_node("Add", ["x", "bias"], ["y"])
    graph = helper.make_graph([add], "cache", [port("x")], [port("y")], [bias])
    path = tmp_path / "external.onnx"
    onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8),
                    path, save_as_external_data=True, location="weights.bin", size_threshold=0)
    config = irt_module.ModelConfig()
    config.input_shapes = [[1, 1, 2, 2]]
    config.input_tensor_names = ["x"]
    if features:
        config.feature_only = True
        config.feature_tensor_names = ["y"]
    config.output_tensor_names = ["y"]
    image = np.ones((1, 1, 2, 2), dtype=np.float32)
    for value in (1, 8):
        np.array([value], dtype=np.float32).tofile(tmp_path / "weights.bin")
        model = irt_module.create_model("onnx", config)
        model.build_or_load(str(path))
        output = np.empty_like(image)
        model.infer({"x": image}, {"y": output})
        np.testing.assert_array_equal(output, image + value)


@pytest.mark.integration
def test_external_graph_records_resolved_port_names_and_different_types(irt_module, tmp_path, model_cache):
    onnx = pytest.importorskip("onnx")
    h, t = onnx.helper, onnx.TensorProto
    path = tmp_path / "cast.onnx"
    graph = h.make_graph(
        [h.make_node("Cast", ["pixels"], ["ids"], to=t.INT32)], "cast",
        [h.make_tensor_value_info("pixels", t.FLOAT, [1, 1, 2, 2])],
        [h.make_tensor_value_info("ids", t.INT32, [1, 1, 2, 2])],
    )
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8), path)
    config = irt_module.ModelConfig()
    config.precision = irt_module.ModelPrecision.FP16
    for _ in range(2):
        model = irt_module.create_model("onnx", config)
        model.build_or_load(str(path))
        manifest = json.loads(model_cache().read_text(encoding="utf8"))
        assert manifest["requested_precision"] == "FP16"
        assert manifest["resolved_inputs"] == "pixels" and manifest["resolved_outputs"] == "ids"
        assert manifest["input_dtypes"] == model.tensor_dtype("pixels") == "float32"
        assert manifest["output_dtypes"] == model.tensor_dtype("ids") == "int32"
        assert manifest["compute_precision"] == "unknown"


@pytest.mark.integration
def test_strict_build_checks_cached_engine_identity(irt_module, model_root, tmp_path, model_cache):
    source = require_file(model_root / "resnet/resnet18-f37072fd.pth", "ResNet-18")
    weights = shutil.copyfile(source, tmp_path / source.name)
    config = irt_module.ModelConfig()
    config.strict_precision = True

    def build():
        model = irt_module.create_model("resnet18", config)
        model.build_or_load(str(weights))
        return json.loads(model_cache().read_text(encoding="utf8"))

    manifest = build()
    path = model_cache()
    assert manifest["precision_policy"] == "FLOAT32_NO_TF32"
    assert manifest["engine_fnv1a64"]
    stamp = path.stat().st_mtime_ns
    assert build() == manifest
    assert path.stat().st_mtime_ns == stamp
    # The binary is still readable. A blind cache load would leave this incorrect digest untouched.
    manifest["engine_fnv1a64"] = "unrelated"
    path.write_text(json.dumps(manifest), encoding="utf8")
    assert build()["engine_fnv1a64"] != "unrelated"
