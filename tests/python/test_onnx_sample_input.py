"""Exercise the image sample's dtype gate against a real TensorRT ONNX input."""

from pathlib import Path
import subprocess

import pytest

from helpers.model_integration import require_sample


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_integer_image_rejected_before_preprocessing(build_dir: Path, tmp_path: Path, default_image: Path, backend: str) -> None:
    onnx = pytest.importorskip("onnx")
    helper, dtype = onnx.helper, onnx.TensorProto
    shape = [1, 3, 8, 8]
    graph = helper.make_graph([helper.make_node("Cast", ["input"], ["out"], to=dtype.FLOAT)], "integer_image",
                              [helper.make_tensor_value_info("input", dtype.INT32, shape)],
                              [helper.make_tensor_value_info("out", dtype.FLOAT, shape)])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    path = tmp_path / "int_image.onnx"
    onnx.save(model, path)
    result = subprocess.run([str(require_sample(build_dir, "onnx")), "--onnx-file", str(path),
                             "--image-path", str(default_image), "--preprocess-backend", backend],
                            cwd=tmp_path, capture_output=True, text=True, errors="replace")
    assert result.returncode != 0
    assert f"preprocess={backend}" in result.stdout
    assert "float32/float16 image input only, got int32" in result.stderr.lower()
