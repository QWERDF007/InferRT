"""Numerical parity of independently built TensorRT weight formats."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from helpers.vision import allocate_output_tensors


def run_checkpoint_pair(
    irt: Any, name: str, files: tuple[Path, Path], image: np.ndarray, names: Sequence[str], *, features: bool = False,
) -> list[dict[str, np.ndarray]]:
    """Build both files on one model: each build reads fresh weights and reuses tactic timings."""
    config = irt.ModelConfig()
    config.runtime = "tensorrt:0"
    config.input_shape = list(image.shape)
    if features:
        config.feature_only = True
        config.feature_tensor_names = list(names)
        config.output_tensor_names = list(names)
    model = irt.create_model(name, config=config)
    results = []
    for path in files:
        model.build(str(path))
        assert list(model.input_tensor_names()) == ["input"]
        assert list(model.output_tensor_names()) == list(names)
        outputs = allocate_output_tensors(model, names)
        model.infer({"input": np.ascontiguousarray(image, dtype=np.float32)}, outputs)
        results.append(outputs)
    return results


def compare_checkpoint_outputs(
    direct: dict[str, np.ndarray], exported: dict[str, np.ndarray], reference: dict[str, np.ndarray], *, label: str,
) -> None:
    """Report all three FP32 comparisons; enforce the independent-build format parity contract."""
    assert direct.keys() == exported.keys() == reference.keys(), label
    for name in direct:
        for pair, a, b in (("raw/wts", direct[name], exported[name]), ("raw/torch", direct[name], reference[name]),
                           ("wts/torch", exported[name], reference[name])):
            assert a.shape == b.shape and a.size, (label, name, a.shape, b.shape)
            assert np.isfinite(a).all() and np.isfinite(b).all(), (label, name, pair)
            a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
            delta = np.abs(a - b)
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            cosine = a.dot(b) / norm if norm else float(np.array_equal(a, b))
            print(f"{label}.{name} {pair}: max_abs={delta.max():.8g} mean_abs={delta.mean():.8g} cosine={cosine:.10f}")
            if pair == "raw/wts":
                assert delta.max() <= 1e-5 and cosine >= 0.999999, (label, name, delta.max(), cosine)
