"""Stateful GPU/CPU NMS workspace reuse and Model staging pool tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_stateful_nms_parity_and_workspace_reuse(ops_module, device: str) -> None:
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    torch.manual_seed(17)
    xy = torch.rand((256, 2), device=device, dtype=torch.float32) * 200.0
    wh = torch.rand((256, 2), device=device, dtype=torch.float32) * 30.0 + 5.0
    boxes = torch.cat([xy, xy + wh], dim=1).contiguous()
    # Include tied scores to verify deterministic stable ordering parity.
    scores = torch.rand((256,), device=device, dtype=torch.float32)
    scores[10:20] = scores[10]

    nms_op = ops_module.NMS()
    ref = ops_module.nms_v2(boxes, scores, 0.5)
    warm = nms_op(boxes, scores, 0.5)
    assert warm.device.type == device
    torch.testing.assert_close(warm.cpu(), ref.cpu(), rtol=0, atol=0)

    before = nms_op.workspace_stats()
    for _ in range(10):
        out = nms_op(boxes, scores, 0.5)
        torch.testing.assert_close(out.cpu(), ref.cpu(), rtol=0, atol=0)
    after = nms_op.workspace_stats()

    if device == "cuda":
        assert after["allocations"] == before["allocations"]
        assert after["reuses"] >= before["reuses"] + 10
        assert after["workspace_bytes"] > 0
    else:
        assert after["allocations"] == 0


def test_model_staging_buffer_reuse_and_clear(irt_module) -> None:
    engine_path = Path("F:/models/yolov8/yolov8n/yolov8n.engine")
    if not engine_path.is_file():
        pytest.skip(f"Test engine not present: {engine_path}")

    model = irt_module.create_model("yolov8n")
    model.load(str(engine_path))
    assert model.staging_allocations == 0

    rng = np.random.default_rng(7)
    inp = rng.standard_normal((1, 3, 640, 640), dtype=np.float32)
    first = model.infer(inp, None)
    allocs_after_warmup = model.staging_allocations
    assert allocs_after_warmup > 0

    for _ in range(5):
        out = model.infer(inp, None)
        assert model.staging_allocations == allocs_after_warmup
        for k in first:
            np.testing.assert_array_equal(out[k], first[k])

    model.clear_staging_buffers()
    reloaded = model.infer(inp, None)
    assert model.staging_allocations > allocs_after_warmup
    for k in first:
        np.testing.assert_array_equal(reloaded[k], first[k])
