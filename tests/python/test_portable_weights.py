"""Offline builds from one checkpoint; every requested backend runs the same image and output contract."""
from time import perf_counter

import numpy as np
import pytest

from helpers.runtime import available_runtime_device_pairs
from helpers.vision import allocate_output_tensors, preprocess_image

pytestmark = [pytest.mark.integration, pytest.mark.slow]

CASES = [
    ("dinov3_vits16", "dinov3/dinov3_vits16.wts", 256),
    ("dinov2_vits14", "dinov2/dinov2_vits14_pretrain.pth", 518),
    ("dinov2_vits14_reg4", "dinov2/dinov2_vits14_reg4_pretrain.pth", 518),
    ("lingbot_vision_vits16", "lingbot-vision/lingbot-vision-vit-small.pt", 512),
    ("rfdetr_nano", "rfdetr/rf-detr-nano.pth", 384),
    ("rfdetr_small", "rfdetr/rf-detr-small.pth", 512),
    ("rfdetr_seg_nano", "rfdetr/rf-detr-seg-nano.pt", 312),
]

@pytest.mark.parametrize("name,relative,side", CASES, ids=[c[0] for c in CASES])
def test_weight_backends(name, relative, side, irt_module, model_root, default_image, compare_runtimes, compare_devices, tmp_path):
    source = model_root / relative
    if not source.is_file():
        pytest.skip(f"Missing offline checkpoint: {source}")
    targets = available_runtime_device_pairs(irt_module, compare_runtimes, compare_devices)
    if ("TENSORRT", "gpu") not in targets or len(targets) < 2:
        pytest.skip("Select TensorRT/GPU and at least one graph backend for comparison")
    targets.remove(("TENSORRT", "gpu"))
    vision = not name.startswith("rfdetr")
    image = np.ascontiguousarray(preprocess_image(default_image, (side, side)))
    runs = [(backend, device, "FP32") for backend, device in [("TENSORRT", "gpu"), *targets]]
    if ("OPENVINO", "gpu") in targets:
        runs.append(("OPENVINO", "gpu", "FP16"))
    failures = []
    for backend, device, precision in runs:
        cfg = irt_module.ModelConfig()
        cfg.runtime = f"{backend.lower()}:{'0' if device == 'gpu' else 'cpu'}"
        cfg.precision = getattr(irt_module.ModelPrecision, precision)
        cfg.input_shape = list(image.shape)
        if vision:
            cfg.feature_only = True
            cfg.feature_tensor_names = ["x_norm_clstoken", "x_norm_patchtokens"]
            cfg.output_tensor_names = cfg.feature_tensor_names
        model = irt_module.create_model(name, config=cfg)
        start = perf_counter()
        model.build(str(source))
        build_ms = 1000 * (perf_counter() - start)
        names = list(model.output_tensor_names())
        output = allocate_output_tensors(model, names)
        start = perf_counter()
        model.infer({"input": image}, output)
        print(f"{name} {cfg.runtime} {precision}: build_ms={build_ms:.1f} infer_ms={1000*(perf_counter()-start):.2f}")
        if backend == "TENSORRT":
            reference = output
        else:
            assert names == list(reference)
            for key, actual in output.items():
                expected = reference[key]
                assert actual.shape == expected.shape
                a, b = actual.ravel().astype(np.float64), expected.ravel().astype(np.float64)
                error, cosine = np.abs(a-b).max(), a.dot(b) / (np.linalg.norm(a)*np.linalg.norm(b))
                limit = (0.0005 if name.startswith('dinov2') or key == 'dets' else
                         0.003 if 'seg' in name else 0.002 if key == 'labels' else 0.001)
                print(f"{name} {cfg.runtime} {key}: max_abs={error:.7g} cosine={cosine:.9f}", flush=True)
                if precision == "FP16":
                    ok = (cosine >= 0.999 and error <= 0.05) if vision else cosine >= 0.99
                else:
                    ok = error <= limit and cosine >= (0.99999 if vision else 0.9999)
                if not ok:
                    failures.append(f"{cfg.runtime}/{precision}/{key}: MaxAE={error:.7g} cosine={cosine:.9f}")
            if not vision and precision == "FP16":
                def top(out):
                    logits = out["labels"][0]
                    q, label = np.unravel_index(logits.argmax(), logits.shape)
                    cx, cy, w, h = out["dets"][0, q]
                    return q, label, np.array([cx-w/2, cy-h/2, cx+w/2, cy+h/2])
                q1, l1, b1 = top(output)
                q2, l2, b2 = top(reference)
                overlap = np.maximum(0, np.minimum(b1[2:], b2[2:])-np.maximum(b1[:2], b2[:2])).prod()
                iou = overlap / ((b1[2:]-b1[:2]).prod() + (b2[2:]-b2[:2]).prod() - overlap)
                if l1 != l2 or iou < 0.95:
                    failures.append(f"FP16 top detection: classes {l1}/{l2}, IoU {iou}")
                if "masks" in output:
                    a, b = output["masks"][0,q1] > 0, reference["masks"][0,q2] > 0
                    if (a & b).sum() < 0.95 * (a | b).sum():
                        failures.append("FP16 top instance mask IoU below 0.95")
            if backend == 'ONNXRUNTIME' and device == 'cpu':
                import onnx
                exported = tmp_path / (name + '.onnx')
                model.save(str(exported))
                onnx.checker.check_model(str(exported), full_check=True)
        del model
    assert not failures, "\n".join(failures)

@pytest.mark.parametrize("target", ["onnxruntime:cpu", "openvino:cpu"])
def test_owned_dynamic_cache(target, irt_module, model_root, default_image, tmp_path, compare_runtimes, compare_devices,
                             monkeypatch):
    import shutil
    backend = "ONNXRUNTIME" if target.startswith("onnxruntime") else "OPENVINO"
    if (backend, "cpu") not in available_runtime_device_pairs(irt_module, compare_runtimes, compare_devices):
        pytest.skip(f"{target} not requested")
    source = model_root / "dinov2/dinov2_vits14_pretrain.pth"
    if not source.is_file():
        pytest.skip(f"Missing checkpoint: {source}")
    weights = tmp_path / source.name
    shutil.copyfile(source, weights)
    graph = weights.with_suffix(".onnx")
    cache = tmp_path / "user-cache"
    monkeypatch.setenv("INFERRT_CACHE_DIR", str(cache))
    image = np.ascontiguousarray(preprocess_image(default_image, (518, 518)))
    cfg = irt_module.ModelConfig()
    cfg.runtime, cfg.input_shape, cfg.dynamic_batch_range = target, list(image.shape), [1, 1, 2]
    def build():
        model = irt_module.create_model("dinov2_vits14", config=cfg)
        model.build_or_load(str(weights))
        return model
    graph.write_bytes(b"external graph")
    model = irt_module.create_model("dinov2_vits14", config=cfg)
    model.build(str(weights))
    sentinel = tmp_path / "export.onnx.tmp"
    sentinel.write_bytes(b"mine")
    exported = tmp_path / "export.onnx"
    model.save(str(exported))
    assert exported.stat().st_size > 0
    model.save(str(exported))  # A matching export pair remains replaceable.
    sidecar = tmp_path / "other.onnx.manifest.json"
    sidecar.write_text('{"owner":"someone else"}', encoding="utf8")
    with pytest.raises(irt_module.InferRTError, match="unowned ONNX"):
        model.save(str(tmp_path / "other.onnx"))
    assert not (tmp_path / "other.onnx").exists()
    assert sidecar.read_text(encoding="utf8") == '{"owner":"someone else"}'
    exported.write_bytes(b"replaced by user")
    with pytest.raises(irt_module.InferRTError, match="unowned ONNX"):
        model.save(str(exported))
    assert exported.read_bytes() == b"replaced by user"
    with pytest.raises(irt_module.InferRTError, match="unowned ONNX"):
        model.save(str(graph))
    assert graph.read_bytes() == b"external graph"
    model = build()
    assert sentinel.read_bytes() == b"mine"
    assert not (tmp_path / ".ov_cache").exists()
    artifact, = cache.rglob("*.onnx")
    stamp = artifact.stat().st_mtime_ns
    reference = model.infer({"input": image}, None)
    del model
    weights = weights.rename(tmp_path / "moved.pth")
    cached = build()
    assert list(cache.rglob("*.onnx")) == [artifact]
    assert artifact.stat().st_mtime_ns == stamp
    result = cached.infer({"input": np.concatenate([image, image])}, None)
    assert result.shape == (2, 384)
    np.testing.assert_allclose(result, np.concatenate([reference,reference]), rtol=1e-3, atol=5e-4)
    artifact.write_bytes(b"truncated")
    recovered = build()
    np.testing.assert_allclose(recovered.infer({"input": image}, None), reference, rtol=1e-3, atol=5e-4)
    assert any(p != artifact and p.stat().st_size > 9 for p in cache.rglob("*.onnx"))
    assert graph.read_bytes() == b"external graph"
