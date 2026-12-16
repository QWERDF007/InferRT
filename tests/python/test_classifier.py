"""Image classification from BGR arrays, checked against torchvision."""

import re
import shutil
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from helpers.model_integration import require_file, require_sample
from helpers.runtime import run_process_capture
from helpers.vision import ensure_module_path


@pytest.fixture(scope="module")
def sdk(build_dir):
    ensure_module_path(build_dir)
    import inferrt
    return inferrt


def test_classifier_rejects_conflicting_class_contract(sdk, tmp_path):
    with pytest.raises(sdk.InferRTError, match="label"):
        sdk.Classifier.load(str(tmp_path / "not_loaded.engine"), labels=["bolt", "nut"], classes=3)


@pytest.mark.integration
def test_external_graph_roi_tokens(sdk, tmp_path):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    graph = h.make_graph([
        h.make_node("AveragePool", ["image"], ["grid"], kernel_shape=[16, 16], strides=[16, 16]),
        h.make_node("Transpose", ["grid"], ["hwc"], perm=[0, 2, 3, 1]),
        h.make_node("Reshape", ["hwc", "dims"], ["x_norm_patchtokens"]),
    ], "tokens", [h.make_tensor_value_info("image", onnx.TensorProto.FLOAT, [1, 3, 32, 32])],
        [h.make_tensor_value_info("x_norm_patchtokens", onnx.TensorProto.FLOAT, [1, 4, 3])],
        [onnx.numpy_helper.from_array(np.array([1, 4, 3], np.int64), "dims")])
    path = tmp_path / "tokens.onnx"
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8), path)
    encoder = sdk.RoiEncoder.load(path, patch_size=16, max_batch=1)
    roi_summary = encoder.execution_summary
    assert set(roi_summary.keys()) == {
        "model_name", "runtime", "device", "requested_precision", "verified_precision",
        "preprocess_backend", "input_memory", "input_width", "input_height",
        "max_batch", "cache_identity", "workspace_bytes",
    }
    assert roi_summary["input_width"] == 32
    assert roi_summary["input_height"] == 32
    assert roi_summary["verified_precision"] == "unverified"
    frame = np.zeros((48, 64, 3), np.uint8)
    frame[:, :32, 2] = 255
    frame[:, 32:, 0] = 255
    rows = encoder(frame, [(2, 2, 27, 41), (34, 2, 27, 41)])
    assert rows.shape == (2, 3)
    np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1., atol=1e-5)
    assert rows[0] @ rows[1] < .9


@pytest.mark.integration
@pytest.mark.parametrize("segment", [False, True])
def test_external_graph_object_tasks(sdk, tmp_path, segment):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    outputs = {"output0" if segment else "output": [16, 12, 10, 8, .9] + ([1] if segment else [])}
    if segment:
        outputs["output1"] = np.ones((1, 1, 6, 8), dtype=np.float32)
    nodes = [h.make_node("ReduceMean", ["pixels"], ["mean"], keepdims=0),
             h.make_node("Mul", ["mean", "zero"], ["bias"])]
    constants = [onnx.numpy_helper.from_array(np.array(0, np.float32), "zero")]
    ports = []
    for name, data in outputs.items():
        array = np.asarray(data, dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1, 1)
        constants.append(onnx.numpy_helper.from_array(array, name + "_values"))
        nodes.append(h.make_node("Add", [name + "_values", "bias"], [name]))
        ports.append(h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, array.shape))
    graph = h.make_graph(nodes, "objects", [
        h.make_tensor_value_info("pixels", onnx.TensorProto.FLOAT, [1, 3, 24, 32])], ports, constants)
    path = tmp_path / "objects.onnx"
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8), path)
    task = (sdk.InstanceSegmenter if segment else sdk.Detector).load(str(path), labels=["part"], classes=1)
    frame = np.zeros((24, 40, 3), dtype=np.uint8)[:, 4:36]
    hit, = task(frame, copy=False)
    assert hit.label == "part" and hit.score == pytest.approx(.9)
    assert hit.box == (11, 8, 10, 8)
    assert task.batch([frame])[0][0].box == hit.box
    if segment:
        assert np.count_nonzero(hit.mask) == 80


@pytest.mark.integration
def test_external_graph_resolves_rectangular_input_and_rgb_logits(sdk, tmp_path):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    graph = h.make_graph(
        [h.make_node("GlobalAveragePool", ["pixels"], ["mean"]),
         h.make_node("Flatten", ["mean"], ["channel_means"])],
        "rgb",
        [h.make_tensor_value_info("pixels", onnx.TensorProto.FLOAT, [1, 3, 24, 32])],
        [h.make_tensor_value_info("channel_means", onnx.TensorProto.FLOAT, [1, 3])],
    )
    path = tmp_path / "rgb.onnx"
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8), path)
    if not sdk.tensorrt_enabled:
        encoder = sdk.Encoder.load(path, model="rgb", feature="channel_means")
        sample = np.zeros((24, 36, 3), dtype=np.uint8)[:, :32]
        sample[:, :, 2] = 255
        assert encoder.feature_dim == 3
        np.testing.assert_allclose(encoder.batch([sample], copy=False)[0], encoder(sample))
        assert np.linalg.norm(encoder(sample)) == pytest.approx(1.)
        if hasattr(sdk, "RoiGallery"):
            gallery = sdk.RoiGallery(encoder)
            blue = sample[:, :, ::-1].copy()
            gallery.add(np.hstack([sample, blue]), [(0, 0, 32, 24), (32, 0, 32, 24)], [81, 73])
            gallery.save(tmp_path / "crops")
            opened = sdk.RoiGallery.open(encoder, tmp_path / "crops")
            assert opened.search(blue)[0].roi_id == 73
            assert opened.search(sample)[0].roi_id == 81
            with pytest.raises(sdk.GalleryError):
                sdk.RoiGallery(encoder, sdk.FlatIndex("gpu"))
    labels = ["red", "green", "blue"]
    classifier = sdk.Classifier.load(str(path), labels=labels)
    assert classifier.input_size == (32, 24)
    image = np.zeros((41, 39, 3), dtype=np.uint8)
    with pytest.raises(sdk.InferRTError):
        classifier.batch([image, image])
    for channel, expected in enumerate([2.24891, 2.42857, 2.64000]):
        image.fill(0)
        image[:, :, 2 - channel] = 255
        item, = classifier(image)
        assert (item.class_id, item.label) == (channel, labels[channel])
        assert item.logit == pytest.approx(expected, abs=.001)


@pytest.mark.integration
def test_external_graph_execution_summary(sdk, tmp_path):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    expected_keys = {
        "model_name", "runtime", "device", "requested_precision", "verified_precision",
        "preprocess_backend", "input_memory", "input_width", "input_height",
        "max_batch", "cache_identity", "workspace_bytes",
    }

    def _assert_summary(summary, explain_text, expected_w, expected_h):
        assert set(summary.keys()) == expected_keys
        for k in ("model_name", "runtime", "device", "requested_precision",
                  "verified_precision", "preprocess_backend", "input_memory", "cache_identity"):
            assert isinstance(summary[k], str) and summary[k]
        assert summary["input_width"] == expected_w
        assert summary["input_height"] == expected_h
        assert summary["max_batch"] >= 1
        assert summary["workspace_bytes"] is None or isinstance(summary["workspace_bytes"], int)
        assert isinstance(explain_text, str)
        assert f"runtime={summary['runtime']}" in explain_text
        assert f"device={summary['device']}" in explain_text
        assert f"precision={summary['requested_precision']}/{summary['verified_precision']}" in explain_text

    cls_graph = h.make_graph(
        [h.make_node("GlobalAveragePool", ["pixels"], ["mean"]),
         h.make_node("Flatten", ["mean"], ["logits"])],
        "rgb_cls",
        [h.make_tensor_value_info("pixels", onnx.TensorProto.FLOAT, [1, 3, 24, 32])],
        [h.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, [1, 3])],
    )
    cls_path = tmp_path / "cls.onnx"
    onnx.save(h.make_model(cls_graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8), cls_path)
    classifier = sdk.Classifier.load(str(cls_path), labels=["r", "g", "b"])
    _assert_summary(classifier.execution_summary, classifier.explain(), 32, 24)

    det_graph = h.make_graph(
        [h.make_node("ReduceMean", ["pixels"], ["mean"], keepdims=0),
         h.make_node("Mul", ["mean", "zero"], ["bias"]),
         h.make_node("Add", ["out_val", "bias"], ["output"])],
        "det",
        [h.make_tensor_value_info("pixels", onnx.TensorProto.FLOAT, [1, 3, 24, 32])],
        [h.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 5, 1])],
        [
            onnx.numpy_helper.from_array(np.array(0, np.float32), "zero"),
            onnx.numpy_helper.from_array(np.array([16, 12, 10, 8, 0.9], np.float32).reshape(1, 5, 1), "out_val"),
        ],
    )
    det_path = tmp_path / "det.onnx"
    onnx.save(h.make_model(det_graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8), det_path)
    detector = sdk.Detector.load(str(det_path), labels=["part"], classes=1)
    _assert_summary(detector.execution_summary, detector.explain(), 32, 24)

    seg_graph = h.make_graph(
        [h.make_node("ReduceMean", ["pixels"], ["mean"], keepdims=0),
         h.make_node("Mul", ["mean", "zero"], ["bias"]),
         h.make_node("Add", ["out0_val", "bias"], ["output0"]),
         h.make_node("Add", ["out1_val", "bias"], ["output1"])],
        "seg",
        [h.make_tensor_value_info("pixels", onnx.TensorProto.FLOAT, [1, 3, 24, 32])],
        [
            h.make_tensor_value_info("output0", onnx.TensorProto.FLOAT, [1, 6, 1]),
            h.make_tensor_value_info("output1", onnx.TensorProto.FLOAT, [1, 1, 6, 8]),
        ],
        [
            onnx.numpy_helper.from_array(np.array(0, np.float32), "zero"),
            onnx.numpy_helper.from_array(np.array([16, 12, 10, 8, 0.9, 1.0], np.float32).reshape(1, 6, 1), "out0_val"),
            onnx.numpy_helper.from_array(np.ones((1, 1, 6, 8), dtype=np.float32), "out1_val"),
        ],
    )
    seg_path = tmp_path / "seg.onnx"
    onnx.save(h.make_model(seg_graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8), seg_path)
    segmenter = sdk.InstanceSegmenter.load(str(seg_path), labels=["part"], classes=1)
    _assert_summary(segmenter.execution_summary, segmenter.explain(), 32, 24)

    enc_runtime = (
        "tensorrt:0"
        if sdk.tensorrt_enabled
        else ("onnxruntime:cpu" if sdk.onnxruntime_enabled else "openvino:cpu")
    )
    enc_model = "onnx" if sdk.tensorrt_enabled else "rgb"
    encoder = sdk.Encoder.load(cls_path, model=enc_model, feature="logits", runtime=enc_runtime)
    _assert_summary(encoder.execution_summary, encoder.explain(), 32, 24)


@pytest.mark.integration
@pytest.mark.slow
def test_native_class_count_must_match_checkpoint(sdk, model_root):
    weights = require_file(model_root / "resnet/resnet18-f37072fd.pth", "ResNet18 checkpoint")
    with pytest.raises(sdk.InferRTError, match="fc.weight"):
        sdk.Classifier.load(str(weights), model="resnet18", classes=2)


@pytest.mark.integration
@pytest.mark.slow
def test_resnet_classifier_matches_torchvision(sdk, model_root, repo_root):
    assets = repo_root / "assets"
    weights = require_file(model_root / "resnet/resnet18-f37072fd.pth", "ResNet18 checkpoint")
    labels = sdk.read_imagenet_labels(str(assets / "imagenet1000_clsidx_to_labels.txt"))
    assert labels[-1] == "toilet tissue, toilet paper, bathroom tissue"
    classifier = sdk.Classifier.load(str(weights), model="resnet18", max_batch=2, labels=labels)
    assert classifier.input_size == (224, 224)
    dog = cv2.imread(str(assets / "pics/dog.jpg"))
    bus = cv2.imread(str(assets / "pics/bus.jpg"))[:, 10:-10]
    assert not bus.flags.c_contiguous
    results = classifier.batch([dog, bus], top_k=3, copy=False)
    assert results[0][0].class_id == 249
    with pytest.raises(sdk.InferRTError, match="top_k"):
        classifier(dog, top_k=0)
    with pytest.raises(ValueError):
        classifier(bus[:, ::-1], copy=False)
    with ThreadPoolExecutor(2) as pool:
        single = list(pool.map(classifier, [dog, bus]))

    import torch
    from torchvision.models import resnet18
    reference = resnet18()
    reference.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    reference.eval()
    rgb = np.stack([cv2.resize(img, (224, 224))[:, :, ::-1] for img in (dog, bus)])
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        logits = reference((x - torch.tensor([.485, .456, .406])[:, None, None])
                           / torch.tensor([.229, .224, .225])[:, None, None])
        scores, ids = torch.softmax(logits, dim=1).topk(3, dim=1)
    for i, row in enumerate(results):
        assert [item.class_id for item in row] == ids[i].tolist()
        assert [item.label for item in row] == [labels[j] for j in ids[i].tolist()]
        np.testing.assert_allclose([item.logit for item in row], logits[i, ids[i]], atol=.05)
        np.testing.assert_allclose([item.score for item in row], scores[i], atol=.01)
        assert len(single[i]) == 1
        assert single[i][0].class_id == row[0].class_id
        assert single[i][0].score == pytest.approx(row[0].score, abs=.005)


@pytest.mark.integration
@pytest.mark.slow
def test_sample_and_saved_engine_use_same_top_k(model_cache, sdk, build_dir, model_root, repo_root, tmp_path):
    assets = repo_root / "assets"
    weights = tmp_path / "resnet18.pth"
    shutil.copyfile(require_file(model_root / "resnet/resnet18-f37072fd.pth", "ResNet18 checkpoint"), weights)
    images = [assets / "pics/dog.jpg", assets / "pics/bus.jpg"]
    label_path = assets / "imagenet1000_clsidx_to_labels.txt"
    run = run_process_capture([
        str(require_sample(build_dir, "classification")), "-m", "resnet18", "-w", str(weights),
        "-i", ",".join(map(str, images)), "-l", str(label_path), "--dump-dir", str(tmp_path / "dump"),
    ], cwd=tmp_path)
    rows = re.findall(r"score: ([^,]+), logit: ([^,]+), label\[(\d+)\]: (.+)", run.stdout)
    assert len(rows) == 6
    engine = str(model_cache().with_name("model.engine"))
    with pytest.raises(sdk.InferRTError, match="classification output"):
        sdk.Classifier.load(engine, classes=2)
    classifier = sdk.Classifier.load(engine, labels=sdk.read_imagenet_labels(str(label_path)))
    results = classifier.batch([cv2.imread(str(path)) for path in images], top_k=3)
    for (score, logit, cls, label), result in zip(rows, [r for row in results for r in row], strict=True):
        assert (int(cls), label) == (result.class_id, result.label)
        assert float(score) == pytest.approx(result.score, abs=1e-4)
        assert float(logit) == pytest.approx(result.logit, abs=1e-3)
