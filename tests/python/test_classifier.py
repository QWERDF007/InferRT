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
def test_sample_and_saved_engine_use_same_top_k(sdk, build_dir, model_root, repo_root, tmp_path):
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
    engine = str(weights.with_suffix(".engine"))
    with pytest.raises(sdk.InferRTError, match="classification output"):
        sdk.Classifier.load(engine, classes=2)
    classifier = sdk.Classifier.load(engine, labels=sdk.read_imagenet_labels(str(label_path)))
    results = classifier.batch([cv2.imread(str(path)) for path in images], top_k=3)
    for (score, logit, cls, label), result in zip(rows, [r for row in results for r in row], strict=True):
        assert (int(cls), label) == (result.class_id, result.label)
        assert float(score) == pytest.approx(result.score, abs=1e-4)
        assert float(logit) == pytest.approx(result.logit, abs=1e-3)
