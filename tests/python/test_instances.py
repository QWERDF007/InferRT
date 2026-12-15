"""Instance masks must survive the next inference and refer to the supplied image."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import shutil

import cv2
import numpy as np
import pytest

from helpers.model_integration import ensure_yolo_wts, require_file
from helpers.vision import ensure_module_path


@pytest.fixture(scope="module")
def sdk(build_dir):
    ensure_module_path(build_dir)
    import inferrt
    return inferrt


def test_invalid_threshold_rejected_before_loading(sdk, tmp_path):
    with pytest.raises(sdk.InferRTError, match="mask"):
        sdk.InstanceSegmenter.load(str(tmp_path / "missing.engine"), mask_threshold=float("nan"))


@pytest.mark.integration
@pytest.mark.slow
def test_rf_batch_matches_single_and_preserves_views(sdk, model_root, repo_root):
    path = require_file(model_root / "rfdetr/rf-detr-seg-nano.pt", "RF-DETR-Seg Nano")
    assets = repo_root / "assets"
    names = (assets / "coco80.names").read_text().splitlines()
    segment = sdk.InstanceSegmenter.load(str(path), model="rfdetr_seg_nano", labels=names, max_batch=2)
    assert segment.input_size == (312, 312)
    bus = cv2.imread(str(assets / "pics/bus.jpg"))[:, 4:-4]
    dog = cv2.imread(str(assets / "pics/dog.jpg"))
    assert not bus.flags.c_contiguous
    rows = segment.batch([bus, dog], copy=False)
    held = next(obj.mask for obj in rows[0] if obj.label == "bus" and obj.class_id == 6)
    assert held.dtype == np.uint8 and held.shape == bus.shape[:2]
    assert 0 < cv2.countNonZero(held) < held.size
    assert set(np.unique(held)) == {0, 255}
    assert any(obj.class_id == 18 and obj.label == "dog" for obj in rows[1])
    saved = held.copy()
    del rows
    assert segment(bus, min_score=1.) == []
    with pytest.raises(sdk.InferRTError):
        segment.batch([bus, dog, dog])
    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(segment, [dog, bus])
    assert any(obj.label == "dog" for obj in first)
    again = next(obj.mask for obj in second if obj.label == "bus")
    with segment.stream(batch_size=2, batch_wait_ms=5000) as stream:
        del segment
        one, two = stream.submit(bus), stream.submit(dog)
        assert two.wait_for(3000)
    assert any(obj.label == "dog" and obj.mask.shape == dog.shape[:2] for obj in two.result())
    streamed = next(obj.mask for obj in one.result() if obj.label == "bus")
    np.testing.assert_array_equal(streamed, saved)

    async def read_masks():
        result = await one
        return next(obj.mask for obj in result if obj.label == "bus")

    awaited = asyncio.run(read_masks())
    assert not np.shares_memory(streamed, awaited)
    np.testing.assert_array_equal(awaited, saved)
    np.testing.assert_array_equal(held, saved)
    assert cv2.countNonZero(held & again) / cv2.countNonZero(held | again) > .98


@pytest.mark.integration
@pytest.mark.slow
def test_native_yolo_masks_match_ultralytics(sdk, repo_root, model_root, build_dir, ultralytics_repo, tmp_path,
                                           monkeypatch):
    monkeypatch.setenv("YOLO_AUTOINSTALL", "False")
    checkpoint = tmp_path / "yolov8n-seg.pt"
    shutil.copyfile(require_file(model_root / "yolov8" / checkpoint.name, "YOLOv8n-Seg"), checkpoint)
    weights = ensure_yolo_wts(repo_root=repo_root, build_dir=build_dir, model_root=tmp_path,
                              model_name="yolov8n_seg", checkpoint=checkpoint, ultralytics_repo=ultralytics_repo)
    if ultralytics_repo.exists():
        monkeypatch.syspath_prepend(str(ultralytics_repo))
    from ultralytics import YOLO

    image = cv2.imread(str(repo_root / "assets/pics/bus.jpg"))
    ref = YOLO(str(checkpoint)).predict(image, device="cpu", conf=.5, iou=.5, imgsz=640, rect=False,
                                        retina_masks=True, verbose=False)[0]
    segment = sdk.InstanceSegmenter.load(str(weights), model="yolov8n_seg", min_score=.5)
    hits = segment(image)
    assert len(hits) == len(ref.boxes) > 0
    for hit, box, mask in zip(hits, ref.boxes, ref.masks.data.numpy(), strict=True):
        assert hit.class_id == int(box.cls.item())
        assert hit.score == pytest.approx(box.conf.item(), abs=.005)
        x, y, right, bottom = box.xyxy[0].numpy()
        np.testing.assert_allclose(hit.box, (x, y, right - x, bottom - y), atol=1.)
        actual, expected = hit.mask > 0, mask > 0
        assert np.count_nonzero(actual & expected) / np.count_nonzero(actual | expected) > .95
