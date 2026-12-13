"""In-memory DINO ROI batches preserve frame boundaries and original row numbers."""

import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

from helpers.model_integration import require_file
from helpers.vision import ensure_module_path


@pytest.fixture(scope="module")
def sdk(build_dir):
    ensure_module_path(build_dir)
    import inferrt

    return inferrt


@pytest.fixture(scope="module")
def weights(request, tmp_path_factory):
    supplied = os.getenv("ROI_DINO_WEIGHTS")
    source = Path(supplied) if supplied else request.getfixturevalue("model_root") / "dinov3/dinov3_vits16.wts"
    require_file(source, "DINOv3 S16")
    # The encoder may create or replace its batch-specific cache beside the weights.
    return Path(shutil.copyfile(source, tmp_path_factory.mktemp("roi") / source.name))


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def encoder(sdk, weights, request):
    instance = sdk.RoiEncoder.load(weights, model="dinov3_vits16", max_batch=4, preprocess=request.param)
    assert f"preprocess={request.param}" in instance.explain()
    return instance


@pytest.fixture
def frames(repo_root):
    bus = cv2.imread(str(repo_root / "assets/pics/bus.jpg"))[:, 5:-3]
    dog = cv2.imread(str(repo_root / "assets/pics/dog.jpg"))
    return bus, dog


@pytest.mark.integration
def test_trace_binds_forward_lanes_to_original_regions(encoder, frames):
    bus, dog = frames
    box = (15, 20, 145, 160)
    invalid = (-100, 0, -10, 60)
    inputs = [(bus, [box, invalid, box]), (dog, []), (dog, [box] * 3)]
    before = encoder.stats()
    trace = encoder.trace(inputs)
    assert encoder.stats().forward_batches - before.forward_batches == 2
    assert trace.plan == encoder.explain()
    assert "512x512" in trace.plan and "x_norm_patchtokens" in trace.plan
    assert trace.uploaded_frames == ([0, 2] if "preprocess=cuda" in trace.plan else [])
    assert [[(v.frame, v.region, v.view) for v in batch] for batch in trace.batches] == [
        [(0, 0, 0), (0, 2, 0), (2, 0, 0), (2, 1, 0)], [(2, 2, 0)]]
    assert trace.frames[0].indices == [0, 2] and trace.frames[0].errors[1]
    assert trace.frames[1].features.shape == (0, 384)
    np.testing.assert_allclose(trace.frames[2].features, encoder(dog, [box] * 3), atol=5e-4)
    skipped = encoder.trace([(dog, [invalid])])
    assert not skipped.batches and not skipped.uploaded_frames and skipped.frames[0].errors
    assert len(trace.batches) == 2
    empty = encoder.trace([])
    assert not empty.frames and not empty.batches and not empty.uploaded_frames


@pytest.mark.integration
def test_shared_encoder_keeps_traces_separate(encoder, frames):
    bus, dog = frames
    box = (15, 20, 145, 160)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(encoder.trace, [[(bus, [box])], [(dog, [box] * 5)]])
    assert [len(batch) for batch in a.batches] == [1]
    assert [len(batch) for batch in b.batches] == [4, 1]
    np.testing.assert_allclose(a.frames[0].features, encoder(bus, [box]), atol=5e-4)
    np.testing.assert_allclose(b.frames[0].features, encoder(dog, [box] * 5), atol=5e-4)


@pytest.mark.integration
def test_three_frames_one_forward_with_an_empty_middle_frame(encoder, frames):
    bus, dog = frames
    assert not bus.flags.c_contiguous
    head = (15, 20, 145, 160)
    body = (40, 235, 745, 660)
    before = encoder.stats()
    first, empty, last = encoder.batch([(bus, [body, head]), (dog, []), (dog, [head])])
    after = encoder.stats()
    assert after.forward_batches - before.forward_batches == 1
    assert after.decoded_images == before.decoded_images == 0
    assert after.encoded_views - before.encoded_views == 3
    assert first.shape == (2, 384) and last.shape == (1, 384)
    assert empty.shape == (0, encoder.feature_dim)
    assert first.dtype == empty.dtype == last.dtype == np.float32
    np.testing.assert_allclose(first[0], encoder(bus, [body])[0], atol=5e-4)
    np.testing.assert_allclose(first[1], encoder(bus, [head])[0], atol=5e-4)
    np.testing.assert_allclose(last, encoder(dog, [head]), atol=5e-4)
    assert np.linalg.norm(first[1] - last[0]) > .1
    assert encoder.batch([]) == []


@pytest.mark.integration
def test_rejected_regions_keep_original_indices_and_do_not_occupy_lanes(encoder, frames):
    bus, dog = frames
    box = (15, 20, 145, 160)
    polygon = [(15, 20), (145, 20), (145, 160), (15, 160)]
    outside = (-100, 0, -10, 60)
    bad = (0, 0, np.nan, 90)
    inputs = [(dog, [outside]), (bus, [box, bad, polygon]), (dog, [box] * 3)]
    before = encoder.stats()
    rejected, mixed, tail = encoder.batch(inputs, return_details=True)
    after = encoder.stats()
    assert after.forward_batches - before.forward_batches == 2
    assert after.encoded_views - before.encoded_views == 5
    assert rejected.features.shape == (0, 384) and rejected.indices == []
    assert rejected.errors[0]
    assert mixed.indices == [0, 2] and list(mixed.errors) == [1]
    assert tail.indices == [0, 1, 2] and tail.errors == {}
    np.testing.assert_allclose(mixed.features[0], mixed.features[1], atol=5e-4)
    np.testing.assert_allclose(tail.features[2], encoder(dog, [box])[0], atol=5e-4)
    with pytest.raises(ValueError, match="frame 1, ROI 1"):
        encoder.batch([(dog, []), (bus, [box, bad])])
    before = encoder.stats()
    assert encoder(bus, [outside], return_details=True).errors[0]
    assert encoder.stats().forward_batches == before.forward_batches


@pytest.mark.integration
def test_stride_reused_storage_and_shared_encoder(encoder, frames):
    bus, dog = frames
    box = (10, 15, 320, 200)
    with pytest.raises(ValueError, match="stride"):
        encoder(bus[:, ::-1], [box], copy=False)
    with pytest.raises(ValueError, match="BGR"):
        encoder(dog[:, :, 0].copy(), [box], return_details=True)
    flipped = encoder(bus[:, ::-1], [box])
    np.testing.assert_allclose(flipped, encoder(bus[:, ::-1].copy(), [box]), atol=5e-4)
    scratch = dog.copy()
    saved = encoder(scratch, [box])
    scratch[:] = 0
    assert np.linalg.norm(encoder(scratch, [box]) - saved) > .1
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(lambda image: encoder(image, [box]), [dog, scratch])
    np.testing.assert_allclose(a, saved, atol=5e-4)
    np.testing.assert_allclose(b, encoder(scratch, [box]), atol=5e-4)


@pytest.mark.integration
def test_detail_views_across_forwards_preserve_one_row_per_region(sdk, weights, frames):
    encoder = sdk.RoiEncoder.load(weights, max_batch=4, max_detail_views=2)
    bus, dog = frames
    narrow = (20, 30, 570, 48)
    trace = encoder.trace([(bus, [narrow]), (dog, [narrow])])
    assert [[(v.frame, v.region, v.view) for v in batch] for batch in trace.batches] == [
        [(0, 0, 0), (0, 0, 1), (0, 0, 2), (1, 0, 0)], [(1, 0, 1), (1, 0, 2)]]
    for batch in trace.batches:
        for v in batch:
            x, y, w, h = v.crop
            height, width = frames[v.frame].shape[:2]
            assert 0 <= x < x + w <= width and 0 <= y < y + h <= height
            x, y, w, h = v.placement
            assert 0 <= x < x + w <= 512 and 0 <= y < y + h <= 512
    first, second = (frame.features for frame in trace.frames)
    assert encoder.stats().encoded_views == 6
    assert encoder.stats().forward_batches == 2
    assert first.shape == second.shape == (1, 384)
    np.testing.assert_allclose(first, encoder(bus, [narrow]), atol=5e-4)
    np.testing.assert_allclose(second, encoder(dog, [narrow]), atol=5e-4)


@pytest.mark.integration
@pytest.mark.slow
def test_detector_boxes_feed_their_own_frame(sdk, weights, frames, request, tmp_path):
    supplied = os.getenv("INFERRT_TEST_YOLOV8N_WTS")
    source = Path(supplied) if supplied else request.getfixturevalue("model_root") / "yolov8/yolov8n/yolov8n.wts"
    require_file(source, "YOLOv8n")
    local = shutil.copyfile(source, tmp_path / source.name)
    detector = sdk.Detector.load(str(local), model="yolov8n", max_batch=2)
    encoder = sdk.RoiEncoder.load(weights, max_batch=4, preprocess="cuda")
    objects = detector.batch(list(frames))
    assert all(objects)
    inputs = [(image, [obj.box for obj in hits]) for image, hits in zip(frames, objects, strict=True)]
    rows = encoder.batch(inputs)
    for matrix, (image, boxes) in zip(rows, inputs, strict=True):
        assert matrix.shape == (len(boxes), encoder.feature_dim)
        np.testing.assert_allclose(matrix[-1], encoder(image, [boxes[-1]])[0], atol=5e-4)
