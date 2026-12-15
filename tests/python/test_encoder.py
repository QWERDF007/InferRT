"""Exercise the installed image encoder with real weights and OpenCV views."""

import asyncio
import json
import shutil
import subprocess
import sys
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
def weights(model_root, tmp_path_factory):
    source = model_root / "dinov3/dinov3_vits16.wts"
    require_file(source, "DINOv3 S16")
    return shutil.copyfile(source, tmp_path_factory.mktemp("encoder") / source.name)


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def encoder(sdk, weights, request):
    return sdk.Encoder.load(weights, model="dinov3_vits16", max_batch=2, preprocess=request.param)


@pytest.fixture(scope="module", params=["cpu", "cuda"])
def reference_encoder(sdk, weights, request):
    # Compare different TensorRT batch shapes at explicitly selected FP32 precision.
    return sdk.Encoder.load(weights, model="dinov3_vits16", max_batch=2, preprocess=request.param,
                            precision=sdk.ModelPrecision.FP32)


@pytest.fixture
def image():
    return cv2.imread(str(Path(__file__).resolve().parents[2] / "assets/pics/bus.jpg"))


@pytest.mark.integration
def test_region_matcher_finds_other_resistors_after_exclusion(sdk, reference_encoder):
    encoder = reference_encoder
    image = cv2.imread(str(Path(__file__).resolve().parents[2] / "assets/pics/shape2.jpg"))
    roi = (949, 75, 460, 163)
    sample = image[75:238, 949:1409]
    matcher = sdk.RegionMatcher(encoder)
    hits = matcher.find(image, sample, exclude=roi, top_k=3, copy=False)
    assert len(hits) == 3
    assert all(hits[i].score >= hits[i + 1].score for i in range(2))
    for hit in hits:
        x, y, w, h = hit.bbox
        assert hit.center == pytest.approx((x + (w - 1) / 2, y + (h - 1) / 2))
        assert not (949 <= hit.center[0] < 1409 and 75 <= hit.center[1] < 238)
        reference = encoder(sample) @ encoder(image[y:y+h, x:x+w])
        assert hit.score == pytest.approx(reference, abs=3e-4)
    # LabelMe marks two columns of resistors. Verify the best result against an independent annotation.
    annotations = Path(__file__).resolve().parents[2] / "assets/数据/标注数据/annotations/shape2.json"
    boxes = json.loads(annotations.read_text(encoding="utf-8-sig"))["shapes"]
    cx, cy = hits[0].center
    assert any(a < cx < c and b < cy < d for (a, b), (c, d) in (s["points"] for s in boxes[1:]))


@pytest.mark.integration
def test_region_matcher_keeps_both_exact_copies_unless_excluded(sdk, encoder, image):
    matcher = sdk.RegionMatcher(encoder)
    sample = image[130:195, 260:333]
    scene = np.zeros((150, 290, 3), dtype=np.uint8)
    scene[20:85, 30:103] = scene[85:, 217:] = sample
    corner = (217, 85, 73, 65)
    other = (30, 20, 73, 65)
    hits = matcher.find(scene, scene[85:, 217:], min_score=.995)
    assert {hit.bbox for hit in hits} == {corner, other}
    only = matcher.find(scene, sample.copy(), exclude=corner, top_k=1, min_score=.995)
    assert [hit.bbox for hit in only] == [other]
    assert not matcher.find(sample, sample, exclude=(0, 0, 73, 65))


@pytest.mark.integration
def test_region_matcher_rejects_invalid_inputs_before_matching(sdk, encoder, image):
    matcher = sdk.RegionMatcher(encoder)
    sample = image[:64, :64]
    for bad in ({"top_k": 0}, {"min_score": np.nan}, {"exclude": (-1, 0, 10, 10)},
                {"exclude": (1, 1, 2**31 - 1, 5)}):
        with pytest.raises(sdk.InferRTError):
            matcher.find(image, sample, **bad)
    with pytest.raises(ValueError, match="stride"):
        matcher.find(image, sample[::-1], copy=False)
    with pytest.raises(sdk.InferRTError, match="BGR"):
        matcher.find(image, sample[:, :, 0].copy())
    assert not matcher.find(sample, image)


@pytest.mark.integration
def test_region_ranking_replays_without_images_or_model(sdk, weights, image):
    task = sdk.Encoder.load(weights, model="dinov3_vits16", max_batch=2)
    matcher = sdk.RegionMatcher(task)
    tile = image[130:195, 260:333]
    scene = np.zeros((150, 290, 3), dtype=np.uint8)
    scene[20:85, 30:103] = scene[85:, 217:] = tile
    first = matcher.rank(scene, tile, copy=False)
    with pytest.raises(sdk.InferRTError, match="NCC"):
        matcher.rank(scene, tile, source=sdk.RegionSource.PATCH)
    second = matcher.rank(scene, tile, exclude=(217, 85, 73, 65))
    expected = matcher.find(scene, tile, top_k=2, min_score=.995)
    scene.fill(0)
    image.fill(0)
    del task, matcher, tile, scene
    assert len(first.select(top_k=1)) == 1
    assert [h.bbox for h in second.select(min_score=.995)] == [(30, 20, 73, 65)]
    assert [h.bbox for h in first.select(min_score=.995)] == [h.bbox for h in expected]
    evidence = first.candidates
    assert [c.rank for c in evidence[:2]] == [1, 2]
    assert all(c.source == sdk.RegionSource.NCC and c.proposal_score > .99 for c in evidence[:2])
    assert evidence[0].match.bbox == expected[0].bbox
    evidence.clear()
    assert len(first.candidates) >= 2
    with pytest.raises(sdk.InferRTError, match="top_k"):
        first.select(top_k=0)
    with pytest.raises(sdk.InferRTError, match="min_score"):
        first.select(min_score=float("nan"))


@pytest.mark.integration
def test_region_ranking_covers_repeated_parts_smaller_than_one_patch(sdk, weights):
    frame = cv2.imread(str(Path(__file__).resolve().parents[2] / "assets/pics/shape4.jpg"))
    matcher = sdk.RegionMatcher(sdk.Encoder.load(
        weights, model="dinov3_vits16", feature="x_norm_patchtokens", max_batch=2
    ))
    # A 28x66 crop occupies less than one token of the full image on either axis.
    roi = (1192, 644, 28, 66)
    sample = frame[644:710, 1192:1220]
    default = matcher.rank(frame, sample, exclude=roi)
    assert any(c.rank == 0 for c in default.candidates)
    assert {c.source for c in default.candidates} == {sdk.RegionSource.SHAPE, sdk.RegionSource.PATCH}
    for source in (sdk.RegionSource.SHAPE, sdk.RegionSource.PATCH):
        isolated = matcher.rank(frame, sample, exclude=roi, source=source, candidate_limit=3)
        assert 0 < len(isolated.candidates) <= 3
        assert all(c.source == source for c in isolated.candidates)
    with pytest.raises(sdk.InferRTError, match="candidate_limit"):
        matcher.rank(frame, sample, candidate_limit=0)
    ranking = matcher.rank(frame, sample, exclude=roi, source=sdk.RegionSource.NCC)
    hits = ranking.select(top_k=32, min_score=.5)
    # Three annotated parts in the lower row, away from the source row.
    for left, right in [(64, 96), (101, 128), (134, 165)]:
        assert any(left <= h.center[0] < right and 1247 <= h.center[1] < 1306 for h in hits)
    assert all(not (1192 <= h.center[0] < 1220 and 644 <= h.center[1] < 710) for h in hits)
    assert all(c.source == sdk.RegionSource.NCC for c in ranking.candidates)
    assert len(ranking.candidates) <= 32
    ranks = [c.rank for c in ranking.candidates if c.rank]
    assert ranks == list(range(1, len(ranks) + 1))
    assert all(np.isfinite(c.match.score) for c in ranking.candidates)


@pytest.mark.integration
@pytest.mark.parametrize("shape_only", [False, True], ids=["combined", "shape"])
def test_region_matcher_localizes_second_screw_with_patch_tokens(sdk, weights, shape_only):
    image = cv2.imread(str(Path(__file__).resolve().parents[2] / "assets/pics/shape1.jpg"))
    matcher = sdk.RegionMatcher(sdk.Encoder.load(
        weights, model="dinov3_vits16", feature="x_norm_patchtokens", max_batch=2
    ))
    # The other screw has a different orientation. Use its LabelMe bounds, not template dimensions.
    first, second = (85, 541, 283, 190), (1254, 843, 184, 261)
    for roi, target in [(first, second), (second, first)]:
        x, y, w, h = roi
        sample = image[y:y+h, x:x+w].copy()
        if shape_only:
            ranking = matcher.rank(image, sample, exclude=roi, source=sdk.RegionSource.SHAPE)
            hits = ranking.select(top_k=1)
        else:
            hits = matcher.find(image, sample, exclude=roi, top_k=1)
        assert len(hits) == 1
        x, y, w, h = hits[0].bbox
        a, b, c, d = target
        dx = max(0, min(x+w, a+c) - max(x, a))
        dy = max(0, min(y+h, b+d) - max(y, b))
        assert dx * dy / (w*h + c*d - dx*dy) > .65


@pytest.mark.integration
@pytest.mark.parametrize("precision,atol", [("FP16", 2e-3), ("FP32", 3e-4)])
@pytest.mark.parametrize("preprocess", ["cpu", "cuda"])
def test_cross_batch_embedding_accuracy(precision, atol, preprocess, sdk, weights, image):
    model = sdk.Encoder.load(weights, model="dinov3_vits16", max_batch=2, preprocess=preprocess,
                             precision=getattr(sdk.ModelPrecision, precision))
    inputs = [image, image[20:240, 40:360]]
    batch = model.batch(inputs, copy=False)
    singles = np.stack([model(item, copy=False) for item in inputs])
    max_abs = np.max(np.abs(batch - singles))
    norms = np.linalg.norm(batch, axis=1) * np.linalg.norm(singles, axis=1)
    min_cosine = np.min(np.sum(batch.astype(np.float64) * singles, axis=1) / norms)
    assert max_abs <= atol, (precision, max_abs, min_cosine)
    assert min_cosine >= 0.9999, (precision, max_abs, min_cosine)


@pytest.mark.integration
def test_default_precision_keeps_rows_aligned_with_same_batch_shape(encoder, image):
    roi = image[20:240, 40:360]
    rows = encoder.batch([image, roi, image], copy=False)
    saved = rows.copy()
    np.testing.assert_allclose(encoder.batch([roi, image]), rows[[1, 0]], atol=3e-4)
    np.testing.assert_allclose(encoder(image), rows[2], atol=3e-4)
    np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1, atol=2e-6)
    np.testing.assert_array_equal(rows, saved)


@pytest.mark.integration
def test_rows_follow_input_order_and_survive_reuse(reference_encoder, image):
    encoder = reference_encoder
    assert encoder.feature == "x_norm_clstoken"
    assert encoder.max_batch == 2
    assert encoder.feature_dim == 384
    roi = image[20:240, 40:360]
    rows = encoder.batch([image, roi, image], copy=False)
    saved = rows.copy()
    assert rows.shape == (3, 384) and rows.dtype == np.float32
    assert encoder.batch([]).shape == (0, 384)
    assert np.linalg.norm(rows[0] - rows[1]) > 0.01
    np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1, atol=2e-6)
    np.testing.assert_allclose(rows[0], rows[2], atol=3e-4)
    np.testing.assert_allclose(encoder(roi.copy()), rows[1], atol=3e-4)
    np.testing.assert_array_equal(rows, saved)


@pytest.mark.integration
def test_raw_tensor_and_concurrent_calls(encoder, image):
    assert encoder.feature_shape == (384,)
    assert encoder.input_size == (224, 224)
    raw = encoder(image, raw=True)
    assert raw.shape == encoder.feature_shape and np.linalg.norm(raw) > 1.1
    reference = raw / np.linalg.norm(raw)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(encoder, [image, image[:, ::-1], image]))
    np.testing.assert_allclose(results[0], reference, atol=3e-4)
    np.testing.assert_allclose(results[1], encoder(image[:, ::-1].copy()), atol=3e-4)
    np.testing.assert_allclose(results[2], reference, atol=3e-4)


@pytest.mark.integration
def test_bad_batch_does_not_poison_encoder(sdk, encoder, image):
    with pytest.raises(ValueError, match="stride"):
        encoder(image[::-1], copy=False)
    with pytest.raises(ValueError, match="uint8"):
        encoder(image.astype(np.float32))
    with pytest.raises(sdk.InferRTError, match="Image 2"):
        encoder.batch([image, image, image[:, :, 0].copy()])
    assert np.isfinite(encoder(image)).all()


@pytest.mark.integration
def test_encoder_stream_matches_batch_and_owns_snapshots(encoder, image):
    crop = image[30:500, 17:380]
    expected = encoder.batch([crop, image])
    with encoder.stream(max_inflight=3, batch_size=2, batch_wait_ms=10,
                        max_source_size=(image.shape[1], image.shape[0])) as stream:
        first = stream.submit(crop)
        second = stream.submit(image)
        image[:] = 0
    assert stream.metrics().completed_requests == 2
    assert first.done() and second.done()
    for ticket, row in zip([first, second], expected, strict=True):
        vector = ticket.result()
        assert vector.shape == (384,) and vector.dtype == np.float32
        np.testing.assert_allclose(vector, row, atol=3e-4)
        vector[:] = 0
        np.testing.assert_allclose(ticket.result(), row, atol=3e-4)


@pytest.mark.integration
def test_encoder_stream_rejects_oversized_views_before_admission(sdk, encoder, image):
    with pytest.raises(sdk.InferRTError, match="batch_size"):
        encoder.stream(batch_size=3)
    with encoder.stream(max_source_size=(160, 120)) as stream:
        with pytest.raises(sdk.InferRTError, match="source"):
            stream.submit(image[:120, :161])
        ticket = stream.submit(image[:120, :160])
    np.testing.assert_allclose(ticket.result(), encoder(image[:120, :160]), atol=3e-4)
    assert stream.metrics().completed_requests == 1


@pytest.mark.integration
def test_await_feature_waiter_cancellation_is_local(sdk, encoder, image):
    async def run():
        async with encoder.stream(batch_size=2, batch_wait_ms=5000,
                                  max_source_size=(image.shape[1], image.shape[0])) as stream:
            pending = stream.submit(image)
            waiter = asyncio.ensure_future(pending)
            other = asyncio.ensure_future(pending)
            await asyncio.sleep(0)
            assert not pending.done()
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
            second = stream.submit(image)
            a, b = await asyncio.gather(other, second)
            assert not np.shares_memory(a, b)
            a[:] = 0
            np.testing.assert_allclose(await pending, b, atol=3e-4)
            rejected = stream.submit(image)
            assert rejected.cancel()
            with pytest.raises(sdk.InferRTError, match="cancelled"):
                await rejected
        assert stream.metrics().cancelled_requests == 1

    asyncio.run(run())


@pytest.mark.integration
def test_encoder_stream_cancellation_and_recovery(sdk, encoder, image):
    with encoder.stream(max_inflight=1, batch_size=2, batch_wait_ms=1500,
                        max_source_size=(image.shape[1], image.shape[0])) as stream:
        pending = stream.submit(image)
        with pytest.raises(sdk.InferRTError, match="max_inflight"):
            stream.submit(image)
        assert pending.cancel()
        assert pending.wait_for(3000)
        with pytest.raises(sdk.InferRTError, match="cancelled"):
            pending.result()
        fresh = stream.submit(image)
    assert stream.metrics().cancelled_requests == 1
    np.testing.assert_allclose(fresh.result(), encoder(image), atol=3e-4)


@pytest.mark.integration
def test_encoder_stream_requires_cuda_bound_and_can_outlive_encoder(sdk, weights, image):
    task = sdk.Encoder.load(weights, model="dinov3_vits16", max_batch=2, preprocess="cuda")
    expected = task(image)
    with pytest.raises(sdk.InferRTError, match="max_source_size"):
        task.stream()
    stream = task.stream(max_source_size=(image.shape[1], image.shape[0]))
    del task
    with stream:
        ticket = stream.submit(image)
    del stream
    np.testing.assert_allclose(ticket.result(), expected, atol=3e-4)


@pytest.mark.integration
def test_encoder_stream_reuses_loaded_plan_and_exits_with_work_pending(weights, build_dir, tmp_path):
    local = shutil.copyfile(weights, tmp_path / weights.name)
    subprocess.run([sys.executable, "-B", "-c", """
import os
import sys
from pathlib import Path
os.environ["INFERRT_FEATURE_CACHE_BYTES"] = "0"
sys.path.insert(0, sys.argv[1])
import inferrt as irt
import numpy as np
path = Path(sys.argv[2])
task = irt.Encoder.load(path, model="dinov3_vits16", max_batch=2)
path.unlink()
assert not path.with_suffix('.engine').exists()
frame = np.full((41, 69, 3), 120, np.uint8)
expected = task(frame)
stream = task.stream(batch_size=2, batch_wait_ms=100)
np.testing.assert_allclose(stream.submit(frame).result(), expected, atol=3e-4)
pending = stream.submit(frame)
""", str(build_dir.resolve() / "bin"), str(local)], check=True, timeout=120)


@pytest.mark.integration
def test_spatial_tokens_preserve_sample_axes(sdk, weights, image):
    task = sdk.Encoder.load(weights, model="dinov3_vits16", feature="x_norm_patchtokens", max_batch=2)
    assert task.feature_shape == (196, 384)
    assert task.feature_dim == 196 * 384
    assert task.batch([], raw=True).shape == (0, 196, 384)
    frames = [image, image[:140], image]
    tokens = task.batch(frames, raw=True)
    assert tokens.shape == (3, 196, 384)
    assert np.isfinite(tokens).all()
    np.testing.assert_allclose(tokens[-1], task(image, raw=True), atol=1e-5)
    rows = tokens.reshape(3, -1)
    np.testing.assert_allclose(task.batch(frames), rows / np.linalg.norm(rows, axis=1, keepdims=True), atol=2e-6)
    with task.stream(batch_size=2, batch_wait_ms=10, raw=True) as stream:
        tickets = [stream.submit(frame) for frame in frames]
        sync = task.batch(frames[:2], raw=True)
    np.testing.assert_allclose(sync, tokens[:2], atol=3e-4)
    for ticket, expected in zip(tickets, tokens, strict=True):
        np.testing.assert_allclose(ticket.result(), expected, atol=3e-4)


def test_ambiguous_feature_fails_before_loading(sdk, tmp_path):
    with pytest.raises(sdk.InferRTError, match="feature"):
        sdk.Encoder.load(tmp_path / "absent.wts", model="yolov8n")
    assert not list(tmp_path.iterdir())


@pytest.mark.integration
def test_resnet_against_torchvision(sdk, image, model_root, tmp_path):
    torch = pytest.importorskip("torch")
    models = pytest.importorskip("torchvision.models")
    source = require_file(model_root / "resnet/resnet18-f37072fd.pth", "ResNet-18")
    weights = shutil.copyfile(source, tmp_path / source.name)
    reference = models.resnet18(weights=None)
    reference.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    reference.fc = torch.nn.Identity()
    reference.eval()

    task = sdk.Encoder.load(weights, model="resnet18")
    assert task.feature == "avgpool"
    assert task.feature_dim == 512
    rgb = cv2.resize(image, task.input_size)[:, :, ::-1].copy()
    x = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255
    transform = pytest.importorskip("torchvision.transforms").Normalize(
        [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    )
    with torch.inference_mode():
        expected = reference(transform(x)[None]).numpy()[0]
    raw = task(image, raw=True).reshape(-1)
    assert np.isfinite(raw).all()
    assert np.linalg.norm(raw - expected) / np.linalg.norm(expected) < 0.01
    np.testing.assert_allclose(task(image), raw / np.linalg.norm(raw), atol=2e-6)


@pytest.mark.integration
def test_roi_gallery_flat_snapshot_and_reusable_queries(sdk, weights, image, tmp_path):
    if not hasattr(sdk, "RoiGallery"):
        pytest.skip("search component disabled")
    enc = sdk.Encoder.load(weights, model="dinov3_vits16", max_batch=2)
    gallery = sdk.RoiGallery(enc, index=sdk.FlatIndex())
    boxes = [(10, 40, 170, 120), (200, 300, 300, 400)]
    gallery.add(image, boxes, [100, 101])
    a = gallery.encode(image[40:160, 10:180])
    b = gallery.encode(image[300:700, 200:500])
    with pytest.raises((ValueError, sdk.InferRTError)):
        gallery.add(image, boxes, [101, 102])
    path = tmp_path / "components.index"
    gallery.save(path)
    other = sdk.RoiGallery.open(enc, path)
    image[:] = 0
    assert [other.search(q, top_k=1)[0].roi_id for q in (a, b, a)] == [100, 101, 100]
    gpu = sdk.RoiGallery.open(enc, path, index=sdk.FlatIndex("gpu"))
    for query in (a, b):
        expected = other.search(query, top_k=2)
        actual = gpu.search(query, top_k=2)
        assert [h.roi_id for h in actual] == [h.roi_id for h in expected]
        np.testing.assert_allclose([h.score for h in actual], [h.score for h in expected], atol=1e-5)
    assert len(gallery) == 2
    assert len(gallery.search(a, top_k=50)) == 2
    assert len(other) == 2
    assert len(other.search_batch([image[40:160, 10:180]], top_k=1)) == 1
    with pytest.raises((ValueError, sdk.InferRTError)):
        other.search(b, top_k=0)


@pytest.mark.integration
def test_image_gallery_flat_snapshot_and_reusable_queries(sdk, weights, image, tmp_path):
    if not hasattr(sdk, "ImageGallery"):
        pytest.skip("search component disabled")
    enc = sdk.Encoder.load(weights, model="dinov3_vits16", max_batch=2)
    gallery = sdk.ImageGallery(enc, index=sdk.FlatIndex())
    im_a = image[40:160, 10:180].copy()
    im_b = image[300:700, 200:500].copy()
    gallery.add([im_a, im_b], [100, 101])
    assert len(gallery) == 2
    q_a = gallery.encode(im_a)
    q_b = gallery.encode(im_b)
    path = tmp_path / "images.index"
    gallery.save(path)
    reopened = sdk.ImageGallery.open(enc, path)
    assert len(reopened) == 2
    assert [reopened.search(q, top_k=1)[0].image_id for q in (q_a, q_b, q_a)] == [100, 101, 100]
    batch = reopened.search_batch([im_b, im_a], top_k=1)
    assert [row[0].image_id for row in batch] == [101, 100]
