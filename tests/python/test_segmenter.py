"""Compare reusable SAM sessions with the independent five-input graph."""
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest

from helpers.model_integration import resolve_model_file
from helpers.vision import ensure_module_path


@pytest.fixture(scope="module")
def sdk(build_dir):
    ensure_module_path(build_dir)
    import inferrt
    return inferrt


@pytest.fixture(scope="module")
def edge_weights(model_root):
    return resolve_model_file(model_root, ("sam/edge_sam.wts", "edgesam/edge_sam.wts"), "EdgeSAM weights")


def build_reference(sdk, name, weights, directory, variable):
    supplied = os.getenv(variable)
    if supplied:
        return Path(supplied)
    path = directory / f"{name}.engine"
    model = sdk.create_model(name, config=sdk.ModelConfig())
    model.build(str(weights))
    model.save(str(path))
    return path


@pytest.fixture(scope="module")
def full_graph(sdk, edge_weights, tmp_path_factory):
    return build_reference(sdk, "edge_sam", edge_weights, tmp_path_factory.mktemp("sam"), "INFERRT_TEST_EDGE_ENGINE")


@pytest.fixture
def frame(repo_root):
    return cv2.imread(str(repo_root / "assets/pics/bus.jpg"))[:, 4:-4]


@pytest.mark.integration
def test_whole_graph_preserves_prediction_after_failed_reload(sdk, full_graph, frame, tmp_path):
    model = sdk.Segmenter.load(str(full_graph), model="edge_sam")
    assert not model.can_encode
    with pytest.raises(sdk.InferRTError):
        model.encode(frame)
    prompt = dict(box=(45, 230, 715, 490))
    expected = model.predict(frame, **prompt)
    assert model.predict(frame, box=(300, 350, 100, 120)).shape == frame.shape[:2]
    assert expected.shape == frame.shape[:2] and expected.dtype == np.uint8
    assert set(np.unique(expected)) == {0, 255}
    for _ in range(2):
        with pytest.raises(sdk.InferRTError):
            model.reload(str(tmp_path / "missing.engine"))
        np.testing.assert_array_equal(model.predict(frame, **prompt), expected)


@pytest.mark.integration
@pytest.mark.slow
def test_edge_sam_fp16_preserves_foreground(sdk, edge_weights, frame, tmp_path, full_graph):
    config = sdk.ModelConfig()
    config.precision = sdk.ModelPrecision.FP16
    builder = sdk.create_model("edge_sam", config=config)
    builder.build(str(edge_weights))
    engine = tmp_path / "edge_sam_fp16.engine"
    builder.save(str(engine))
    half = sdk.Segmenter.load(str(engine), model="edge_sam")
    reference = sdk.Segmenter.load(str(full_graph), model="edge_sam")
    for prompt in (dict(box=(45, 230, 715, 490)), dict(points=[(175, 490)])):
        expected = reference.predict(frame, **prompt)
        actual = half.predict(frame, **prompt, return_details=True)
        assert np.isfinite(actual.low_res_logits).all() and np.isfinite(actual.score)
        assert cv2.countNonZero(expected) > 0
        intersection = cv2.countNonZero(expected & actual.mask)
        union = cv2.countNonZero(expected | actual.mask)
        assert intersection / union >= 0.95, (prompt, intersection, union)


@pytest.mark.integration
def test_unicode_path_and_invalid_graph_keep_active_decoder(sdk, full_graph, frame, tmp_path):
    path = tmp_path / "交互分割.engine"
    shutil.copyfile(full_graph, path)
    model = sdk.Segmenter.load(path, model="edge_sam", preprocess="cuda")
    prompt = dict(points=[(175, 490)], negative_points=[(540, 100)])
    expected = model.predict(frame, **prompt)
    invalid = tmp_path / "truncated.engine"
    invalid.write_bytes(b"not an engine")
    with pytest.raises(sdk.InferRTError):
        model.reload(invalid)
    with pytest.raises(sdk.InferRTError):
        model.predict(frame, points=[(np.nan, 2)])
    np.testing.assert_array_equal(model.predict(frame, **prompt), expected)


@pytest.mark.integration
def test_mask_feedback_uses_low_resolution_logits(sdk, full_graph, frame):
    model = sdk.Segmenter.load(full_graph, model="edge_sam")
    result = model.predict(frame, points=[(175, 490)], return_details=True)
    assert result.mask.shape == frame.shape[:2]
    assert result.low_res_logits.shape == (256, 256)
    assert result.low_res_logits.dtype == np.float32 and np.isfinite(result.score)
    before = result.low_res_logits.copy()
    refined = model.predict(frame, points=[(175, 490)], mask_input=result.low_res_logits)
    assert refined.shape == result.mask.shape
    np.testing.assert_array_equal(result.low_res_logits, before)
    with pytest.raises((ValueError, TypeError)):
        model.predict(frame, mask_input=result.mask)


@pytest.mark.integration
@pytest.mark.slow
def test_reuse_and_reload_keep_each_image_bound_to_its_decoder(sdk, full_graph, edge_weights, frame):
    model = sdk.Segmenter.load(str(edge_weights), model="edge_sam")
    assert model.can_encode
    original = frame.copy()
    one = model.encode(frame)
    frame[:] = 0
    two = model.encode(frame[:, :320])
    prompt = dict(box=(45, 230, 715, 490))
    expected = one.predict(**prompt)
    point = one.predict(points=[(180, 520)])
    assert not np.array_equal(expected, point)
    assert two.predict(points=[(120, 340)]).shape == (frame.shape[0], 320)
    assert model.encoding_count == 2
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda session: session.predict(**prompt), [one, one]))
    for result in results:
        np.testing.assert_array_equal(result, expected)
    assert model.encoding_count == 2
    with pytest.raises(sdk.InferRTError):
        one.predict(points=[(0, 0)] * 17)
    model.reload(str(full_graph))
    assert not model.can_encode
    reference = model.predict(original, **prompt)
    del model
    np.testing.assert_array_equal(one.predict(**prompt), expected)
    assert cv2.countNonZero(reference & expected) > 0.99 * cv2.countNonZero(reference | expected)


@pytest.mark.integration
@pytest.mark.slow
def test_sam21_tiny_split_with_high_resolution_features(sdk, model_root, frame, tmp_path):
    checkpoint = resolve_model_file(model_root, ("sam/sam2.1_hiera_tiny.pt", "sam2/sam2.1_hiera_tiny.pt"), "SAM 2.1 Tiny")
    graph = build_reference(sdk, "sam2_1_hiera_tiny", checkpoint, tmp_path, "INFERRT_TEST_SAM21_ENGINE")
    model = sdk.Segmenter.load(checkpoint, model="sam2_1_hiera_tiny", preprocess="cuda")
    view = model.encode(frame)
    point = view.predict(points=[(175, 490)], return_details=True)
    prompt = dict(box=(45, 230, 715, 490))
    box = view.predict(**prompt)
    assert not np.array_equal(point.mask, box)
    feedback = view.predict(**prompt, mask_input=point.low_res_logits)
    assert model.encoding_count == 1
    np.testing.assert_array_equal(feedback, model.predict(frame, **prompt, mask_input=point.low_res_logits))
    assert model.encoding_count == 2
    model.reload(graph)
    for prompts, split in ((dict(points=[(175, 490)]), point.mask), (prompt, box),
                           (dict(**prompt, mask_input=point.low_res_logits), feedback)):
        whole = model.predict(frame, **prompts)
        overlap = cv2.countNonZero(whole & split) / max(1, cv2.countNonZero(whole | split))
        assert overlap > .99
