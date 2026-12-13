"""Streams share the loaded model and own a snapshot of each submitted image."""

import asyncio
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from helpers.vision import ensure_module_path


@pytest.fixture(scope="module")
def sdk(build_dir):
    ensure_module_path(build_dir)
    import inferrt
    return inferrt


@pytest.fixture(scope="module")
def rgb_graph(tmp_path_factory):
    onnx = pytest.importorskip("onnx")
    h = onnx.helper
    path = tmp_path_factory.mktemp("stream") / "rgb.onnx"
    graph = h.make_graph(
        [h.make_node("GlobalAveragePool", ["image"], ["pooled"]),
         h.make_node("Flatten", ["pooled"], ["logits"])],
        "rgb",
        [h.make_tensor_value_info("image", onnx.TensorProto.FLOAT, [1, 3, 32, 32])],
        [h.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, [1, 3])],
    )
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8), path)
    return path.read_bytes()


@pytest.fixture(scope="module")
def rgb(sdk, rgb_graph, tmp_path_factory):
    path = tmp_path_factory.mktemp("direct") / "rgb.onnx"
    path.write_bytes(rgb_graph)
    model = sdk.Classifier.load(str(path), labels=["red", "green", "blue"])
    path.unlink()
    return model


@pytest.mark.integration
def test_classification_stream_owns_inputs_and_drains(rgb, sdk):
    image = np.zeros((45, 67, 3), np.uint8)[:, 2:-2]
    image[:, :, 2] = 255
    expected = rgb(image, top_k=2)
    with rgb.stream(max_inflight=3, top_k=2) as stream:
        red = stream.submit(image)
        image[:] = (255, 0, 0)
        blue = stream.submit(image)
        assert blue.id != red.id
    assert red.done() and blue.done()
    assert blue.result()[0].label == "blue"
    assert [r.label for r in red.result()] == [r.label for r in expected]
    assert red.result()[0].score == pytest.approx(expected[0].score, abs=.001)
    assert not red.cancel()
    stream.close()
    with pytest.raises(sdk.InferRTError):
        stream.submit(image)
    assert rgb(image)[0].label == "blue"


@pytest.mark.integration
def test_await_classification_across_stream_and_loop_lifetimes(rgb, sdk):
    image = np.full((36, 36, 3), (0, 0, 255), np.uint8)

    async def collect():
        async with rgb.stream() as stream:
            red = stream.submit(image)
            image[:] = (255, 0, 0)
            blue = stream.submit(image)
            results = await asyncio.gather(red, blue)
            assert [row[0].label for row in results] == ["red", "blue"]
        with pytest.raises(sdk.InferRTError, match="closed"):
            stream.submit(image)
        return red

    async def again(request):
        return await request

    request = asyncio.run(collect())
    assert asyncio.run(again(request))[0].label == "red"


@pytest.mark.integration
def test_async_scope_drains_on_exception(rgb, sdk):
    async def run():
        with pytest.raises(ValueError, match="consumer failed"):
            async with rgb.stream() as stream:
                request = stream.submit(np.zeros((32, 32, 3), np.uint8))
                raise ValueError("consumer failed")
        assert request.done()
        assert await request
        with pytest.raises(sdk.InferRTError, match="closed"):
            stream.submit(np.zeros((32, 32, 3), np.uint8))

    asyncio.run(run())


@pytest.mark.integration
def test_stream_limits_and_concurrent_callers(rgb, sdk):
    for options in (dict(max_inflight=0), dict(batch_size=0), dict(batch_size=2),
                    dict(batch_wait_ms=-1), dict(top_k=0)):
        with pytest.raises(sdk.InferRTError):
            rgb.stream(**options)
    image = np.full((36, 36, 3), (0, 255, 0), np.uint8)
    with rgb.stream(max_inflight=16) as stream:
        with pytest.raises(sdk.InferRTError):
            stream.submit(image, deadline_ms=-1)
        with pytest.raises(sdk.InferRTError):
            stream.submit(image[:, :, 0])
        with ThreadPoolExecutor(4) as pool:
            requests = list(pool.map(stream.submit, [image] * 16))
            assert len({r.id for r in requests}) == len(requests)
            assert all(r.wait_for(3000) and r.result()[0].label == "green" for r in requests)
            list(pool.map(lambda _: stream.close(), range(4)))


@pytest.mark.integration
def test_close_racing_producers_resolves_every_accepted_frame(rgb, sdk):
    image = np.full((40, 32, 3), (0, 0, 255), np.uint8)
    stream = rgb.stream()
    gate = threading.Barrier(5, timeout=10)

    def submit():
        gate.wait()
        try:
            return stream.submit(image)
        except sdk.InferRTError as error:
            assert "closed" in str(error)
            return None

    with ThreadPoolExecutor(4) as pool:
        accepted = [stream.submit(image)]
        jobs = [pool.submit(submit) for _ in range(4)]
        gate.wait()
        stream.close()
        for job in jobs:
            request = job.result()
            if request is not None:
                accepted.append(request)
    assert all(r.done() and r.result()[0].label == "red" for r in accepted)
    assert stream.metrics().completed_requests == len(accepted)


@pytest.mark.integration
def test_unclosed_stream_process_exit(rgb_graph, build_dir, tmp_path):
    path = tmp_path / "exit.onnx"
    path.write_bytes(rgb_graph)
    subprocess.run([sys.executable, "-c", """
import sys
sys.path.insert(0, sys.argv[1])
import inferrt
import numpy as np
stream = inferrt.Classifier.load(sys.argv[2], classes=3).stream()
image = np.zeros((32, 32, 3), np.uint8)
assert stream.submit(image).result()
pending = stream.submit(image)
""", str(build_dir.resolve() / "bin"), str(path)], check=True, timeout=60)
