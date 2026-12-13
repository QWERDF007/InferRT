"""Type-check against an installed engine-enabled SDK with mypy --strict."""

from typing import assert_type

import numpy as np
import numpy.typing as npt

import inferrt as irt


async def consume(image: npt.NDArray[np.uint8]) -> None:
    async with irt.Classifier.load("rgb.onnx").stream(top_k=3) as stream:
        request = stream.submit(image)
        assert_type(request, irt.ClassificationRequest)
        assert_type(await request, list[irt.Classification])
        assert_type(request.result()[0].label, str)
        assert_type(stream.metrics().completed_batches, int)

    async with irt.Detector.load("detector.engine").stream() as detections:
        hits = await detections.submit(image, deadline_ms=100)
        assert_type(hits, list[irt.Detection])
        assert_type(hits[0].score, float)

    with irt.InstanceSegmenter.load("seg.engine").stream() as instances:
        masks = await instances.submit(image)
        assert_type(masks[0].mask, npt.NDArray[np.uint8])

    encoder = irt.Encoder.load("features.wts", model="dinov3_vits16")
    async with encoder.stream(raw=True) as features:
        assert_type(await features.submit(image), npt.NDArray[np.float32])
