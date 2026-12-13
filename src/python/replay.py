"""Single-frame offline evidence. No background capture or automatic changes."""

import base64
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from inferrt_vision_py import InspectionResult

from .comparison import _difference, _run
from .inspection import Inspection, _digest, _write_json


@dataclass(frozen=True, eq=False)
class InspectionReplay:
    """Original task, read-only pixels, saved evidence and a fresh execution."""

    task: Inspection
    version: str
    image: np.ndarray
    recorded: dict
    actual: dict
    result: InspectionResult
    first_difference: str | None

    @property
    def matches(self):
        return self.first_difference is None


def _execute(plan, image):
    result, evidence = _run(plan, image, {}, full=True)
    # Native coordinates may be tuples. Compare in the serialized representation.
    return result, json.loads(json.dumps(evidence, allow_nan=False))


def record(task, image, path):
    plan = task.prepare()
    config = task._config()
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("Expected a uint8 NumPy image")
    frame = np.array(image, copy=True, order="C", subok=False)
    result, evidence = _execute(plan, frame)
    payload = dict(format="inferrt.inspection/1", task=config, plan=plan.explain(),
                   frame=dict(shape=frame.shape, uint8=base64.b64encode(frame).decode("ascii")),
                   result=evidence)
    _write_json(path, dict(payload=payload, sha256=_digest(payload)), replace=False)
    return result


def replay(path):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        data = document["payload"]
        if data["format"] != "inferrt.inspection/1" or document["sha256"] != _digest(data):
            raise ValueError("Unsupported recording or checksum mismatch")
        frame = data["frame"]
        shape = frame["shape"]
        if (not isinstance(shape, list) or len(shape) not in (2, 3)
                or any(type(d) is not int or not 0 < d <= 2**31 - 1 for d in shape)
                or len(shape) == 3 and shape[2] not in (1, 3, 4)):
            raise ValueError("Invalid recording shape")
        pixels = base64.b64decode(frame["uint8"], validate=True)
        image = np.frombuffer(pixels, np.uint8).reshape(shape)
        saved = data["result"]
        names = [check["name"] for check in data["task"]["checks"]]
        if not {"pose", "decision", "reasons", "measurements", "elapsed_ns"} <= saved.keys():
            raise ValueError("Incomplete inspection evidence")
        if not saved["measurements"].keys() <= set(names):
            raise ValueError("Unknown measurement in recording")
        for reading in saved["measurements"].values():
            if not {"edges", "value_px", "reason", "inliers", "samples"} <= reading.keys():
                raise ValueError("Incomplete measurement evidence")
        task = Inspection._from_config(data["task"])
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Invalid inspection recording") from exc
    result, actual = _execute(task.prepare(), image)
    return InspectionReplay(task, _digest(data["task"]), image, saved, actual, result,
                            _difference(saved, actual, names))
