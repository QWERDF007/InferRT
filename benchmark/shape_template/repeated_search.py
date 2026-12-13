"""Time four manual searches per image, including preparation and result conversion."""

import argparse
import json
import statistics
import time
from pathlib import Path

import cv2
import inferrt as irt


def measure(matcher, image, roi, repeats, method=None):
    options = [
        dict(min_score=score, top_k=k, exclude=exclude)
        for score, k, exclude in ((.6, 1, None), (.6, 5, roi), (.75, 3, None), (.8, 10, roi))
    ]

    def direct():
        return [matcher.find(image, **params) for params in options]

    def prepared():
        scene = matcher.prepare(image)
        return [scene.find(**params) for params in options]

    def values(rows):
        return [[[*h.center, h.angle, h.scale, h.score, *h.transform.flat] for h in row] for row in rows]

    expected = values(direct())
    if not expected[0]:
        raise RuntimeError("Missing reference hit")
    methods = [direct]
    if method == "prepared" or (not method and hasattr(matcher, "prepare")):
        methods.append(prepared)
        if values(prepared()) != expected:
            raise RuntimeError("Prepared results differ")
        if method:
            methods = [prepared]
    elapsed = {fn.__name__: [] for fn in methods}
    for i in range(repeats):
        for fn in methods[::1 if i % 2 == 0 else -1]:
            start = time.perf_counter_ns()
            results = fn()
            elapsed[fn.__name__].append((time.perf_counter_ns() - start) / 1e6)
            if values(results) != expected:
                raise RuntimeError("Inconsistent search results")
    return {"hits": expected, "ms": elapsed,
            "median_ms": {name: statistics.median(samples) for name, samples in elapsed.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--matcher", choices=("ShapeMatcher", "NccMatcher"))
    parser.add_argument("--method", choices=("direct", "prepared"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    path = Path(__file__).resolve().parents[2] / "assets/pics/shape2.jpg"
    image = cv2.imread(str(path))
    roi = (949, 75, 460, 163)
    report = {}
    for cls in (irt.ShapeMatcher, irt.NccMatcher):
        if args.matcher and cls.__name__ != args.matcher:
            continue
        report[cls.__name__] = measure(cls.learn(image, roi, angle_extent=0), image, roi, args.repeats, args.method)
        print(cls.__name__, report[cls.__name__]["median_ms"], flush=True)
    args.output.write_text(json.dumps(report), encoding="utf-8")
