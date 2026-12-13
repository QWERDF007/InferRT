"""Paired metrology experiment with known concentric edges and reproducible OpenCV noise."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

import inferrt as irt


def cases():
    for gray in (25, 190, 110, 40):
        yield "initial", gray, 0, 0
        for sigma, base in ((6, 5000), (18, 6000)):
            for i in range(1, 13):
                yield "initial", gray, sigma, base + i
    for gray in (25, 30, 35, 40, 45, 55, 110, 190):
        for seed in range(7001, 7101):
            yield "extended", gray, 18, seed


def frame(gray, sigma, seed):
    image = np.full((141, 171), 190, np.uint8)
    cv2.circle(image, (85, 70), 23, gray, -1)
    cv2.circle(image, (85, 70), 18, 25, -1)
    if sigma:
        cv2.setRNGSeed(seed)
        noise = np.empty_like(image, dtype=np.int16)
        cv2.randn(noise, 0, sigma)
        image = cv2.add(image, noise, dtype=cv2.CV_8U)
    return image


def comparison(directory):
    gauge = irt.CircleGauge((85, 70), 23, edge="first_positive", count=48,
                            half_length=10, half_width=2, threshold=25)
    baseline = irt.Inspection().add("bore", gauge, radius_px=(22.5, 23.5))
    candidate = baseline.with_changes(bore={"threshold": 10})
    samples = (irt.InspectionSample(f"G{gray}-sigma{sigma}-{seed}", frame(gray, sigma, seed),
                                    "Accept" if gray == 25 else "Reject",
                                    {"bore": (23 if gray == 25 else 18, .5)}, group)
               for group, gray, sigma, seed in cases())
    report = baseline.compare(candidate, samples)
    report.export(directory)
    print(report.groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output", type=Path)
    output.add_argument("--report", type=Path, help="Export paired inspection evidence to an empty directory")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.report:
        comparison(args.report)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    gauges = {threshold: irt.CircleGauge(center=(85, 70), radius=23, edge="first_positive",
                                          count=48, half_length=10, half_width=2, threshold=threshold)
              for threshold in (25, 10)}
    with args.output.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("group", "gray", "sigma", "seed", "threshold", "truth", "radius",
                         "decision", "within_tolerance", "coverage", "rms"))
        for group, gray, sigma, seed in cases():
            image = frame(gray, sigma, seed)
            truth = 23 if gray == 25 else 18
            for threshold, gauge in gauges.items():
                result = gauge.measure(image)
                decision = "missing"
                if result.valid:
                    decision = "accept" if 22.5 <= result.radius <= 23.5 else "reject"
                writer.writerow((group, gray, sigma, seed, threshold, truth, result.radius, decision,
                                 result.valid and abs(result.radius - truth) <= .5, result.coverage, result.rms))


if __name__ == "__main__":
    main()
