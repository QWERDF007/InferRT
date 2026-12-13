"""Run a batch-two detector on a bounded stream of OpenCV images."""

import argparse
import asyncio

import cv2
import inferrt as irt
import numpy as np


async def detect(model: str, paths: list[str]) -> None:
    detector = irt.Detector.load(model)
    async with detector.stream(max_inflight=2, batch_size=2, batch_wait_ms=5) as stream:
        for start in range(0, len(paths), 2):
            pending = []
            for path in paths[start:start + 2]:
                image = cv2.imread(path)
                if image is None:
                    raise ValueError(f"Cannot read image: {path}")
                pending.append(stream.submit(np.asarray(image, dtype=np.uint8)))

            for frame, hits in enumerate(await asyncio.gather(*pending), start):
                print("frame", frame, len(hits))
                for hit in hits:
                    print("hit", frame, hit.class_id, f"{hit.score:.6f}", *(f"{x:.6f}" for x in hit.box))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", metavar="MODEL.engine")
    parser.add_argument("images", nargs="+", metavar="IMAGE")
    args = parser.parse_args()
    try:
        asyncio.run(detect(args.model, args.images))
    except (ValueError, irt.InferRTError) as error:
        parser.exit(1, f"{error}\n")
