"""Evaluate annotated ROI retrieval by stable source identity and label."""
import argparse
import csv
import json
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from benchmark_match import dataset, file_digest, read_source

DEFAULT_PATCH_MODEL = "dinov3_vits16"


def gpu_inventory():
    try:
        data = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            timeout=5, stderr=subprocess.DEVNULL, text=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return data.splitlines()


def score(ids, labels, query, ranking, k):
    if len(set(ranking)) != len(ranking) or any(i < 0 or i >= len(ids) for i in ranking):
        raise ValueError("Expected unique gallery IDs")
    positive = {i for i, tag in enumerate(labels) if tag == labels[query] and i != query}
    effective = [i for i in ranking if i != query][:k]
    return dict(request_id=ids[query], label=labels[query], pairs=len(positive),
                raw_first_rank=next((n for n, i in enumerate(ranking[:k], 1) if i in positive), None),
                effective_ranking=[ids[i] for i in effective],
                raw_hits=len(positive.intersection(ranking[:k])),
                effective_hits=len(positive.intersection(effective)),
                first_rank=next((n for n, i in enumerate(effective, 1) if i in positive), None),
                ranking=[ids[i] for i in ranking])


def measure(method, weights, frames, cases, k, model=DEFAULT_PATCH_MODEL):
    import inferrt as sdk
    patch = method != "roi"
    if patch and model != DEFAULT_PATCH_MODEL:
        raise ValueError(
            f"Method '{method}' uses PatchGallery with fixed backbone '{DEFAULT_PATCH_MODEL}' "
            f"and does not support --model '{model}'"
        )
    ids = [q["request_id"] for q in cases]
    labels = [q["tags"][0] for q in cases]
    start = time.perf_counter()
    if patch:
        gallery = sdk.PatchGallery(weights, method.removeprefix("patch-"))
    else:
        encoder = sdk.RoiEncoder.load(weights, model=model)
    loaded = time.perf_counter()
    bank = None
    for name, frame in frames.items():
        indices = [i for i, q in enumerate(cases) if q["source_path"] == name]
        boxes = [cases[i]["roi"] for i in indices]
        if patch:
            gallery.add(frame, boxes, indices)
        else:
            rows = encoder(frame, boxes)
            if not np.isfinite(rows).all():
                raise ValueError("Non-finite gallery features")
            if bank is None:
                bank = np.empty((len(cases), rows.shape[1]), np.float32)
            bank[indices] = rows
    built = time.perf_counter()
    results = []
    depth = min(k + 1, len(ids))
    for i, q in enumerate(cases):
        frame, boxes = frames[q["source_path"]], [q["roi"]]
        before = time.perf_counter()
        query = gallery.encode(frame, boxes) if patch else encoder(frame, boxes)[0]
        encoded = time.perf_counter()
        if patch:
            hits, = gallery.search(query, top_k=depth)
            ranking = [hit.roi_id for hit in hits]
        else:
            if not np.isfinite(query).all():
                raise ValueError("Non-finite query features")
            ranking = np.argsort(-(bank @ query), kind="stable")[:depth].tolist()
        end = time.perf_counter()
        results.append(dict(score(ids, labels, i, ranking, k),
                            short_edge_px=min(int(q["roi"][2]), int(q["roi"][3])),
                            encode_ms=(encoded-before)*1000,
                            search_ms=(end-encoded)*1000, wall_ms=(end-before)*1000))

    def summary(rows):
        counts = {key: sum(row[key] for row in rows) for key in ("pairs", "raw_hits", "effective_hits")}
        if not rows:
            return dict(counts, queries=0, raw_recall=None, encode_p50_ms=None,
                        search_p50_ms=None, effective_recall=None,
                        wall_p50_ms=None, wall_p95_ms=None, wall_p99_ms=None)
        return dict(counts, queries=len(rows),
                    raw_recall=counts["raw_hits"]/counts["pairs"] if counts["pairs"] else None,
                    encode_p50_ms=float(np.median([r["encode_ms"] for r in rows])),
                    search_p50_ms=float(np.median([r["search_ms"] for r in rows])),
                    effective_recall=counts["effective_hits"]/counts["pairs"] if counts["pairs"] else None,
                    **{f"wall_p{p}_ms": float(np.percentile([r["wall_ms"] for r in rows], p)) for p in (50, 95, 99)})

    groups = {label: summary([r for r in results if r["label"] == label]) for label in sorted(set(labels))}
    recalls = [r["effective_recall"] for r in groups.values() if r["pairs"]]
    short_rows = [r for r in results if r["short_edge_px"] < 32]
    short_edge_lt32 = {
        **summary(short_rows),
        "threshold_px": 32,
        "note": "short_edge < 32px; below standard DINO validation range",
    }
    if patch:
        device = "cuda:0"
        requested_precision = "FP16"
        compute_precision = "unverified"
        workspace_bytes = None
    else:
        exec_summary = getattr(encoder, "execution_summary", None) or {}
        device = str(exec_summary.get("device") or "cuda:0")
        requested_precision = str(exec_summary.get("requested_precision") or "FP16")
        compute_precision = str(exec_summary.get("verified_precision") or "unverified")
        ws = exec_summary.get("workspace_bytes")
        workspace_bytes = int(ws) if isinstance(ws, (int, np.integer)) and not isinstance(ws, bool) else None
    return dict(model=DEFAULT_PATCH_MODEL if patch else model,
                load_ms=(loaded-start)*1000, build_ms=(built-loaded)*1000, overall=summary(results),
                macro_recall=sum(recalls)/len(recalls) if recalls else None, by_label=groups,
                short_edge_lt32=short_edge_lt32, results=results,
                plan=method if patch else encoder.explain(),
                search="native patch" if patch else "exact NumPy inner product",
                device=device, requested_precision=requested_precision,
                compute_precision=compute_precision, workspace_bytes=workspace_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument(
        "--model",
        default=DEFAULT_PATCH_MODEL,
        help=f"Registered ROI encoder model name (roi method only; patch-* requires {DEFAULT_PATCH_MODEL})",
    )
    parser.add_argument("--methods", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("benchmark_output/retrieval"))
    args = parser.parse_args()
    methods = args.methods.split(",")
    if set(methods) - {"roi", "patch-stretch", "patch-letterbox", "patch-crop"} or not 1 <= args.top_k <= 49:
        parser.error("Choose roi,patch-stretch,patch-letterbox,patch-crop and K in 1..49")
    cases = [q for _, q in dataset(args.dataset)]
    if not cases:
        parser.error("No annotated rectangles")
    frames = {}
    for q in cases:
        if q["source_path"] not in frames:
            data = read_source(args.dataset, q)
            frames[q["source_path"]] = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    report = dict(platform=platform.platform(), cpu=platform.processor(),
                  requested_model=args.model, model=args.model,
                  gpu_inventory=gpu_inventory(), numpy=np.__version__, opencv=cv2.__version__,
                  inputs=[{key: q[key] for key in ("request_id", "source_path", "roi", "tags")} for q in cases],
                  weights_sha256=file_digest(args.weights), k=args.top_k, methods={}, failures={})
    for method in methods:
        try:
            report["methods"][method] = measure(method, args.weights, frames, cases, args.top_k, model=args.model)
        except Exception as exc:
            report["failures"][method] = str(exc)
    args.output.mkdir(parents=True, exist_ok=True)
    base = args.output / "retrieval"
    base.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), "utf8")
    rows = [["method", "label", "queries", "pairs", "raw_hits", "effective_hits", "raw_recall", "effective_recall",
             "encode_p50_ms", "search_p50_ms",
             "wall_p50_ms", "wall_p95_ms", "wall_p99_ms"]]
    for method, record in report["methods"].items():
        for tag, group in [("overall", record["overall"]), *record["by_label"].items()]:
            rows.append([method, tag, *(group[key] for key in rows[0][2:])])
    with base.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as stream:
        csv.writer(stream).writerows(rows)
    rows.insert(1, ["---"] * len(rows[0]))
    base.with_suffix(".md").write_text("\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows), "utf8")
    return int(bool(report["failures"]))
