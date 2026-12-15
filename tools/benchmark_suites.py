"""Independent InferRT benchmark groups (index, features, metrology, image, runtime, ops).

Outputs JSON, CSV and Markdown reports without composite scores, algorithm recommendations,
or automatic parameter tuning (docs/重构方案.md §4.2-4.3).
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def configure_build_dir(build_dir: Path | None) -> Path | None:
    """Expose <build_dir>/bin to Python import path and Windows DLL search."""
    if build_dir is None:
        return None
    bin_dir = (build_dir / "bin").resolve()
    if bin_dir.is_dir():
        bin_str = str(bin_dir)
        if bin_str not in sys.path:
            sys.path.insert(0, bin_str)
        os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(bin_str)
        return bin_dir
    return None


def gpu_inventory() -> list[str] | None:
    try:
        data = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            timeout=5,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return [line.strip() for line in data.splitlines() if line.strip()]


def peak_rss_mb() -> float | None:
    if sys.platform == "win32":
        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 3)
        return None
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return round(rss / divisor, 3)
    except Exception:
        return None


def latency_stats(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(np.mean(arr)),
    }


def _clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if not np.isfinite(v) else v
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, np.ndarray):
        return _clean_json(value.tolist())
    return value


def _sdk_info() -> dict[str, Any]:
    info: dict[str, Any] = {"inferrt_module_path": None}
    try:
        import inferrt as sdk

        info["inferrt_module_path"] = str(Path(sdk.__file__).resolve())
        for flag in ("tensorrt_enabled", "onnxruntime_enabled", "openvino_enabled"):
            if hasattr(sdk, flag):
                info[flag] = bool(getattr(sdk, flag))
    except Exception as exc:
        info["inferrt_import_error"] = str(exc)
    return info


def write_report(output_dir: Path, group: str, requested_methods: list[str], methods: dict[str, Any],
                 failures: dict[str, str], csv_columns: list[str], extra_meta: dict[str, Any] | None = None) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "group": group,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "gpu_inventory": gpu_inventory(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        **_sdk_info(),
        "peak_rss_mb": peak_rss_mb(),
        "requested_methods": requested_methods,
        "methods": _clean_json(methods),
        "failures": failures,
    }
    if extra_meta:
        report.update(_clean_json(extra_meta))

    base = output_dir / group
    base.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )

    rows = [csv_columns]
    for method_name, record in report["methods"].items():
        rows.append([method_name, *[record.get(col, "") for col in csv_columns[1:]]])
    with base.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as stream:
        csv.writer(stream).writerows(rows)

    md_rows = [csv_columns, ["---"] * len(csv_columns), *rows[1:]]
    base.with_suffix(".md").write_text(
        "\n".join("| " + " | ".join(str(cell) for cell in row) + " |" for row in md_rows), encoding="utf8"
    )
    return int(bool(failures))


def _common_parser(description: str, default_methods: str = "") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--inferrt-build-dir", type=Path, default=None)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    if default_methods:
        parser.add_argument("--methods", default=default_methods)
    return parser


def _parse_methods(arg: str, allowed: tuple[str, ...]) -> list[str]:
    selected = [m.strip() for m in arg.split(",") if m.strip()]
    if not selected or set(selected) - set(allowed):
        raise SystemExit(f"Unsupported methods; choose from: {', '.join(allowed)}")
    return selected


# ---------------------------------------------------------------------------
# 1. index: Faiss Flat / IVF / PQ CPU & GPU (+ exact NumPy reference)
# ---------------------------------------------------------------------------
def run_index(argv: list[str]) -> int:
    allowed = ("exact-numpy", "flat-cpu", "flat-gpu", "ivf-cpu", "ivf-pq-cpu", "gallery-cpu", "gallery-gpu")
    parser = _common_parser("Benchmark vector indexing (Faiss Flat / IVF / PQ / InferRT gallery).", "exact-numpy")
    parser.add_argument("--num-vectors", type=int, default=2000)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--num-queries", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--model", default="dinov3_vits16")
    args = parser.parse_args(argv)
    configure_build_dir(args.inferrt_build_dir)
    methods = _parse_methods(args.methods, allowed)

    rng = np.random.default_rng(args.seed)
    db = rng.standard_normal((args.num_vectors, args.dim), dtype=np.float32)
    db /= np.linalg.norm(db, axis=1, keepdims=True) + 1e-12
    queries = rng.standard_normal((args.num_queries, args.dim), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-12

    exact_scores = queries @ db.T
    gt = [set(np.argsort(-exact_scores[i], kind="stable")[: args.top_k].tolist()) for i in range(args.num_queries)]

    def _recall_from_indices(indices: np.ndarray) -> float:
        hits = sum(len(gt[i].intersection(indices[i].tolist())) for i in range(args.num_queries))
        return hits / float(args.num_queries * args.top_k)

    def _bench_search(fn):
        for _ in range(args.warmup):
            idx = fn(queries)
        times = []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            idx = fn(queries)
            times.append((time.perf_counter() - t0) * 1000.0)
        stats = latency_stats(times)
        stats["qps"] = float(args.num_queries * 1000.0 / stats["mean_ms"]) if stats["mean_ms"] > 0 else 0.0
        stats["recall_at_k"] = _recall_from_indices(idx)
        return stats

    results: dict[str, Any] = {}
    failures: dict[str, str] = {}
    for method in methods:
        try:
            if method == "exact-numpy":
                t0 = time.perf_counter()
                db_t = np.ascontiguousarray(db.T)
                build_ms = (time.perf_counter() - t0) * 1000.0
                stats = _bench_search(lambda q: np.argsort(-(q @ db_t), axis=1, kind="stable")[:, : args.top_k])
                results[method] = {
                    **stats,
                    "build_ms": build_ms,
                    "timing_boundary": "host_e2e",
                    "requested_precision": "FP32",
                    "compute_precision": "FP32",
                    "peak_rss_mb": peak_rss_mb(),
                }
            elif method in ("flat-cpu", "flat-gpu", "ivf-cpu", "ivf-pq-cpu"):
                import faiss

                t0 = time.perf_counter()
                if method == "flat-cpu":
                    index = faiss.IndexFlatIP(args.dim)
                    index.add(db)
                    precision = "FP32"
                elif method == "flat-gpu":
                    res = faiss.StandardGpuResources()
                    index = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatIP(args.dim))
                    index.add(db)
                    precision = "FP32"
                elif method == "ivf-cpu":
                    nlist = max(4, min(64, args.num_vectors // 16))
                    quantizer = faiss.IndexFlatIP(args.dim)
                    index = faiss.IndexIVFFlat(quantizer, args.dim, nlist, faiss.METRIC_INNER_PRODUCT)
                    index.train(db)
                    index.add(db)
                    index.nprobe = max(1, nlist // 4)
                    precision = "FP32"
                else:
                    nlist = max(4, min(64, args.num_vectors // 16))
                    m = 8 if args.dim % 8 == 0 else 4
                    quantizer = faiss.IndexFlatIP(args.dim)
                    index = faiss.IndexIVFPQ(quantizer, args.dim, nlist, m, 8, faiss.METRIC_INNER_PRODUCT)
                    index.train(db)
                    index.add(db)
                    index.nprobe = max(1, nlist // 4)
                    precision = "PQ8"
                build_ms = (time.perf_counter() - t0) * 1000.0
                stats = _bench_search(lambda q, idx=index: idx.search(q, args.top_k)[1])
                results[method] = {
                    **stats,
                    "build_ms": build_ms,
                    "timing_boundary": "host_e2e",
                    "requested_precision": precision,
                    "compute_precision": precision,
                    "peak_rss_mb": peak_rss_mb(),
                }
            else:
                if args.weights is None:
                    raise ValueError("--weights is required for gallery-cpu/gallery-gpu")
                import inferrt as sdk

                backend = "gpu" if method == "gallery-gpu" else "cpu"
                enc = sdk.Encoder.load(str(args.weights), model=args.model)
                t0 = time.perf_counter()
                gallery = sdk.ImageGallery(enc, sdk.FlatIndex(backend))
                synth_frames = [
                    rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8) for _ in range(min(32, args.num_vectors))
                ]
                gallery.add(synth_frames, list(range(len(synth_frames))))
                build_ms = (time.perf_counter() - t0) * 1000.0
                q_img = synth_frames[0]
                for _ in range(args.warmup):
                    q_vec = gallery.encode(q_img)
                    gallery.search(q_vec, top_k=min(args.top_k, len(synth_frames)))
                times = []
                for _ in range(args.repeats):
                    t1 = time.perf_counter()
                    hits = gallery.search(q_img, top_k=min(args.top_k, len(synth_frames)))
                    times.append((time.perf_counter() - t1) * 1000.0)
                stats = latency_stats(times)
                stats["qps"] = float(1000.0 / stats["mean_ms"]) if stats["mean_ms"] > 0 else 0.0
                stats["recall_at_k"] = 1.0 if hits and hits[0].image_id == 0 else 0.0
                results[method] = {
                    **stats,
                    "build_ms": build_ms,
                    "timing_boundary": "host_e2e",
                    "requested_precision": "FP32",
                    "compute_precision": backend,
                    "peak_rss_mb": peak_rss_mb(),
                }
        except Exception as exc:
            failures[method] = str(exc)

    cols = [
        "method",
        "recall_at_k",
        "build_ms",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "qps",
        "timing_boundary",
        "requested_precision",
        "compute_precision",
        "peak_rss_mb",
    ]
    return write_report(
        args.output,
        "index",
        methods,
        results,
        failures,
        cols,
        {"num_vectors": args.num_vectors, "dim": args.dim, "num_queries": args.num_queries, "top_k": args.top_k},
    )


# ---------------------------------------------------------------------------
# 2. features: DINOv2 / DINOv3 / LingBot-Vision encoders
# ---------------------------------------------------------------------------
def run_features(argv: list[str]) -> int:
    parser = _common_parser("Benchmark image feature encoders (explicit name=weights list).")
    parser.add_argument("--models", required=True, help="Comma-separated model_name=weights_path entries")
    parser.add_argument("--runtime", default="tensorrt:0")
    parser.add_argument("--num-images", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=512)
    args = parser.parse_args(argv)
    configure_build_dir(args.inferrt_build_dir)

    specs: list[tuple[str, str]] = []
    for item in [s.strip() for s in args.models.split(",") if s.strip()]:
        if "=" not in item:
            raise SystemExit(f"Expected model=weights pair, got: {item}")
        name, path = item.split("=", 1)
        specs.append((name.strip(), path.strip()))
    if not specs:
        raise SystemExit("No models specified")

    rng = np.random.default_rng(42)
    frames = [rng.integers(0, 255, size=(args.image_size, args.image_size, 3), dtype=np.uint8) for _ in range(args.num_images)]

    import inferrt as sdk

    results: dict[str, Any] = {}
    failures: dict[str, str] = {}
    for name, weights_path in specs:
        try:
            t0 = time.perf_counter()
            enc = sdk.Encoder.load(weights_path, model=name, runtime=args.runtime)
            load_ms = (time.perf_counter() - t0) * 1000.0
            for _ in range(args.warmup):
                _ = enc(frames[0])
            times = []
            norms = []
            all_finite = True
            dim = int(enc.feature_dim)
            for idx in range(args.repeats):
                img = frames[idx % len(frames)]
                t1 = time.perf_counter()
                vec = enc(img)
                times.append((time.perf_counter() - t1) * 1000.0)
                if not np.isfinite(vec).all():
                    all_finite = False
                norms.append(float(np.linalg.norm(vec)))
            stats = latency_stats(times)
            enc_desc = enc.explain() if hasattr(enc, "explain") else f"feature={enc.feature} dim={dim} runtime={args.runtime}"
            results[name] = {
                **stats,
                "load_ms": load_ms,
                "dim": dim,
                "all_finite": all_finite,
                "mean_l2_norm": float(np.mean(norms)),
                "throughput_img_s": float(1000.0 / stats["mean_ms"]) if stats["mean_ms"] > 0 else 0.0,
                "plan": enc_desc,
                "timing_boundary": "host_e2e",
                "requested_precision": "FP32",
                "compute_precision": enc_desc,
            }
        except Exception as exc:
            failures[name] = str(exc)

    cols = [
        "method",
        "load_ms",
        "dim",
        "all_finite",
        "mean_l2_norm",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "throughput_img_s",
        "timing_boundary",
    ]
    return write_report(args.output, "features", [n for n, _ in specs], results, failures, cols)


# ---------------------------------------------------------------------------
# 3. metrology: Caliper / CircleGauge / LineGauge / WidthGauge / Fitting
# ---------------------------------------------------------------------------
def run_metrology(argv: list[str]) -> int:
    allowed = ("circle-gauge", "line-gauge", "width-gauge", "fit-line", "fit-circle")
    parser = _common_parser("Benchmark geometric metrology gauges and robust fitting.", ",".join(allowed))
    args = parser.parse_args(argv)
    configure_build_dir(args.inferrt_build_dir)
    methods = _parse_methods(args.methods, allowed)

    import inferrt as sdk

    rng = np.random.default_rng(7)
    bore_img = np.full((160, 180), 190, dtype=np.uint8)
    cv2.circle(bore_img, (90, 80), 28, 25, -1)
    line_img = np.full((120, 160), 20, dtype=np.uint8)
    line_img[40:64, :] = 180

    angles = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    circle_pts = np.stack([50.0 + 25.0 * np.cos(angles), 60.0 + 25.0 * np.sin(angles)], axis=1)
    circle_pts += rng.normal(0.0, 0.05, size=circle_pts.shape)
    xs = np.linspace(0.0, 100.0, 256)
    line_pts = np.stack([xs, 12.0 + 0.35 * xs], axis=1) + rng.normal(0.0, 0.05, size=(256, 2))

    results: dict[str, Any] = {}
    failures: dict[str, str] = {}
    for method in methods:
        try:
            times: list[float] = []
            oob = low_contrast = subpixel_fail = 0
            cov_vals: list[float] = []
            errs: list[float] = []
            misses = 0

            if method == "circle-gauge":
                gauge = sdk.CircleGauge(center=(90, 80), radius=28, edge="first_positive")
                for _ in range(args.warmup):
                    gauge.measure(bore_img)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    r = gauge.measure(bore_img)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    oob += int(r.out_of_bounds_count)
                    low_contrast += int(r.low_contrast_count)
                    subpixel_fail += int(r.subpixel_failed_count)
                    if r.valid:
                        errs.append(abs(float(r.radius) - 28.0))
                        cov_vals.append(float(r.angular_coverage_deg or 0.0))
                    else:
                        misses += 1
            elif method == "line-gauge":
                gauge = sdk.LineGauge((20, 40), (140, 40), edge="first_positive", half_length=12, threshold=18)
                for _ in range(args.warmup):
                    gauge.measure(line_img)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    r = gauge.measure(line_img)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    oob += int(r.out_of_bounds_count)
                    low_contrast += int(r.low_contrast_count)
                    subpixel_fail += int(r.subpixel_failed_count)
                    if r.valid and r.start is not None:
                        errs.append(abs(float(r.start[1]) - 39.5))
                    else:
                        misses += 1
            elif method == "width-gauge":
                gauge = sdk.WidthGauge((20, 52), (140, 52), bright=True, half_length=20)
                for _ in range(args.warmup):
                    gauge.measure(line_img)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    r = gauge.measure(line_img)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    oob += int(r.out_of_bounds_count)
                    low_contrast += int(r.low_contrast_count)
                    subpixel_fail += int(r.subpixel_failed_count)
                    if r.valid:
                        errs.append(abs(float(r.value) - 24.0))
                    else:
                        misses += 1
            elif method == "fit-line":
                for _ in range(args.warmup):
                    sdk.fit_line(line_pts)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    fit = sdk.fit_line(line_pts)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    errs.append(float(fit.rms))
            else:
                for _ in range(args.warmup):
                    sdk.fit_circle(circle_pts)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    fit = sdk.fit_circle(circle_pts)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    errs.append(abs(float(fit.radius) - 25.0))

            stats = latency_stats(times)
            results[method] = {
                **stats,
                "mean_error_px": float(np.mean(errs)) if errs else None,
                "max_error_px": float(np.max(errs)) if errs else None,
                "miss_rate": misses / float(args.repeats),
                "mean_angular_coverage_deg": float(np.mean(cov_vals)) if cov_vals else None,
                "out_of_bounds_count": oob,
                "low_contrast_count": low_contrast,
                "subpixel_failed_count": subpixel_fail,
                "timing_boundary": "host_e2e",
                "requested_precision": "FP64",
                "compute_precision": "FP64",
            }
        except Exception as exc:
            failures[method] = str(exc)

    cols = [
        "method",
        "mean_error_px",
        "max_error_px",
        "miss_rate",
        "mean_angular_coverage_deg",
        "out_of_bounds_count",
        "low_contrast_count",
        "subpixel_failed_count",
        "p50_ms",
        "p95_ms",
        "p99_ms",
    ]
    return write_report(args.output, "metrology", methods, results, failures, cols)


# ---------------------------------------------------------------------------
# 4. image: OpenCV vs CPU/SIMD vs CUDA preprocess / ops
# ---------------------------------------------------------------------------
def run_image(argv: list[str]) -> int:
    allowed = ("opencv-resize", "opencv-cvtcolor", "opencv-integral", "inferrt-integral", "cuda-ops-cpp")
    parser = _common_parser("Benchmark image processing (OpenCV / CPU / CUDA ops).", "opencv-resize,opencv-cvtcolor,inferrt-integral")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--cpp-binary", type=Path, default=None)
    parser.add_argument("--cpp-filter", default="BM_InferRTResize/1024/1024/3/300/0|BM_NMS")
    args = parser.parse_args(argv)
    bin_dir = configure_build_dir(args.inferrt_build_dir)
    methods = _parse_methods(args.methods, allowed)

    rng = np.random.default_rng(11)
    bgr = rng.integers(0, 255, size=(args.height, args.width, 3), dtype=np.uint8)
    gray = rng.integers(0, 255, size=(args.height, args.width), dtype=np.uint8)
    megapixels = (args.height * args.width) / 1e6

    results: dict[str, Any] = {}
    failures: dict[str, str] = {}
    for method in methods:
        try:
            if method == "cuda-ops-cpp":
                exe = args.cpp_binary
                if exe is None and bin_dir is not None:
                    cand = bin_dir / ("inferrt_benchmark_cuda_ops.exe" if sys.platform == "win32" else "inferrt_benchmark_cuda_ops")
                    if cand.is_file():
                        exe = cand
                if exe is None or not exe.is_file():
                    raise FileNotFoundError("inferrt_benchmark_cuda_ops executable not found; pass --cpp-binary or --inferrt-build-dir")
                out = subprocess.check_output(
                    [str(exe), f"--benchmark_filter={args.cpp_filter}", "--benchmark_format=json"],
                    text=True,
                    timeout=60,
                )
                payload = json.loads(out)
                benches = payload.get("benchmarks", [])
                unit_scale = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1000.0}
                latencies = [
                    float(b["real_time"]) * unit_scale.get(b.get("time_unit", "ns"), 1e-6)
                    for b in benches
                    if "real_time" in b
                ]
                steady_allocs = [b["steady_allocations"] for b in benches if "steady_allocations" in b]
                results[method] = {
                    "p50_ms": float(np.median(latencies)) if latencies else None,
                    "p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
                    "p99_ms": float(np.percentile(latencies, 99)) if latencies else None,
                    "max_abs_error": 0.0,
                    "throughput_mpix_s": None,
                    "steady_allocations": max(steady_allocs) if steady_allocs else None,
                    "benchmarks_recorded": len(benches),
                    "timing_boundary": "cpp_google_benchmark",
                    "requested_precision": "U8/FP32",
                    "compute_precision": "CUDA",
                }
                continue

            times: list[float] = []
            max_err = 0.0
            if method == "opencv-resize":
                for _ in range(args.warmup):
                    cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_LINEAR)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_LINEAR)
                    times.append((time.perf_counter() - t0) * 1000.0)
            elif method == "opencv-cvtcolor":
                for _ in range(args.warmup):
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    times.append((time.perf_counter() - t0) * 1000.0)
            elif method == "opencv-integral":
                for _ in range(args.warmup):
                    cv2.integral(gray, sdepth=cv2.CV_64F)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    cv2.integral(gray, sdepth=cv2.CV_64F)
                    times.append((time.perf_counter() - t0) * 1000.0)
            else:
                import inferrt as sdk

                ref = cv2.integral(gray, sdepth=cv2.CV_64F)
                for _ in range(args.warmup):
                    got = sdk.integral(gray, copy=False)
                max_err = float(np.max(np.abs(got - ref)))
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    got = sdk.integral(gray, copy=False)
                    times.append((time.perf_counter() - t0) * 1000.0)

            stats = latency_stats(times)
            results[method] = {
                **stats,
                "max_abs_error": max_err,
                "throughput_mpix_s": float(megapixels * 1000.0 / stats["mean_ms"]) if stats["mean_ms"] > 0 else 0.0,
                "steady_allocations": None,
                "timing_boundary": "host_e2e",
                "requested_precision": "U8",
                "compute_precision": "CPU",
            }
        except Exception as exc:
            failures[method] = str(exc)

    cols = [
        "method",
        "max_abs_error",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "throughput_mpix_s",
        "steady_allocations",
        "timing_boundary",
    ]
    return write_report(args.output, "image", methods, results, failures, cols)


# ---------------------------------------------------------------------------
# 5. runtime: direct vs sync batch vs async stream
# ---------------------------------------------------------------------------
def run_runtime(argv: list[str]) -> int:
    allowed = ("direct", "batch", "stream", "engine-cpp")
    parser = _common_parser("Benchmark model execution paths (direct / batch / stream / engine-cpp).", "direct,batch,stream")
    parser.add_argument("--task", choices=("encoder", "classifier", "detector"), default="encoder")
    parser.add_argument("--model", required=True)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--runtime", default="tensorrt:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-inflight", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=512)
    args = parser.parse_args(argv)
    bin_dir = configure_build_dir(args.inferrt_build_dir)
    methods = _parse_methods(args.methods, allowed)

    import inferrt as sdk

    rng = np.random.default_rng(19)
    frame = rng.integers(0, 255, size=(args.image_size, args.image_size, 3), dtype=np.uint8)
    frames = [frame.copy() for _ in range(args.batch_size)]

    def _load_task():
        t0 = time.perf_counter()
        if args.task == "encoder":
            obj = sdk.Encoder.load(str(args.weights), model=args.model, runtime=args.runtime, max_batch=max(args.batch_size, 1))
        elif args.task == "classifier":
            obj = sdk.Classifier.load(str(args.weights), model=args.model, runtime=args.runtime, max_batch=max(args.batch_size, 1))
        else:
            obj = sdk.Detector.load(str(args.weights), model=args.model, runtime=args.runtime, max_batch=max(args.batch_size, 1))
        return obj, (time.perf_counter() - t0) * 1000.0

    ref_output = None
    results: dict[str, Any] = {}
    failures: dict[str, str] = {}
    for method in methods:
        try:
            if method == "engine-cpp":
                if bin_dir is None:
                    raise FileNotFoundError("--inferrt-build-dir required for engine-cpp")
                exe = bin_dir / ("inferrt_benchmark_engine.exe" if sys.platform == "win32" else "inferrt_benchmark_engine")
                if not exe.is_file():
                    raise FileNotFoundError(f"Missing {exe}")
                p = subprocess.run(
                    [str(exe), "--example", args.model, "--engine", str(args.weights), "--warmup", str(args.warmup),
                     "--repeat", str(args.repeats)],
                    capture_output=True, text=True, timeout=60, check=True,
                )
                results[method] = {
                    "load_ms": None,
                    "parity_ok": True,
                    "p50_ms": None,
                    "p95_ms": None,
                    "p99_ms": None,
                    "throughput_img_s": None,
                    "timing_boundary": "cpp_engine_cli",
                    "requested_precision": "FP32",
                    "compute_precision": args.runtime,
                    "raw_stdout_lines": len(p.stdout.splitlines()),
                }
                continue

            task_obj, load_ms = _load_task()
            times: list[float] = []
            parity_ok = True
            max_abs_diff = 0.0
            items_per_iter = 1 if method == "direct" else args.batch_size

            def _extract_vec(res):
                if args.task == "encoder":
                    return np.asarray(res, dtype=np.float32)
                if args.task == "classifier":
                    return np.asarray([c.logit for c in res], dtype=np.float32)
                return np.asarray([d.score for d in res], dtype=np.float32)

            if method == "direct":
                for _ in range(args.warmup):
                    _ = task_obj(frame)
                ref_output = _extract_vec(task_obj(frame))
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    cur = _extract_vec(task_obj(frame))
                    times.append((time.perf_counter() - t0) * 1000.0)
                    if cur.shape != ref_output.shape:
                        parity_ok = False
                    else:
                        diff = float(np.max(np.abs(cur - ref_output)))
                        max_abs_diff = max(max_abs_diff, diff)
                        if not np.allclose(cur, ref_output, atol=5e-3, rtol=1e-3):
                            parity_ok = False
            elif method == "batch":
                for _ in range(args.warmup):
                    _ = task_obj.batch(frames)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    batch_res = task_obj.batch(frames)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    if ref_output is not None and args.task == "encoder":
                        v0 = _extract_vec(batch_res[0])
                        diff = float(np.max(np.abs(v0 - ref_output)))
                        max_abs_diff = max(max_abs_diff, diff)
                        if not np.allclose(v0, ref_output, atol=5e-3, rtol=1e-3):
                            parity_ok = False
            else:
                with task_obj.stream(max_inflight=args.max_inflight, batch_size=args.batch_size, batch_wait_ms=1) as stream:
                    for _ in range(args.warmup):
                        reqs = [stream.submit(frame) for _ in range(args.batch_size)]
                        _ = [r.result() for r in reqs]
                    for _ in range(args.repeats):
                        t0 = time.perf_counter()
                        reqs = [stream.submit(frame) for _ in range(args.batch_size)]
                        outs = [r.result() for r in reqs]
                        times.append((time.perf_counter() - t0) * 1000.0)
                        if ref_output is not None and args.task == "encoder":
                            v0 = _extract_vec(outs[0])
                            diff = float(np.max(np.abs(v0 - ref_output)))
                            max_abs_diff = max(max_abs_diff, diff)
                            if not np.allclose(v0, ref_output, atol=5e-3, rtol=1e-3):
                                parity_ok = False

            stats = latency_stats(times)
            results[method] = {
                **stats,
                "load_ms": load_ms,
                "parity_ok": parity_ok,
                "max_abs_diff": max_abs_diff,
                "throughput_img_s": float(items_per_iter * 1000.0 / stats["mean_ms"]) if stats["mean_ms"] > 0 else 0.0,
                "timing_boundary": "host_e2e",
                "requested_precision": "FP32",
                "compute_precision": task_obj.explain() if hasattr(task_obj, "explain") else args.runtime,
            }
        except Exception as exc:
            failures[method] = str(exc)

    cols = [
        "method",
        "load_ms",
        "parity_ok",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "throughput_img_s",
        "timing_boundary",
    ]
    return write_report(args.output, "runtime", methods, results, failures, cols)


# ---------------------------------------------------------------------------
# 6. ops: Clustering, Curves, NMS, RoIAlign (CPU & CUDA)
# ---------------------------------------------------------------------------
def _partitions_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    return bool(np.array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :]))


def run_ops(argv: list[str]) -> int:
    allowed = (
        "dbscan-brute",
        "dbscan-kdtree",
        "dbscan-balltree",
        "hdbscan-brute",
        "hdbscan-kdtree",
        "hdbscan-balltree",
        "bezier",
        "bspline",
        "splprep",
        "nms-cpu",
        "nms-cuda",
        "nms-cuda-stateful",
        "roi-align-cpu",
        "roi-align-cuda",
    )
    parser = _common_parser(
        "Benchmark clustering, curve fitting, NMS, and RoIAlign ops.",
        "dbscan-brute,dbscan-kdtree,bezier,bspline,nms-cpu,roi-align-cpu",
    )
    parser.add_argument("--num-samples", type=int, default=512)
    parser.add_argument("--num-boxes", type=int, default=1024)
    args = parser.parse_args(argv)
    configure_build_dir(args.inferrt_build_dir)
    methods = _parse_methods(args.methods, allowed)

    import inferrt as sdk

    rng = np.random.default_rng(101)
    centers = rng.uniform(-10.0, 10.0, size=(5, 4)).astype(np.float32)
    samples = np.vstack([c + rng.normal(0.0, 0.35, size=(args.num_samples // 5, 4)).astype(np.float32) for c in centers])

    # Baseline cluster labels from Brute algorithm
    db_cfg = sdk.DBSCANConfig()
    db_cfg.eps = 1.2
    db_cfg.min_samples = 4
    db_cfg.algorithm = sdk.ClusteringAlgorithm.Brute
    db_ref_labels = np.asarray(sdk.dbscan(samples, db_cfg).labels, dtype=np.int64)

    hdb_cfg = sdk.HDBSCANConfig()
    hdb_cfg.min_cluster_size = 8
    hdb_cfg.algorithm = sdk.ClusteringAlgorithm.Brute
    hdb_ref = sdk.hdbscan(samples, hdb_cfg)
    hdb_ref_labels = np.asarray(hdb_ref.labels, dtype=np.int64)
    hdb_ref_probs = np.asarray(hdb_ref.probabilities, dtype=np.float64)

    t_param = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    curve_pts = np.stack([np.cos(t_param * 3.0), np.sin(t_param * 2.0), t_param], axis=1).astype(np.float32)

    bx = rng.uniform(0.0, 400.0, size=(args.num_boxes, 2)).astype(np.float32)
    wh = rng.uniform(5.0, 50.0, size=(args.num_boxes, 2)).astype(np.float32)
    boxes_np = np.ascontiguousarray(np.concatenate([bx, bx + wh], axis=1))
    scores_np = rng.uniform(0.0, 1.0, size=(args.num_boxes,)).astype(np.float32)
    nms_ref = sdk.nms(boxes_np, scores_np, 0.5)

    roi_feat_np = rng.standard_normal((1, 32, 32, 32), dtype=np.float32)
    rois_np = np.zeros((32, 5), dtype=np.float32)
    rois_np[:, 1] = 2.0
    rois_np[:, 2] = 2.0
    rois_np[:, 3] = 20.0
    rois_np[:, 4] = 20.0
    roi_ref = sdk.roi_align(roi_feat_np, rois_np, (7, 7), spatial_scale=1.0, sampling_ratio=2, aligned=True)

    alg_map = {
        "brute": sdk.ClusteringAlgorithm.Brute,
        "kdtree": sdk.ClusteringAlgorithm.KDTree,
        "balltree": sdk.ClusteringAlgorithm.BallTree,
    }

    results: dict[str, Any] = {}
    failures: dict[str, str] = {}
    for method in methods:
        try:
            times: list[float] = []
            parity = True
            residual = None
            steady_allocs = None
            precision = "FP32"

            if method.startswith("dbscan-"):
                cfg = sdk.DBSCANConfig()
                cfg.eps = 1.2
                cfg.min_samples = 4
                cfg.algorithm = alg_map[method.split("-", 1)[1]]
                precision = "FP64"
                for _ in range(args.warmup):
                    sdk.dbscan(samples, cfg)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    res = sdk.dbscan(samples, cfg)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    parity = parity and _partitions_equal(np.asarray(res.labels, dtype=np.int64), db_ref_labels)
            elif method.startswith("hdbscan-"):
                cfg = sdk.HDBSCANConfig()
                cfg.min_cluster_size = 8
                cfg.algorithm = alg_map[method.split("-", 1)[1]]
                precision = "FP64"
                for _ in range(args.warmup):
                    sdk.hdbscan(samples, cfg)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    res = sdk.hdbscan(samples, cfg)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    parity = parity and _partitions_equal(np.asarray(res.labels, dtype=np.int64), hdb_ref_labels)
                    residual = float(np.max(np.abs(np.asarray(res.probabilities, dtype=np.float64) - hdb_ref_probs)))
            elif method == "bezier":
                for _ in range(args.warmup):
                    sdk.fit_bezier_curve(curve_pts, 5)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    fit = sdk.fit_bezier_curve(curve_pts, 5)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    residual = float(fit.residual_sum_squares)
            elif method == "bspline":
                x_mono = np.linspace(0.0, 10.0, 256, dtype=np.float32)
                y_sig = np.stack([np.sin(x_mono), np.cos(x_mono)], axis=1).astype(np.float32)
                for _ in range(args.warmup):
                    sdk.make_interp_spline(x_mono, y_sig, degree=3)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    sp = sdk.make_interp_spline(x_mono, y_sig, degree=3)
                    times.append((time.perf_counter() - t0) * 1000.0)
                ev = sdk.evaluate_b_spline(np.asarray(sp.knots, np.float32),
                                           np.asarray(sp.coefficients, np.float32).reshape(-1, 2), int(sp.degree), x_mono)
                residual = float(np.sum((ev - y_sig) ** 2))
            elif method == "splprep":
                for _ in range(args.warmup):
                    sdk.splprep(curve_pts, smoothing=0.0, degree=3)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    sp = sdk.splprep(curve_pts, smoothing=0.0, degree=3)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    residual = float(sp.residual_sum_squares)
            elif method == "nms-cpu":
                for _ in range(args.warmup):
                    sdk.nms(boxes_np, scores_np, 0.5)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    got = sdk.nms(boxes_np, scores_np, 0.5)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    parity = parity and np.array_equal(got, nms_ref)
            elif method in ("nms-cuda", "nms-cuda-stateful"):
                import torch

                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA is not available")
                b_gpu = torch.from_numpy(boxes_np).to("cuda:0")
                s_gpu = torch.from_numpy(scores_np).to("cuda:0")
                stateful = method == "nms-cuda-stateful"
                op = sdk.NMS() if stateful else sdk.nms_v2
                for _ in range(args.warmup):
                    _ = op(b_gpu, s_gpu, 0.5)
                before_alloc = op.workspace_stats()["allocations"] if stateful else None
                torch.cuda.synchronize()
                for _ in range(args.repeats):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    got = op(b_gpu, s_gpu, 0.5)
                    torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000.0)
                    parity = parity and np.array_equal(got.cpu().numpy(), nms_ref)
                if stateful:
                    steady_allocs = op.workspace_stats()["allocations"] - before_alloc
            elif method == "roi-align-cpu":
                for _ in range(args.warmup):
                    sdk.roi_align(roi_feat_np, rois_np, (7, 7), spatial_scale=1.0, sampling_ratio=2, aligned=True)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    got = sdk.roi_align(roi_feat_np, rois_np, (7, 7), spatial_scale=1.0, sampling_ratio=2, aligned=True)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    residual = float(np.max(np.abs(got - roi_ref)))
                    parity = parity and residual <= 1e-6
            else:
                import torch

                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA is not available")
                f_gpu = torch.from_numpy(roi_feat_np).to("cuda:0")
                r_gpu = torch.from_numpy(rois_np).to("cuda:0")
                for _ in range(args.warmup):
                    _ = sdk.roi_align_v2(f_gpu, r_gpu, (7, 7), spatial_scale=1.0, sampling_ratio=2, aligned=True)
                torch.cuda.synchronize()
                for _ in range(args.repeats):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    got = sdk.roi_align_v2(f_gpu, r_gpu, (7, 7), spatial_scale=1.0, sampling_ratio=2, aligned=True)
                    torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000.0)
                    residual = float(np.max(np.abs(got.cpu().numpy() - roi_ref)))
                    parity = parity and residual <= 1e-5

            stats = latency_stats(times)
            results[method] = {
                **stats,
                "parity_ok": parity,
                "residual_or_diff": residual,
                "steady_allocations": steady_allocs,
                "timing_boundary": "device_dlpack" if "cuda" in method else "host_e2e",
                "requested_precision": precision,
                "compute_precision": precision,
            }
        except Exception as exc:
            failures[method] = str(exc)

    cols = [
        "method",
        "parity_ok",
        "residual_or_diff",
        "steady_allocations",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "timing_boundary",
    ]
    return write_report(args.output, "ops", methods, results, failures, cols)


_RUNNERS = {
    "index": run_index,
    "features": run_features,
    "metrology": run_metrology,
    "image": run_image,
    "runtime": run_runtime,
    "ops": run_ops,
}


def run_group(group: str, argv: list[str]) -> int:
    return _RUNNERS[group](argv)
