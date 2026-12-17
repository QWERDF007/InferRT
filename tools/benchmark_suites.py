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
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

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
        from ctypes import wintypes

        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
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
        get_proc = ctypes.windll.kernel32.GetCurrentProcess
        get_proc.restype = wintypes.HANDLE
        get_mem = ctypes.windll.psapi.GetProcessMemoryInfo
        get_mem.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        get_mem.restype = wintypes.BOOL
        if get_mem(get_proc(), ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 3)
        return None
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        return round(rss / divisor, 3)
    except Exception:
        return None


def _vram_info(device_id: int = 0) -> tuple[float | None, str]:
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            cuda = getattr(torch_mod, "cuda", None)
            if cuda is not None and cuda.is_available() and cuda.is_initialized():
                peak_bytes = float(cuda.max_memory_allocated(device_id))
                return round(peak_bytes / (1024.0 * 1024.0), 3), "torch_cuda_max_allocated"
        except Exception:
            pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            timeout=5,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        pid = os.getpid()
        for line in out.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) == pid:
                try:
                    return round(float(parts[1]), 3), "nvidia_smi_process"
                except ValueError:
                    pass
    except (OSError, subprocess.SubprocessError):
        pass
    return None, "unavailable"


def peak_vram_mb(device_id: int = 0) -> float | None:
    return _vram_info(device_id)[0]


def _parse_device_id(target: str) -> int | None:
    lowered = target.strip().lower()
    if not lowered or lowered == "cpu" or lowered.endswith(":cpu"):
        return None
    if ":" in lowered:
        suffix = lowered.rsplit(":", 1)[1]
        if suffix.isdigit():
            return int(suffix)
    if any(token in lowered for token in ("cuda", "gpu", "tensorrt")):
        return 0
    return None


def _resource_fields(
    device: str,
    requested_precision: str,
    compute_precision: str,
    timing_boundary: str,
    *,
    steady_allocations: int | None = None,
    pinned_memory_mb: float | None = None,
    vram_device_id: int | None = None,
    subprocess_scope: bool = False,
    workspace_bytes: int | None = None,
) -> dict[str, Any]:
    if subprocess_scope:
        rss_mb, vram_mb, vram_scope = None, None, "unavailable_subprocess"
    else:
        rss_mb = peak_rss_mb()
        if vram_device_id is None:
            vram_mb, vram_scope = None, "not_applicable_cpu"
        else:
            vram_mb, vram_scope = _vram_info(vram_device_id)
    return {
        "device": device,
        "requested_precision": requested_precision,
        "compute_precision": compute_precision,
        "timing_boundary": timing_boundary,
        "workspace_bytes": workspace_bytes,
        "peak_rss_mb": rss_mb,
        "peak_vram_mb": vram_mb,
        "vram_scope": vram_scope,
        "pinned_memory_mb": pinned_memory_mb,
        "steady_allocations": steady_allocations,
    }


def _summary_resource_overrides(
    task_obj: Any,
    fallback_device: str,
    fallback_requested_precision: str,
) -> tuple[str, str, str, int | None]:
    summary = getattr(task_obj, "execution_summary", None)
    if isinstance(summary, Mapping):
        device = str(summary.get("device") or fallback_device)
        requested_precision = str(summary.get("requested_precision") or fallback_requested_precision)
        compute_precision = str(summary.get("verified_precision") or "unverified")
        ws = summary.get("workspace_bytes")
        workspace_bytes = int(ws) if isinstance(ws, (int, np.integer)) and not isinstance(ws, bool) else None
        return device, requested_precision, compute_precision, workspace_bytes
    return fallback_device, fallback_requested_precision, "unverified", None


def _load_dataset_images(dataset_dir: Path) -> list[np.ndarray]:
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images: list[np.ndarray] = []
    for path in sorted(p for p in dataset_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts):
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is not None and frame.size > 0:
            images.append(frame)
    if not images:
        raise ValueError(f"No readable images found in dataset directory: {dataset_dir}")
    return images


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
    vram_mb, vram_scope = _vram_info(0)
    report: dict[str, Any] = {
        "group": group,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "gpu_inventory": gpu_inventory(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        **_sdk_info(),
        "peak_rss_mb": peak_rss_mb(),
        "peak_vram_mb": vram_mb,
        "vram_scope": vram_scope,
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
def _index_quality_metrics(
    exact_scores: np.ndarray,
    pred_ranked: list[list[int]],
    top_k: int,
    score_tie_tol: float = 1e-5,
) -> dict[str, float | None]:
    num_queries = len(pred_ranked)
    if num_queries == 0:
        return {
            "recall_at_1": 0.0,
            "recall_at_3": None,
            "recall_at_k": 0.0,
            "order_match_rate": 0.0,
            "mrr_at_k": 0.0,
        }
    gallery_size = int(exact_scores.shape[1])
    recall1_sum = 0.0
    recall3_sum = 0.0
    recallk_sum = 0.0
    order_exact_sum = 0.0
    mrr_sum = 0.0
    for i in range(num_queries):
        scores = exact_scores[i]
        gt_order = np.argsort(-scores, kind="stable")[:top_k].tolist()
        raw_pred = [int(x) for x in pred_ranked[i][:top_k]]
        # Faiss uses -1 for missing candidates: treat -1 as a miss (never negative-index scores[-1]).
        seen_valid: set[int] = set()
        for doc_id in raw_pred:
            if doc_id == -1:
                continue
            if doc_id < 0 or doc_id >= gallery_size:
                raise ValueError(
                    f"Out-of-range ID in index ranking for query {i}: {doc_id} (gallery_size={gallery_size})"
                )
            if doc_id in seen_valid:
                raise ValueError(f"Duplicate IDs in index ranking for query {i}: {raw_pred}")
            seen_valid.add(doc_id)

        def _valid_score(doc_id: int) -> float | None:
            if doc_id < 0:
                return None
            return float(scores[doc_id])

        gt_set = set(gt_order)
        recallk_sum += len(gt_set.intersection(seen_valid)) / float(top_k)

        top1_score = float(scores[gt_order[0]])
        if raw_pred:
            s0 = _valid_score(raw_pred[0])
            if s0 is not None and s0 >= top1_score - score_tie_tol:
                recall1_sum += 1.0

        if top_k >= 3:
            valid_top3 = {doc_id for doc_id in raw_pred[:3] if doc_id >= 0}
            recall3_sum += len(set(gt_order[:3]).intersection(valid_top3)) / 3.0

        if len(raw_pred) == top_k and all(
            (s := _valid_score(raw_pred[r])) is not None and s >= float(scores[gt_order[r]]) - score_tie_tol
            for r in range(top_k)
        ):
            order_exact_sum += 1.0

        rr = 0.0
        for rank, doc_id in enumerate(raw_pred, start=1):
            s = _valid_score(doc_id)
            if s is not None and s >= top1_score - score_tie_tol:
                rr = 1.0 / float(rank)
                break
        mrr_sum += rr
    return {
        "recall_at_1": recall1_sum / num_queries,
        "recall_at_3": (recall3_sum / num_queries) if top_k >= 3 else None,
        "recall_at_k": recallk_sum / num_queries,
        "order_match_rate": order_exact_sum / num_queries,
        "mrr_at_k": mrr_sum / num_queries,
    }


def _validate_index_top_k(top_k: int, gallery_size: int) -> None:
    if top_k < 1 or top_k >= gallery_size:
        raise ValueError(
            f"top_k ({top_k}) must be in [1, gallery_size - 1] (gallery_size={gallery_size}); "
            "pass a smaller --top-k or a larger dataset/num-vectors to avoid degenerate Recall@K"
        )


def _run_cpp_faiss_index(
    bin_dir: Path | None,
    py_faiss_exc: Exception,
    method: str,
    db: np.ndarray,
    queries: np.ndarray,
    top_k: int,
    warmup: int,
    repeats: int,
    query_mode: str,
    exact_scores: np.ndarray,
    common_contract: dict[str, Any],
) -> dict[str, Any]:
    """Run native inferrt_benchmark_index executable when Python faiss is unavailable."""
    exe = None
    if bin_dir is not None:
        cand = bin_dir / ("inferrt_benchmark_index.exe" if sys.platform == "win32" else "inferrt_benchmark_index")
        if cand.is_file():
            exe = cand
    if exe is None:
        raise RuntimeError(
            f"Python faiss unavailable ({py_faiss_exc}) and native inferrt_benchmark_index not found; "
            "build inferrt_benchmark_index and pass --inferrt-build-dir"
        ) from py_faiss_exc
    gallery_size, vector_dim = int(db.shape[0]), int(db.shape[1])
    num_queries_eval = int(queries.shape[0])
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_file = Path(tmp_dir) / "db.f32"
        q_file = Path(tmp_dir) / "queries.f32"
        np.ascontiguousarray(db, dtype=np.float32).tofile(db_file)
        np.ascontiguousarray(queries, dtype=np.float32).tofile(q_file)
        raw_json = subprocess.check_output(
            [
                str(exe),
                "--method", method,
                "--db", str(db_file),
                "--queries", str(q_file),
                "--num-vectors", str(gallery_size),
                "--dim", str(vector_dim),
                "--num-queries", str(num_queries_eval),
                "--top-k", str(top_k),
                "--warmup", str(warmup),
                "--repeats", str(repeats),
                "--query-mode", query_mode,
            ],
            text=True,
            timeout=120,
        )
    cpp_res = json.loads(raw_json)
    stats = latency_stats([float(x) for x in cpp_res["times_ms"]])
    if query_mode == "batch":
        stats["qps"] = float(num_queries_eval * 1000.0 / stats["mean_ms"]) if stats["mean_ms"] > 0 else 0.0
    else:
        stats["qps"] = float(1000.0 / stats["mean_ms"]) if stats["mean_ms"] > 0 else 0.0
    stats["search_p50_ms"] = stats["p50_ms"]
    stats["encode_p50_ms"] = None
    stats.update(_index_quality_metrics(exact_scores, cpp_res["ranked_ids"], top_k))
    dev = str(cpp_res["device"])
    prec = str(cpp_res["precision"])
    res = _resource_fields(
        dev,
        prec,
        prec,
        f"cpp_faiss_{query_mode}",
        vram_device_id=0 if dev.startswith("cuda") else None,
        subprocess_scope=True,
    )
    rss_raw = cpp_res.get("peak_rss_mb")
    vram_raw = cpp_res.get("peak_vram_mb")
    if rss_raw is not None:
        res["peak_rss_mb"] = round(float(rss_raw), 3)
    if dev.startswith("cuda"):
        if vram_raw is not None:
            res["peak_vram_mb"] = round(float(vram_raw), 3)
            res["vram_scope"] = "cpp_subprocess_cuda_meminfo"
    elif rss_raw is not None:
        res["vram_scope"] = "not_applicable_cpu"
    index_bytes_raw = cpp_res.get("index_bytes")
    return {
        **stats,
        **common_contract,
        "build_ms": float(cpp_res["build_ms"]),
        "index_bytes": int(index_bytes_raw) if index_bytes_raw is not None else None,
        **res,
    }


def _python_faiss_index_bytes(faiss_mod: Any, index_obj: Any, is_gpu: bool) -> int | None:
    if not hasattr(faiss_mod, "write_index"):
        return None
    cpu_obj = faiss_mod.index_gpu_to_cpu(index_obj) if is_gpu and hasattr(faiss_mod, "index_gpu_to_cpu") else index_obj
    with tempfile.TemporaryDirectory() as tmp_dir:
        idx_path = Path(tmp_dir) / "measured_index.faiss"
        faiss_mod.write_index(cpu_obj, str(idx_path))
        return int(idx_path.stat().st_size)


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
    parser.add_argument("--dataset", type=Path, default=None)
    args = parser.parse_args(argv)
    bin_dir = configure_build_dir(args.inferrt_build_dir)
    methods = _parse_methods(args.methods, allowed)

    cols = [
        "method",
        "recall_at_1",
        "recall_at_3",
        "recall_at_k",
        "order_match_rate",
        "mrr_at_k",
        "gallery_size",
        "vector_dim",
        "num_queries_evaluated",
        "effective_top_k",
        "query_mode",
        "vector_source",
        "build_ms",
        "encode_p50_ms",
        "search_p50_ms",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "qps",
        "device",
        "timing_boundary",
        "requested_precision",
        "compute_precision",
        "index_bytes",
        "peak_rss_mb",
        "peak_vram_mb",
    ]
    extra_meta = {
        "num_vectors": args.num_vectors,
        "dim": args.dim,
        "num_queries": args.num_queries,
        "top_k": args.top_k,
    }

    rng = np.random.default_rng(args.seed)
    has_gallery = any(m in ("gallery-cpu", "gallery-gpu") for m in methods)
    results: dict[str, Any] = {}
    failures: dict[str, str] = {}

    if args.repeats < 1:
        for method in methods:
            failures[method] = f"repeats must be >= 1, got {args.repeats}"
        return write_report(args.output, "index", methods, results, failures, cols, extra_meta)

    shared_enc = None
    gallery_frames: list[np.ndarray] = []
    query_frames: list[np.ndarray] = []
    try:
        if has_gallery:
            if args.weights is None:
                raise ValueError("--weights is required for gallery-cpu/gallery-gpu")
            import inferrt as sdk

            if args.dataset is not None:
                gallery_frames = _load_dataset_images(args.dataset)
                data_kind = "dataset"
            else:
                gallery_count = max(1, min(64, args.num_vectors))
                gallery_frames = [
                    rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8) for _ in range(gallery_count)
                ]
                data_kind = "synthetic"
            _validate_index_top_k(args.top_k, len(gallery_frames))

            num_queries = min(args.num_queries, min(16, len(gallery_frames)))
            if args.dataset is not None:
                query_frames = gallery_frames[:num_queries]
            else:
                in_gallery_q = max(1, num_queries // 2)
                novel_q = num_queries - in_gallery_q
                query_frames = [
                    *gallery_frames[:in_gallery_q],
                    *[rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8) for _ in range(novel_q)],
                ]

            shared_enc = sdk.Encoder.load(str(args.weights), model=args.model)
            db = np.ascontiguousarray(shared_enc.batch(gallery_frames), dtype=np.float32)
            queries = np.ascontiguousarray(shared_enc.batch(query_frames), dtype=np.float32)
            query_mode = "single"
            timing_boundary = "single_query_host_e2e"
            vector_source = f"encoder:{args.model}"
        else:
            _validate_index_top_k(args.top_k, args.num_vectors)
            db = rng.standard_normal((args.num_vectors, args.dim), dtype=np.float32)
            db /= np.linalg.norm(db, axis=1, keepdims=True) + 1e-12
            queries = rng.standard_normal((args.num_queries, args.dim), dtype=np.float32)
            queries /= np.linalg.norm(queries, axis=1, keepdims=True) + 1e-12
            data_kind = "synthetic"
            query_mode = "batch"
            timing_boundary = "batch_query_host_e2e"
            vector_source = "synthetic_random"
    except Exception as exc:
        for method in methods:
            failures[method] = str(exc)
        return write_report(args.output, "index", methods, results, failures, cols, extra_meta)

    gallery_size = int(db.shape[0])
    vector_dim = int(db.shape[1])
    num_queries_eval = int(queries.shape[0])
    top_k = int(args.top_k)
    exact_scores = queries @ db.T
    single_queries_1d = [queries[qi] for qi in range(num_queries_eval)]
    single_queries_2d = [queries[qi : qi + 1] for qi in range(num_queries_eval)]
    common_contract = {
        "gallery_size": gallery_size,
        "vector_dim": vector_dim,
        "num_queries_evaluated": num_queries_eval,
        "effective_top_k": top_k,
        "query_mode": query_mode,
        "vector_source": vector_source,
        "data_kind": data_kind,
    }

    # 统一计时终点：仅计量取得原始搜索结果所需时间，ID 提取与质量评估一律在计时外完成。
    def _bench_batch_search(fn, extract_ids):
        for _ in range(args.warmup):
            _ = fn(queries)
        times: list[float] = []
        last_raw = None
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            raw = fn(queries)
            times.append((time.perf_counter() - t0) * 1000.0)
            last_raw = raw
        stats = latency_stats(times)
        stats["qps"] = float(num_queries_eval * 1000.0 / stats["mean_ms"]) if stats["mean_ms"] > 0 else 0.0
        stats["search_p50_ms"] = stats["p50_ms"]
        stats["encode_p50_ms"] = None
        stats.update(_index_quality_metrics(exact_scores, extract_ids(last_raw), top_k))
        return stats

    def _bench_single_search(fn_one, extract_ids):
        for _ in range(args.warmup):
            _ = fn_one(0)
        times: list[float] = []
        last_raw_list: list[Any] = []
        for _ in range(args.repeats):
            cur_raw: list[Any] = []
            for q_idx in range(num_queries_eval):
                t0 = time.perf_counter()
                raw = fn_one(q_idx)
                times.append((time.perf_counter() - t0) * 1000.0)
                cur_raw.append(raw)
            last_raw_list = cur_raw
        stats = latency_stats(times)
        stats["qps"] = float(1000.0 / stats["mean_ms"]) if stats["mean_ms"] > 0 else 0.0
        stats["search_p50_ms"] = stats["p50_ms"]
        stats["encode_p50_ms"] = None
        last_ranked = [extract_ids(raw) for raw in last_raw_list]
        stats.update(_index_quality_metrics(exact_scores, last_ranked, top_k))
        return stats

    for method in methods:
        try:
            if method == "exact-numpy":
                t0 = time.perf_counter()
                db_t = np.ascontiguousarray(db.T)
                build_ms = (time.perf_counter() - t0) * 1000.0
                if query_mode == "single":
                    stats = _bench_single_search(
                        lambda qi: np.argsort(-(single_queries_1d[qi] @ db_t), kind="stable")[:top_k],
                        lambda raw: [int(x) for x in raw],
                    )
                else:
                    stats = _bench_batch_search(
                        lambda q: np.argsort(-(q @ db_t), axis=1, kind="stable")[:, :top_k],
                        lambda raw: [[int(x) for x in row] for row in raw],
                    )
                results[method] = {
                    **stats,
                    **common_contract,
                    "build_ms": build_ms,
                    "index_bytes": int(db.nbytes),
                    **_resource_fields("cpu", "FP32", "FP32", timing_boundary),
                }
            elif method in ("flat-cpu", "flat-gpu", "ivf-cpu", "ivf-pq-cpu"):
                try:
                    import faiss
                except (ImportError, OSError) as py_faiss_exc:
                    results[method] = _run_cpp_faiss_index(
                        bin_dir,
                        py_faiss_exc,
                        method,
                        db,
                        queries,
                        top_k,
                        args.warmup,
                        args.repeats,
                        query_mode,
                        exact_scores,
                        common_contract,
                    )
                    continue

                t0 = time.perf_counter()
                if method == "flat-cpu":
                    index = faiss.IndexFlatIP(vector_dim)
                    index.add(db)
                    precision = "FP32"
                elif method == "flat-gpu":
                    res = faiss.StandardGpuResources()
                    index = faiss.index_cpu_to_gpu(res, 0, faiss.IndexFlatIP(vector_dim))
                    index.add(db)
                    precision = "FP32"
                elif method == "ivf-cpu":
                    nlist = max(1, min(64, gallery_size // 40))
                    quantizer = faiss.IndexFlatIP(vector_dim)
                    index = faiss.IndexIVFFlat(quantizer, vector_dim, nlist, faiss.METRIC_INNER_PRODUCT)
                    index.train(db)
                    index.add(db)
                    index.nprobe = max(1, nlist // 4)
                    precision = "FP32"
                else:
                    nlist = max(1, min(64, gallery_size // 40))
                    m = next((d for d in (8, 4, 2, 1) if vector_dim % d == 0), 1)
                    nbits = 8 if gallery_size >= 256 else 4
                    if gallery_size < (1 << nbits):
                        raise RuntimeError("ivf-pq-cpu requires at least 16 training vectors")
                    quantizer = faiss.IndexFlatIP(vector_dim)
                    index = faiss.IndexIVFPQ(quantizer, vector_dim, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT)
                    index.train(db)
                    index.add(db)
                    index.nprobe = max(1, nlist // 4)
                    precision = "PQ8" if nbits == 8 else "PQ4"
                build_ms = (time.perf_counter() - t0) * 1000.0
                if query_mode == "single":
                    stats = _bench_single_search(
                        lambda qi, idx=index: idx.search(single_queries_2d[qi], top_k),
                        lambda raw: [int(x) for x in raw[1][0]],
                    )
                else:
                    stats = _bench_batch_search(
                        lambda q, idx=index: idx.search(q, top_k),
                        lambda raw: [[int(x) for x in row] for row in raw[1]],
                    )
                is_gpu = method == "flat-gpu"
                results[method] = {
                    **stats,
                    **common_contract,
                    "build_ms": build_ms,
                    "index_bytes": _python_faiss_index_bytes(faiss, index, is_gpu),
                    **_resource_fields(
                        "cuda:0" if is_gpu else "cpu",
                        precision,
                        precision,
                        timing_boundary,
                        vram_device_id=0 if is_gpu else None,
                    ),
                }
            else:
                import inferrt as sdk

                backend = "gpu" if method == "gallery-gpu" else "cpu"
                device = "cuda:0" if backend == "gpu" else "cpu"
                t0 = time.perf_counter()
                gallery = sdk.ImageGallery(shared_enc, sdk.FlatIndex(backend))
                gallery.add(gallery_frames, list(range(len(gallery_frames))))
                build_ms = (time.perf_counter() - t0) * 1000.0

                for _ in range(args.warmup):
                    _ = gallery.encode(query_frames[0])

                encode_times: list[float] = []
                encoded_queries = []
                for q_frame in query_frames:
                    te = time.perf_counter()
                    encoded_queries.append(gallery.encode(q_frame))
                    encode_times.append((time.perf_counter() - te) * 1000.0)

                stats = _bench_single_search(
                    lambda qi: gallery.search(encoded_queries[qi], top_k=top_k),
                    lambda hits: [int(h.image_id) for h in hits],
                )
                encode_stats = latency_stats(encode_times)
                stats["encode_p50_ms"] = encode_stats["p50_ms"]
                results[method] = {
                    **stats,
                    **common_contract,
                    "build_ms": build_ms,
                    "index_bytes": int(db.nbytes),
                    **_resource_fields(
                        device,
                        "FP32",
                        "FP32",
                        timing_boundary,
                        vram_device_id=0 if backend == "gpu" else None,
                    ),
                }
        except Exception as exc:
            failures[method] = str(exc)

    return write_report(args.output, "index", methods, results, failures, cols, extra_meta)


# ---------------------------------------------------------------------------
# 2. features: DINOv2 / DINOv3 / LingBot-Vision encoders
# ---------------------------------------------------------------------------
def _load_labeled_roi_crops(dataset_dir: Path) -> tuple[list[np.ndarray], list[str], list[str], list[int]]:
    """Load and decode labeled LabelMe ROI crops using benchmark_match helpers."""
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from benchmark_match import dataset as load_labelme_dataset, read_source

    cases = [q for _, q in load_labelme_dataset(dataset_dir)]
    if len(cases) < 2:
        raise ValueError(f"Labeled dataset needs at least 2 annotated rectangles: {dataset_dir}")
    frames: dict[str, np.ndarray] = {}
    crops: list[np.ndarray] = []
    ids: list[str] = []
    labels: list[str] = []
    short_edges: list[int] = []
    for q in cases:
        src = q["source_path"]
        if src not in frames:
            raw = read_source(dataset_dir, q)
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is None or img.size == 0:
                raise ValueError(f"Cannot decode labeled dataset image: {src}")
            frames[src] = img
        frame = frames[src]
        x, y, w, h = (int(v) for v in q["roi"])
        crop = np.ascontiguousarray(frame[y : y + h, x : x + w])
        if crop.size == 0:
            raise ValueError(f"Empty ROI crop for {q['request_id']}: {q['roi']}")
        crops.append(crop)
        ids.append(str(q["request_id"]))
        labels.append(str(q["tags"][0]))
        short_edges.append(min(w, h))
    return crops, ids, labels, short_edges


def _summarize_labeled_rows(subset: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize labeled retrieval metrics over a subset of query rows."""
    pairs = sum(int(r["pairs"]) for r in subset)
    raw_hits = sum(int(r["raw_hits"]) for r in subset)
    eff_hits = sum(int(r["effective_hits"]) for r in subset)
    pos = [r for r in subset if r["pairs"] > 0]
    return {
        "queries": len(subset),
        "pairs": pairs,
        "raw_hits": raw_hits,
        "effective_hits": eff_hits,
        "raw_recall": float(raw_hits / pairs) if pairs > 0 else None,
        "effective_recall": float(eff_hits / pairs) if pairs > 0 else None,
        "hit_at_1": float(sum(1 for r in pos if r["first_rank"] == 1) / len(pos)) if pos else None,
        "mrr_at_k": float(
            sum((1.0 / r["first_rank"]) if r["first_rank"] else 0.0 for r in pos) / len(pos)
        )
        if pos
        else None,
    }


def _evaluate_labeled_roi_retrieval(
    enc: Any,
    crops: list[np.ndarray],
    ids: list[str],
    labels: list[str],
    top_k: int,
    short_edges: list[int] | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Score normalized encoder embeddings on labeled ROI crops and reject degenerate constants."""
    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from benchmark_retrieval import score as score_retrieval

    labeled_vecs = np.asarray(enc.batch(crops), dtype=np.float32)
    finite_ok = bool(labeled_vecs.ndim == 2 and len(labeled_vecs) == len(crops) and np.isfinite(labeled_vecs).all())
    norms_arr = np.linalg.norm(labeled_vecs, axis=1, keepdims=True) if finite_ok else np.zeros((0, 1), dtype=np.float32)
    non_zero_ok = bool(finite_ok and np.all(norms_arr > 1e-8))
    if non_zero_ok:
        unit_vecs = labeled_vecs / norms_arr
        sim_mat = unit_vecs @ unit_vecs.T
        offdiag = sim_mat[~np.eye(len(unit_vecs), dtype=bool)]
        embedding_sim_std = float(np.std(offdiag)) if offdiag.size > 0 else 0.0
    else:
        sim_mat = None
        embedding_sim_std = 0.0

    metrics: dict[str, Any] = {
        "labeled_effective_recall": None,
        "labeled_macro_recall": None,
        "labeled_hit_at_1": None,
        "labeled_mrr_at_k": None,
        "labeled_positive_pairs": None,
        "embedding_sim_std": embedding_sim_std,
        "labeled_by_label": None,
        "labeled_short_edge_lt32": None,
        "labeled_results": None,
    }
    if not non_zero_ok or sim_mat is None or embedding_sim_std <= 1e-4:
        return False, "degenerate_constant_embeddings", metrics

    eff_k = min(max(1, top_k), len(ids) - 1)
    depth = min(eff_k + 1, len(ids))
    rows: list[dict[str, Any]] = []
    for q_idx in range(len(ids)):
        ranking = np.argsort(-sim_mat[q_idx], kind="stable")[:depth].tolist()
        row = score_retrieval(ids, labels, q_idx, ranking, eff_k)
        row["short_edge_px"] = int(short_edges[q_idx]) if short_edges else None
        rows.append(row)

    by_label = {tag: _summarize_labeled_rows([r for r in rows if r["label"] == tag]) for tag in sorted(set(labels))}
    short_rows = [r for r in rows if r["short_edge_px"] is not None and r["short_edge_px"] < 32]
    metrics["labeled_by_label"] = by_label
    metrics["labeled_short_edge_lt32"] = {
        **_summarize_labeled_rows(short_rows),
        "threshold_px": 32,
        "note": "short_edge < 32px; below standard DINO validation range",
    }
    metrics["labeled_results"] = rows

    overall = _summarize_labeled_rows(rows)
    total_pairs = int(overall["pairs"])
    metrics["labeled_positive_pairs"] = total_pairs
    pos_rows = [r for r in rows if r["pairs"] > 0]
    if total_pairs > 0 and pos_rows:
        per_label_recalls = [
            float(grp["effective_recall"])
            for grp in by_label.values()
            if grp["pairs"] > 0 and grp["effective_recall"] is not None
        ]
        metrics["labeled_effective_recall"] = overall["effective_recall"]
        metrics["labeled_macro_recall"] = (
            float(sum(per_label_recalls) / len(per_label_recalls)) if per_label_recalls else None
        )
        metrics["labeled_hit_at_1"] = overall["hit_at_1"]
        metrics["labeled_mrr_at_k"] = overall["mrr_at_k"]
        return True, "labeled_roi_crop_retrieval", metrics
    return False, "no_labeled_positive_pairs", metrics


def run_features(argv: list[str]) -> int:
    parser = _common_parser("Benchmark image feature encoders (explicit name=weights list).")
    parser.add_argument("--models", required=True, help="Comma-separated model_name=weights_path entries")
    parser.add_argument("--runtime", default="tensorrt:0")
    parser.add_argument("--num-images", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument(
        "--labeled-dataset",
        type=Path,
        default=None,
        help="Optional LabelMe dataset directory for labeled ROI crop retrieval quality evaluation",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=20,
        help="Top-K used with --labeled-dataset retrieval quality evaluation",
    )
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

    if args.dataset is not None:
        frames = _load_dataset_images(args.dataset)
        data_kind = "dataset"
    else:
        rng = np.random.default_rng(42)
        frames = [rng.integers(0, 255, size=(args.image_size, args.image_size, 3), dtype=np.uint8) for _ in range(args.num_images)]
        data_kind = "synthetic_throughput_only"

    labeled_crops: list[np.ndarray] = []
    labeled_ids: list[str] = []
    labeled_tags: list[str] = []
    labeled_short_edges: list[int] = []
    if args.labeled_dataset is not None:
        labeled_crops, labeled_ids, labeled_tags, labeled_short_edges = _load_labeled_roi_crops(args.labeled_dataset)

    import inferrt as sdk

    vram_dev = _parse_device_id(args.runtime)
    req_precision = "FP16" if args.runtime.strip().lower().startswith("tensorrt") else "FP32"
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

            consistency_max_abs_diff = None
            batch_consistency_verified = False
            retrieval_quality_verified = False
            retrieval_quality_reason = (
                "unlabeled_dataset_consistency_only"
                if args.dataset is not None
                else "synthetic_throughput_only"
            )
            if args.dataset is not None:
                sample_frames = frames[: min(4, len(frames))]
                single_vecs = np.stack([np.asarray(enc(img), dtype=np.float32) for img in sample_frames], axis=0)
                batch_vecs = np.asarray(enc.batch(sample_frames), dtype=np.float32)
                consistency_max_abs_diff = float(np.max(np.abs(batch_vecs - single_vecs)))
                batch_consistency_verified = bool(
                    all_finite and np.isfinite(consistency_max_abs_diff) and consistency_max_abs_diff <= 1e-2
                )

            labeled_metrics: dict[str, Any] = {
                "labeled_effective_recall": None,
                "labeled_macro_recall": None,
                "labeled_hit_at_1": None,
                "labeled_mrr_at_k": None,
                "labeled_positive_pairs": None,
                "embedding_sim_std": None,
                "labeled_by_label": None,
                "labeled_short_edge_lt32": None,
                "labeled_results": None,
            }
            if args.labeled_dataset is not None:
                retrieval_quality_verified, retrieval_quality_reason, labeled_metrics = _evaluate_labeled_roi_retrieval(
                    enc,
                    labeled_crops,
                    labeled_ids,
                    labeled_tags,
                    args.top_k,
                    short_edges=labeled_short_edges,
                )

            stats = latency_stats(times)
            enc_desc = enc.explain() if hasattr(enc, "explain") else f"feature={enc.feature} dim={dim} runtime={args.runtime}"
            dev_str, req_prec_str, comp_prec_str, workspace_bytes = _summary_resource_overrides(
                enc, args.runtime, req_precision
            )
            results[name] = {
                **stats,
                "load_ms": load_ms,
                "dim": dim,
                "all_finite": all_finite,
                "mean_l2_norm": float(np.mean(norms)),
                "throughput_img_s": float(1000.0 / stats["mean_ms"]) if stats["mean_ms"] > 0 else 0.0,
                "data_kind": data_kind,
                "batch_consistency_verified": batch_consistency_verified,
                "retrieval_quality_verified": retrieval_quality_verified,
                "retrieval_quality_reason": retrieval_quality_reason,
                **labeled_metrics,
                "consistency_max_abs_diff": consistency_max_abs_diff,
                "plan": enc_desc,
                **_resource_fields(
                    dev_str,
                    req_prec_str,
                    comp_prec_str,
                    "host_e2e",
                    vram_device_id=_parse_device_id(dev_str),
                    workspace_bytes=workspace_bytes,
                ),
            }
        except Exception as exc:
            failures[name] = str(exc)

    cols = [
        "method",
        "load_ms",
        "dim",
        "all_finite",
        "data_kind",
        "batch_consistency_verified",
        "retrieval_quality_verified",
        "retrieval_quality_reason",
        "labeled_effective_recall",
        "labeled_macro_recall",
        "labeled_hit_at_1",
        "labeled_mrr_at_k",
        "labeled_positive_pairs",
        "embedding_sim_std",
        "consistency_max_abs_diff",
        "mean_l2_norm",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "throughput_img_s",
        "device",
        "requested_precision",
        "compute_precision",
        "workspace_bytes",
        "pinned_memory_mb",
        "timing_boundary",
    ]
    return write_report(args.output, "features", [n for n, _ in specs], results, failures, cols)


# ---------------------------------------------------------------------------
# 3. metrology: Caliper / CircleGauge / LineGauge / WidthGauge / Fitting
# ---------------------------------------------------------------------------
def run_metrology(argv: list[str]) -> int:
    allowed = (
        "circle-gauge",
        "circle-gauge-all",
        "circle-gauge-first-negative",
        "arc-gauge",
        "line-gauge",
        "width-gauge",
        "distance-gauge",
        "fit-line",
        "fit-circle",
    )
    parser = _common_parser(
        "Benchmark geometric metrology gauges and robust fitting.",
        "circle-gauge,line-gauge,width-gauge,fit-line,fit-circle",
    )
    args = parser.parse_args(argv)
    configure_build_dir(args.inferrt_build_dir)
    methods = _parse_methods(args.methods, allowed)

    import inferrt as sdk

    rng = np.random.default_rng(7)
    bore_img = np.full((160, 180), 190, dtype=np.uint8)
    cv2.circle(bore_img, (90, 80), 28, 25, -1)
    ring_img = np.full((160, 180), 20, dtype=np.uint8)
    cv2.circle(ring_img, (90, 80), 36, 210, -1)
    cv2.circle(ring_img, (90, 80), 22, 20, -1)
    line_img = np.full((120, 160), 20, dtype=np.uint8)
    line_img[40:64, :] = 180

    angles = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    circle_pts = np.stack([50.0 + 25.0 * np.cos(angles), 60.0 + 25.0 * np.sin(angles)], axis=1)
    circle_pts += rng.normal(0.0, 0.05, size=circle_pts.shape)
    xs = np.linspace(0.0, 100.0, 256)
    line_pts = np.stack([xs, 12.0 + 0.35 * xs], axis=1) + rng.normal(0.0, 0.05, size=(256, 2))

    radial_specs = {
        "circle-gauge": lambda: (sdk.CircleGauge(center=(90, 80), radius=28, edge="first_positive"), bore_img, 28.0),
        "circle-gauge-all": lambda: (sdk.CircleGauge(center=(90, 80), radius=28, edge="all"), bore_img, 28.0),
        "circle-gauge-first-negative": lambda: (
            sdk.CircleGauge(center=(90, 80), radius=29, edge="first_negative", half_length=14),
            ring_img,
            36.0,
        ),
        "arc-gauge": lambda: (
            sdk.ArcGauge(center=(90, 80), radius=28, start_angle=0.0, end_angle=float(np.pi), edge="first_positive"),
            bore_img,
            28.0,
        ),
    }

    def _make_distance_gauge():
        first_line = sdk.LineGauge((20, 40), (140, 40), edge="first_positive", half_length=12, threshold=18)
        second_line = sdk.LineGauge((20, 64), (140, 64), edge="first_negative", half_length=12, threshold=18)
        return sdk.DistanceGauge(first_line, second_line)

    linear_specs = {
        "line-gauge": lambda: (
            sdk.LineGauge((20, 40), (140, 40), edge="first_positive", half_length=12, threshold=18),
            lambda r: abs(float(r.start[1]) - 39.5) if (r.valid and r.start is not None) else None,
        ),
        "width-gauge": lambda: (
            sdk.WidthGauge((20, 52), (140, 52), bright=True, half_length=20),
            lambda r: abs(float(r.value) - 24.0) if r.valid else None,
        ),
        "distance-gauge": lambda: (
            _make_distance_gauge(),
            lambda r: abs(float(r.value) - 24.0) if r.valid else None,
        ),
    }

    results: dict[str, Any] = {}
    failures: dict[str, str] = {}
    for method in methods:
        try:
            times: list[float] = []
            oob = low_contrast = subpixel_fail = 0
            cov_vals: list[float] = []
            errs: list[float] = []
            misses = 0

            if method in radial_specs:
                gauge, img, ref_radius = radial_specs[method]()
                for _ in range(args.warmup):
                    gauge.measure(img)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    r = gauge.measure(img)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    oob += int(r.out_of_bounds_count)
                    low_contrast += int(r.low_contrast_count)
                    subpixel_fail += int(r.subpixel_failed_count)
                    if r.valid:
                        errs.append(abs(float(r.radius) - ref_radius))
                        cov_vals.append(float(r.angular_coverage_deg or 0.0))
                    else:
                        misses += 1
            elif method in linear_specs:
                gauge, err_fn = linear_specs[method]()
                for _ in range(args.warmup):
                    gauge.measure(line_img)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    r = gauge.measure(line_img)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    oob += int(r.out_of_bounds_count)
                    low_contrast += int(r.low_contrast_count)
                    subpixel_fail += int(r.subpixel_failed_count)
                    err = err_fn(r)
                    if err is not None:
                        errs.append(err)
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
                **_resource_fields("cpu", "FP64", "FP64", "host_e2e"),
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
    allowed = (
        "opencv-resize",
        "opencv-cvtcolor",
        "opencv-integral",
        "inferrt-integral",
        "opencv-adaptive-threshold",
        "inferrt-adaptive-threshold",
        "cuda-ops-cpp",
    )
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
                if not benches:
                    raise RuntimeError("No benchmarks returned by inferrt_benchmark_cuda_ops")
                unit_scale = {"ns": 1e-6, "us": 1e-3, "ms": 1.0, "s": 1000.0}
                for bench in benches:
                    if "real_time" not in bench or "name" not in bench:
                        continue
                    real_ms = float(bench["real_time"]) * unit_scale.get(bench.get("time_unit", "ns"), 1e-6)
                    steady_val = int(bench["steady_allocations"]) if "steady_allocations" in bench else None
                    entry_name = f"cuda-ops-cpp::{bench['name']}"
                    results[entry_name] = {
                        "p50_ms": real_ms,
                        "p95_ms": None,
                        "p99_ms": None,
                        "mean_ms": real_ms,
                        "max_abs_error": None,
                        "accuracy_verified": False,
                        "throughput_mpix_s": None,
                        "bandwidth_gb_s": None,
                        **_resource_fields(
                            "cuda:0",
                            "U8/FP32",
                            "unverified",
                            "cpp_google_benchmark",
                            steady_allocations=steady_val,
                            vram_device_id=0,
                            subprocess_scope=True,
                        ),
                    }
                continue

            times: list[float] = []
            max_err: float | None = None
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
            elif method == "inferrt-integral":
                import inferrt as sdk

                ref = cv2.integral(gray, sdepth=cv2.CV_64F)
                got_check = sdk.integral(gray, copy=False)
                max_err = float(np.max(np.abs(got_check - ref)))
                for _ in range(args.warmup):
                    _ = sdk.integral(gray, copy=False)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    _ = sdk.integral(gray, copy=False)
                    times.append((time.perf_counter() - t0) * 1000.0)
            elif method == "opencv-adaptive-threshold":
                for _ in range(args.warmup):
                    cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 0.0)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 0.0)
                    times.append((time.perf_counter() - t0) * 1000.0)
            else:
                import inferrt as sdk

                ref = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 0.0)
                got_check = sdk.adaptive_threshold(gray, block_size=15, offset=0.0, copy=False)
                max_err = float(np.max(np.abs(got_check.astype(np.int16) - ref.astype(np.int16))))
                for _ in range(args.warmup):
                    _ = sdk.adaptive_threshold(gray, block_size=15, offset=0.0, copy=False)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    _ = sdk.adaptive_threshold(gray, block_size=15, offset=0.0, copy=False)
                    times.append((time.perf_counter() - t0) * 1000.0)

            stats = latency_stats(times)
            bytes_map = {
                "opencv-resize": bgr.nbytes + 640 * 640 * 3,
                "opencv-cvtcolor": bgr.nbytes * 2,
                "opencv-integral": gray.nbytes + (args.height + 1) * (args.width + 1) * 8,
                "inferrt-integral": gray.nbytes + (args.height + 1) * (args.width + 1) * 8,
                "opencv-adaptive-threshold": gray.nbytes * 2,
                "inferrt-adaptive-threshold": gray.nbytes * 2,
            }
            bytes_touched = bytes_map[method]
            bandwidth_gb_s = float(bytes_touched / (stats["mean_ms"] * 1e6)) if stats["mean_ms"] > 0 else 0.0
            compute_precision = "FP64" if method in ("opencv-integral", "inferrt-integral") else "U8"
            results[method] = {
                **stats,
                "max_abs_error": max_err,
                "accuracy_verified": method in ("inferrt-integral", "inferrt-adaptive-threshold"),
                "throughput_mpix_s": float(megapixels * 1000.0 / stats["mean_ms"]) if stats["mean_ms"] > 0 else 0.0,
                "bandwidth_gb_s": bandwidth_gb_s,
                **_resource_fields("cpu", "U8", compute_precision, "host_e2e"),
            }
        except Exception as exc:
            failures[method] = str(exc)

    cols = [
        "method",
        "max_abs_error",
        "accuracy_verified",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "throughput_mpix_s",
        "bandwidth_gb_s",
        "steady_allocations",
        "device",
        "requested_precision",
        "compute_precision",
        "timing_boundary",
    ]
    return write_report(args.output, "image", methods, results, failures, cols)


# ---------------------------------------------------------------------------
# 5. runtime: direct vs sync batch vs async stream
# ---------------------------------------------------------------------------
def _compare_outputs(
    task: str,
    ref: Any,
    cur: Any,
    atol: float = 5e-3,
    rtol: float = 1e-3,
    box_atol: float = 1.0,
) -> tuple[bool, float | None, str | None]:
    if task == "encoder":
        a = np.asarray(ref, dtype=np.float32)
        b = np.asarray(cur, dtype=np.float32)
        if a.shape != b.shape:
            return False, None, f"shape mismatch: ref={a.shape}, cur={b.shape}"
        if a.size == 0:
            return False, None, "empty encoder output"
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            return False, None, "non-finite encoder output"
        diff = float(np.max(np.abs(a - b)))
        ok = bool(np.allclose(a, b, atol=atol, rtol=rtol))
        return ok, diff, None if ok else f"encoder drift: max_abs_diff={diff:.6g}"

    if task == "classifier":
        ref_list = list(ref)
        cur_list = list(cur)
        if len(ref_list) != len(cur_list):
            return False, None, f"count mismatch: ref={len(ref_list)}, cur={len(cur_list)}"
        if not ref_list:
            return True, 0.0, None
        ref_ids = [int(x.class_id) for x in ref_list]
        cur_ids = [int(x.class_id) for x in cur_list]
        if ref_ids != cur_ids:
            return False, None, f"class_id mismatch: ref={ref_ids}, cur={cur_ids}"
        ref_logits = np.asarray([float(x.logit) for x in ref_list], dtype=np.float64)
        cur_logits = np.asarray([float(x.logit) for x in cur_list], dtype=np.float64)
        ref_scores = np.asarray([float(x.score) for x in ref_list], dtype=np.float64)
        cur_scores = np.asarray([float(x.score) for x in cur_list], dtype=np.float64)
        if not (
            np.isfinite(ref_logits).all()
            and np.isfinite(cur_logits).all()
            and np.isfinite(ref_scores).all()
            and np.isfinite(cur_scores).all()
        ):
            return False, None, "non-finite classifier output"
        max_diff = float(max(np.max(np.abs(ref_logits - cur_logits)), np.max(np.abs(ref_scores - cur_scores))))
        ok = bool(
            np.allclose(cur_logits, ref_logits, atol=atol, rtol=rtol)
            and np.allclose(cur_scores, ref_scores, atol=atol, rtol=rtol)
        )
        return ok, max_diff, None if ok else f"classifier drift: max_abs_diff={max_diff:.6g}"

    ref_list = list(ref)
    cur_list = list(cur)
    if not ref_list and not cur_list:
        return True, 0.0, None
    if len(ref_list) != len(cur_list):
        return False, None, f"count mismatch: ref={len(ref_list)}, cur={len(cur_list)}"
    sort_key = lambda d: (int(d.class_id), -float(d.score), tuple(float(v) for v in d.box))
    ref_sorted = sorted(ref_list, key=sort_key)
    cur_sorted = sorted(cur_list, key=sort_key)
    ref_ids = [int(d.class_id) for d in ref_sorted]
    cur_ids = [int(d.class_id) for d in cur_sorted]
    if ref_ids != cur_ids:
        return False, None, f"class_id mismatch: ref={ref_ids}, cur={cur_ids}"
    ref_scores = np.asarray([float(d.score) for d in ref_sorted], dtype=np.float64)
    cur_scores = np.asarray([float(d.score) for d in cur_sorted], dtype=np.float64)
    ref_boxes = np.asarray([tuple(float(v) for v in d.box) for d in ref_sorted], dtype=np.float64)
    cur_boxes = np.asarray([tuple(float(v) for v in d.box) for d in cur_sorted], dtype=np.float64)
    if not (
        np.isfinite(ref_scores).all()
        and np.isfinite(cur_scores).all()
        and np.isfinite(ref_boxes).all()
        and np.isfinite(cur_boxes).all()
    ):
        return False, None, "non-finite detector output"
    max_score_diff = float(np.max(np.abs(ref_scores - cur_scores)))
    max_box_diff = float(np.max(np.abs(ref_boxes - cur_boxes)))
    score_ok = bool(np.allclose(cur_scores, ref_scores, atol=atol, rtol=rtol))
    box_ok = bool(np.allclose(cur_boxes, ref_boxes, atol=box_atol, rtol=rtol))
    ok = score_ok and box_ok
    max_diff = max(max_score_diff, max_box_diff)
    if ok:
        return True, max_diff, None
    return False, max_diff, f"detector drift: max_score_diff={max_score_diff:.6g}, max_box_diff={max_box_diff:.6g}"


def _parse_engine_cpp_metrics(stdout: str) -> tuple[float, float, float, float]:
    pattern = re.compile(
        r"p50=([\d.]+)\s*ms,\s*p95=([\d.]+)\s*ms,\s*p99=([\d.]+)\s*ms,\s*(?:wall_)?throughput=([\d.]+)\s*images/s"
    )
    matches = pattern.findall(stdout)
    if not matches:
        raise RuntimeError("Could not parse latency/throughput from inferrt_benchmark_engine stdout")
    p50, p95, p99, throughput = matches[-1]
    return float(p50), float(p95), float(p99), float(throughput)


def _int_metric(metrics: Any, field: str) -> int | None:
    val = getattr(metrics, field, None)
    return int(val) if isinstance(val, int) and not isinstance(val, bool) else None


def _sample_quiescent_stream_metrics(stream: Any, timeout_s: float = 2.0) -> Any:
    """Wait briefly until in-flight batches finish updating cumulative metrics."""
    metrics = stream.metrics()
    deadline = time.perf_counter() + timeout_s
    while True:
        inflight = getattr(metrics, "inflight_batches", 0)
        if not isinstance(inflight, int) or isinstance(inflight, bool) or inflight <= 0:
            return metrics
        if time.perf_counter() >= deadline:
            return metrics
        time.sleep(0.001)
        metrics = stream.metrics()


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
    vram_dev = _parse_device_id(args.runtime)
    req_precision = (
        "FP16"
        if args.task == "encoder" and args.runtime.strip().lower().startswith("tensorrt")
        else "default"
    )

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
    if any(m in ("direct", "batch", "stream") for m in methods):
        try:
            ref_obj, _ = _load_task()
            _ = ref_obj(frame)
            ref_output = ref_obj(frame)
            del ref_obj
        except Exception as exc:
            for method in methods:
                if method in ("direct", "batch", "stream"):
                    failures[method] = str(exc)
            methods = [m for m in methods if m not in ("direct", "batch", "stream")]

    for method in methods:
        try:
            if method == "engine-cpp":
                if bin_dir is None:
                    raise FileNotFoundError("--inferrt-build-dir required for engine-cpp")
                exe = bin_dir / ("inferrt_benchmark_engine.exe" if sys.platform == "win32" else "inferrt_benchmark_engine")
                if not exe.is_file():
                    raise FileNotFoundError(f"Missing {exe}")
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_image = Path(tmp_dir) / "input.png"
                    if not cv2.imwrite(str(tmp_image), frame):
                        raise RuntimeError(f"Failed to write temporary image {tmp_image}")
                    p = subprocess.run(
                        [
                            str(exe),
                            "--example", args.model,
                            "--engine", str(args.weights),
                            "--image", str(tmp_image),
                            "--warmup", str(args.warmup),
                            "--repeat", str(args.repeats),
                        ],
                        capture_output=True, text=True, timeout=60, check=True,
                    )
                p50_ms, p95_ms, p99_ms, throughput_img_s = _parse_engine_cpp_metrics(p.stdout)
                results[method] = {
                    "load_ms": None,
                    "parity_status": "not_verified",
                    "parity_ok": None,
                    "parity_reason": "cpp_engine_cli does not export comparable outputs",
                    "max_abs_diff": None,
                    "p50_ms": p50_ms,
                    "p95_ms": p95_ms,
                    "p99_ms": p99_ms,
                    "mean_ms": None,
                    "throughput_img_s": throughput_img_s,
                    "raw_stdout_lines": len(p.stdout.splitlines()),
                    **_resource_fields(
                        args.runtime,
                        req_precision,
                        "unverified",
                        "cpp_engine_cli",
                        vram_device_id=vram_dev,
                        subprocess_scope=True,
                    ),
                }
                continue

            task_obj, load_ms = _load_task()
            pinned_memory_mb: float | None = None
            device_arena_mb: float | None = None
            d2h_bytes: int | None = None
            materialized_bytes: int | None = None
            times: list[float] = []
            parity_ok = True
            parity_reason: str | None = None
            max_abs_diff: float | None = 0.0
            has_uncomparable = False
            items_per_iter = 1 if method == "direct" else args.batch_size

            def _record_compare(sample_out: Any) -> None:
                nonlocal parity_ok, parity_reason, max_abs_diff, has_uncomparable
                ok, diff, reason = _compare_outputs(args.task, ref_output, sample_out)
                if diff is None:
                    has_uncomparable = True
                elif max_abs_diff is not None:
                    max_abs_diff = max(max_abs_diff, diff)
                if not ok:
                    parity_ok = False
                    if parity_reason is None:
                        parity_reason = reason

            if method == "direct":
                for _ in range(args.warmup):
                    _ = task_obj(frame)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    cur = task_obj(frame)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    _record_compare(cur)
            elif method == "batch":
                for _ in range(args.warmup):
                    _ = task_obj.batch(frames)
                for _ in range(args.repeats):
                    t0 = time.perf_counter()
                    batch_res = task_obj.batch(frames)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    if len(batch_res) != len(frames):
                        parity_ok = False
                        has_uncomparable = True
                        if parity_reason is None:
                            parity_reason = f"batch size mismatch: expected={len(frames)}, got={len(batch_res)}"
                    else:
                        for sample_out in batch_res:
                            _record_compare(sample_out)
            else:
                with task_obj.stream(max_inflight=args.max_inflight, batch_size=args.batch_size, batch_wait_ms=1) as stream:
                    for _ in range(args.warmup):
                        reqs = [stream.submit(frame) for _ in range(args.batch_size)]
                        _ = [r.result() for r in reqs]

                    before_d2h: int | None = None
                    before_mat: int | None = None
                    if hasattr(stream, "metrics"):
                        before_m = _sample_quiescent_stream_metrics(stream)
                        before_d2h = _int_metric(before_m, "d2h_bytes")
                        before_mat = _int_metric(before_m, "materialized_bytes")

                    for _ in range(args.repeats):
                        t0 = time.perf_counter()
                        reqs = [stream.submit(frame) for _ in range(args.batch_size)]
                        outs = [r.result() for r in reqs]
                        times.append((time.perf_counter() - t0) * 1000.0)
                        if len(outs) != len(frames):
                            parity_ok = False
                            has_uncomparable = True
                            if parity_reason is None:
                                parity_reason = f"stream batch mismatch: expected={len(frames)}, got={len(outs)}"
                        else:
                            for sample_out in outs:
                                _record_compare(sample_out)

                    if hasattr(stream, "metrics"):
                        after_m = _sample_quiescent_stream_metrics(stream)
                        pinned_cap = _int_metric(after_m, "pinned_memory_capacity_bytes")
                        if pinned_cap is not None:
                            pinned_memory_mb = float(pinned_cap) / (1024.0 * 1024.0)
                        arena_cap = _int_metric(after_m, "device_arena_bytes")
                        if arena_cap is not None:
                            device_arena_mb = float(arena_cap) / (1024.0 * 1024.0)
                        after_d2h = _int_metric(after_m, "d2h_bytes")
                        if after_d2h is not None:
                            d2h_bytes = max(0, after_d2h - (before_d2h or 0))
                        after_mat = _int_metric(after_m, "materialized_bytes")
                        if after_mat is not None:
                            materialized_bytes = max(0, after_mat - (before_mat or 0))

            stats = latency_stats(times)
            parity_status: Literal["passed", "failed", "not_verified"] = "passed" if parity_ok else "failed"
            dev_str, req_prec_str, comp_prec_str, workspace_bytes = _summary_resource_overrides(
                task_obj, args.runtime, req_precision
            )
            results[method] = {
                **stats,
                "load_ms": load_ms,
                "parity_status": parity_status,
                "parity_ok": parity_ok,
                "parity_reason": parity_reason,
                "max_abs_diff": None if has_uncomparable else max_abs_diff,
                "throughput_img_s": float(items_per_iter * 1000.0 / stats["mean_ms"]) if stats["mean_ms"] > 0 else 0.0,
                "device_arena_mb": device_arena_mb,
                "d2h_bytes": d2h_bytes,
                "materialized_bytes": materialized_bytes,
                **_resource_fields(
                    dev_str,
                    req_prec_str,
                    comp_prec_str,
                    "host_e2e",
                    pinned_memory_mb=pinned_memory_mb,
                    vram_device_id=_parse_device_id(dev_str),
                    workspace_bytes=workspace_bytes,
                ),
            }
        except Exception as exc:
            failures[method] = str(exc)

    cols = [
        "method",
        "load_ms",
        "parity_status",
        "parity_ok",
        "max_abs_diff",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "throughput_img_s",
        "device",
        "requested_precision",
        "compute_precision",
        "workspace_bytes",
        "pinned_memory_mb",
        "device_arena_mb",
        "d2h_bytes",
        "materialized_bytes",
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
            is_cuda = "cuda" in method
            results[method] = {
                **stats,
                "parity_ok": parity,
                "residual_or_diff": residual,
                **_resource_fields(
                    "cuda:0" if is_cuda else "cpu",
                    precision,
                    precision,
                    "device_dlpack" if is_cuda else "host_e2e",
                    steady_allocations=steady_allocs,
                    vram_device_id=0 if is_cuda else None,
                ),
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
