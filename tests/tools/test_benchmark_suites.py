"""Tests for the 8-group inferrt-benchmark CLI and suite report contracts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _tool_path() -> Path:
    return Path(__file__).resolve().parents[2] / "tools" / "inferrt-benchmark"


def _resolve_build_dir(pytestconfig) -> Path:
    try:
        opt = pytestconfig.getoption("--inferrt-build-dir")
    except ValueError:
        opt = ""
    raw = opt or os.environ.get("INFERRT_BUILD_DIR", "")
    if raw:
        return Path(raw).resolve()
    return (Path(__file__).resolve().parents[2] / "build" / "full").resolve()


def test_inferrt_benchmark_lists_all_eight_groups() -> None:
    proc = subprocess.run(
        [sys.executable, str(_tool_path()), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for group in ("match", "retrieval", "index", "features", "metrology", "image", "runtime", "ops"):
        assert group in proc.stdout


@pytest.mark.parametrize(
    ("group", "extra_args", "expected_methods"),
    [
        ("index", ["--methods", "exact-numpy", "--num-vectors", "128", "--num-queries", "8", "--repeats", "3", "--warmup", "1"], ["exact-numpy"]),
        ("image", ["--methods", "opencv-resize,opencv-cvtcolor", "--width", "128", "--height", "96", "--repeats", "3", "--warmup", "1"], ["opencv-resize", "opencv-cvtcolor"]),
        ("metrology", ["--methods", "circle-gauge,line-gauge,width-gauge,fit-line,fit-circle", "--repeats", "3", "--warmup", "1"], ["circle-gauge", "line-gauge", "width-gauge", "fit-line", "fit-circle"]),
        ("ops", ["--methods", "dbscan-brute,dbscan-kdtree,bezier,bspline,nms-cpu,roi-align-cpu", "--num-samples", "60", "--num-boxes", "64", "--repeats", "3", "--warmup", "1"], ["dbscan-brute", "dbscan-kdtree", "bezier", "bspline", "nms-cpu", "roi-align-cpu"]),
    ],
)
def test_benchmark_suites_emit_json_csv_markdown_without_recommendations(
    tmp_path: Path, pytestconfig, group: str, extra_args: list[str], expected_methods: list[str]
) -> None:
    build_dir = _resolve_build_dir(pytestconfig)
    if group in ("metrology", "ops") and not (build_dir / "bin").is_dir():
        pytest.skip(f"Built InferRT modules not found in {build_dir / 'bin'}")
    cmd = [
        sys.executable,
        str(_tool_path()),
        group,
        "--output",
        str(tmp_path),
        "--inferrt-build-dir",
        str(build_dir),
        *extra_args,
    ]
    subprocess.run(cmd, check=True)

    json_path = tmp_path / f"{group}.json"
    csv_path = tmp_path / f"{group}.csv"
    md_path = tmp_path / f"{group}.md"
    assert json_path.is_file() and csv_path.is_file() and md_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["group"] == group
    assert payload["failures"] == {}
    assert "platform" in payload and "numpy" in payload and "opencv" in payload
    assert "composite_score" not in payload and "recommended" not in payload
    for method in expected_methods:
        entry = payload["methods"][method]
        assert "p50_ms" in entry and "p95_ms" in entry and "p99_ms" in entry
        assert "timing_boundary" in entry
        assert "requested_precision" in entry and "compute_precision" in entry
        if "parity_ok" in entry:
            assert entry["parity_ok"] is True


def test_benchmark_suite_rejects_unknown_method(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(_tool_path()), "ops", "--methods", "unknown-algo", "--output", str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
