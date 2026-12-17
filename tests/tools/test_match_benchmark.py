import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest


def test_region_counts_attribute_each_lost_match_once(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'tools'))
    from benchmark_match import region_counts

    targets = [dict(source_path='parts.png', bbox=[x, 0, x+10, 10]) for x in range(0, 100, 20)]
    candidates = [dict(targets[i], rank=rank, score=score)
                  for i, rank, score in [(0, 1, .9), (1, 0, .8), (2, 2, .5), (3, 3, .4)]]
    assert region_counts(candidates, targets, k=1, min_score=.5) == {
        'no_candidate': 1, 'suppressed': 1, 'below_score': 1, 'beyond_k': 1, 'returned': 1
    }


def test_independent_rankings_do_not_backfill_raw_top_k(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'tools'))
    from evaluate_region_search import evaluate

    source = dict(source_path='a.png', bbox=[0, 0, 10, 10])
    target = dict(source_path='a.png', bbox=[20, 0, 30, 10])
    annotations = dict(queries=[dict(request_id='a', targets=[target], exclude_roi=source)])
    response = dict(request_id='a', status='completed', results=[source], effective_results=[target])
    row = evaluate(annotations, [response], k=1)['queries'][0]
    assert row['recall_at_k'] == 0
    assert row['effective_recall_at_k'] == 1
    wrong = dict(source_path='a.png', bbox=[40, 0, 50, 10])
    response.update(effective_results=[wrong, target])
    metrics = evaluate(annotations, [response], k=2)['overall']
    assert metrics['effective_hit_at_1'] == 0
    assert metrics['effective_hit_at_k'] == 1
    response.update(results=[source, target], effective_results=[])
    assert evaluate(annotations, [response], k=1)['queries'][0]['effective_recall_at_k'] == 0


def test_partial_labels_keep_unjudged_hits_and_empty_queries_out_of_negatives(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'tools'))
    from evaluate_region_search import evaluate

    known, adjacent = [dict(image_id=1, bbox=[x, 0, x + 10, 10]) for x in (0, 10)]
    queries = [dict(request_id='part', targets=[known], tags=['a']), dict(request_id='blank', targets=[])]
    rows = [dict(request_id='part', status='completed', effective_results=[adjacent, known, known, adjacent]),
            dict(request_id='blank', status='completed', results=[adjacent], decision='matches')]
    report = evaluate(dict(queries=queries), rows, k=3)
    assert report['overall']['negative_queries'] == report['overall']['decidable_negative_queries'] == 0
    assert report['overall']['unjudged_queries'] == 1
    assert report['queries'][0]['effective_unjudged_ranks'] == [1]
    assert report['by_tag']['a']['effective_unjudged_top1_count'] == 1
    assert report['overall']['effective_hit_at_1'] == 0
    assert report['overall']['negative_false_match_rate'] is None
    full = evaluate(dict(queries=queries, exhaustive_labels=True), rows, k=3)
    assert full['queries'][0]['effective_unjudged_ranks'] == []
    assert full['overall']['negative_queries'] == full['overall']['decidable_negative_queries'] == 1
    assert full['overall']['negative_false_match_rate'] == 1
    assert full['overall']['unjudged_queries'] == 0
    with pytest.raises(ValueError, match='exhaustive_labels'):
        evaluate(dict(queries=queries, exhaustive_labels='false'), rows)


def test_deeper_results_keep_top_k_fixed_and_count_distinct_additional_targets(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'tools'))
    from evaluate_region_search import evaluate

    own, a, b = [dict(image_id=1, bbox=[x, 0, x + 10, 10]) for x in (0, 20, 40)]
    queries = [dict(request_id='q', targets=[a, b], exclude_roi=own, tags=['part'])]
    row = dict(request_id='q', status='completed', results=[own, a, b], effective_results=[a, a, b])
    report = evaluate(dict(queries=queries), [row], k=1)
    assert report['queries'][0]['effective_beyond_k'] == 1
    assert report['overall']['effective_recall_at_k'] == .5
    assert report['overall']['recall_at_k'] == 0
    assert report['by_tag']['part']['effective_beyond_k'] == 1
    row['effective_results'] = []
    assert evaluate(dict(queries=queries), [row], k=1)['overall']['effective_beyond_k'] == 0


def test_effective_localization_uses_unique_pairs_and_separate_clocks(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'tools'))
    from evaluate_region_search import evaluate

    target = dict(image_id=7, bbox=[0, 0, 20, 20])
    prediction = dict(image_id=7, bbox=[3, 4, 23, 24])
    queries = [dict(request_id='one', targets=[target, target], tags=['part']),
               dict(request_id='missing', targets=[target], tags=['absent'])]
    response = dict(request_id='one', status='completed', results=[], effective_results=[prediction],
                    raw_timings=dict(wall_ms=12), timings=dict(wall_ms=8))
    report = evaluate(dict(queries=queries), [response])
    overall = report['overall']
    assert overall['effective_matched_pairs'] == 1
    assert overall['effective_center_error_p50_px'] == 5
    assert overall['effective_mean_iou'] == 272 / 528
    assert overall['raw_wall_p50_ms'] == 12 and overall['wall_p50_ms'] == 8
    assert report['by_tag']['absent']['effective_mean_iou'] is None
    assert report['by_tag']['absent']['effective_center_error_p50_px'] is None
    assert report['by_tag']['absent']['raw_wall_p50_ms'] is None


def test_dino_rejects_changed_gallery_before_launch(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'tools'))
    from benchmark_match import dataset, dino

    (tmp_path / 'images').mkdir()
    (tmp_path / 'annotations').mkdir()
    image = tmp_path / 'images/part.png'
    cv2.imwrite(str(image), np.zeros((32, 32), np.uint8))
    shape = dict(label='a', shape_type='rectangle', points=[[0, 0], [12, 12]])
    (tmp_path / 'annotations/part.json').write_text(json.dumps(dict(imagePath=image.name, shapes=[shape])))
    cases = list(dataset(tmp_path))
    cv2.imwrite(str(image), np.ones((32, 32), np.uint8))
    args = SimpleNamespace(dataset=tmp_path, weights=tmp_path / 'missing.wts')
    with pytest.raises(ValueError, match='part.png.*changed'):
        dino(cases, args)


def test_repeat_targets_and_unlabeled_images(tmp_path):
    images = tmp_path / 'images'
    labels = tmp_path / 'annotations'
    images.mkdir()
    labels.mkdir()
    frame = np.zeros((72, 150), np.uint8)
    for x in (5, 85):
        cv2.circle(frame, (x + 23, 32), 11, 222, -1)
    for name in ('part', 'duplicate', 'empty'):
        cv2.imwrite(str(images / f'{name}.png'), frame if name != 'empty' else 255 - frame)
        shapes = [{'label': 'a', 'shape_type': 'rectangle', 'points': [[x, 8], [x + 48, 56]]}
                  for x in (5, 85)] if name != 'empty' else []
        (labels / f'{name}.json').write_text(json.dumps({'imagePath': f'{name}.png', 'shapes': shapes}))

    tool = Path(__file__).resolve().parents[2] / 'tools' / 'benchmark_match.py'
    subprocess.run([sys.executable, str(tool), '--dataset', str(tmp_path), '--methods', 'opencv',
                    '--output', str(tmp_path), '--top-k', '1'], check=True)
    report = json.loads((tmp_path / 'match.json').read_text(encoding='utf8'))
    result = report['methods']['opencv']
    assert result['overall']['positive_pairs'] == 2
    assert result['overall']['effective_recall_at_k'] == 1
    assert result['overall']['micro_precision_at_returned_k'] is None
    with (tmp_path / 'match.csv').open(encoding='utf-8-sig') as stream:
        overall, label = csv.DictReader(stream)
    assert float(overall['macro_recall']) == 1
    assert label['macro_recall'] == ''
    assert overall['effective_unjudged_top1_count'] == '0'
    assert overall['unjudged_queries'] == '0'
    assert float(label['effective_hit_at_1']) == 1
    assert result['short_edge_lt32']['queries'] == 0
    assert result['short_edge_lt32']['positive_pairs'] == 0
    assert result['short_edge_lt32']['threshold_px'] == 32
    assert 'below standard DINO validation range' in result['short_edge_lt32']['note']
    assert (tmp_path / 'match.md').is_file()


def test_retrieval_ids_do_not_credit_self_or_duplicate_matches(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    from benchmark_retrieval import score
    ids = ["a", "b", "c", "d"]
    labels = ["x", "x", "y", "x"]
    row = score(ids, labels, 0, [0, 2, 1, 3], 2)
    assert row["raw_hits"] == 0 and row["effective_hits"] == 1
    assert row["first_rank"] == 2 and row["pairs"] == 2
    assert row["raw_first_rank"] is None
    assert row["effective_ranking"] == ["c", "b"]
    with pytest.raises(ValueError):
        score(ids, labels, 0, [0, 1, 1], 2)


def test_retrieval_measure_reads_execution_summary_without_unknown(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    import benchmark_retrieval

    load_calls = []

    class FakeRoiEncoder:
        execution_summary = {
            "device": "cuda:0",
            "requested_precision": "FP32",
            "verified_precision": "FP32",
            "workspace_bytes": 123456,
        }

        @staticmethod
        def load(*args, **kwargs):
            load_calls.append((args, kwargs))
            return FakeRoiEncoder()

        def explain(self):
            return "dinov3_vits16 / tensorrt:0"

        def __call__(self, frame, boxes):
            return np.repeat(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), len(boxes), axis=0)

    class FakeHit:
        def __init__(self, roi_id: int) -> None:
            self.roi_id = roi_id

    class FakePatchGallery:
        def __init__(self, weights, mode) -> None:
            self.mode = mode
            self.ids: list[int] = []

        def add(self, frame, boxes, ids) -> None:
            self.ids.extend(ids)

        def encode(self, frame, boxes):
            return np.ones((len(boxes), 4), dtype=np.float32)

        def search(self, query, top_k: int):
            return [[FakeHit(idx) for idx in self.ids[:top_k]]]

    monkeypatch.setitem(
        sys.modules,
        "inferrt",
        type("FakeSdk", (), {"__file__": __file__, "RoiEncoder": FakeRoiEncoder, "PatchGallery": FakePatchGallery}),
    )

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    frames = {"a.png": frame}
    cases = [
        {"request_id": "q0", "source_path": "a.png", "roi": (0, 0, 16, 16), "tags": ["part"]},
        {"request_id": "q1", "source_path": "a.png", "roi": (16, 0, 16, 16), "tags": ["part"]},
    ]
    weights = tmp_path / "dinov3.wts"
    weights.write_bytes(b"stub")

    roi_record = benchmark_retrieval.measure("roi", weights, frames, cases, 1)
    assert roi_record["device"] == "cuda:0"
    assert roi_record["requested_precision"] == "FP32"
    assert roi_record["compute_precision"] == "FP32"
    assert roi_record["workspace_bytes"] == 123456
    assert roi_record["compute_precision"] != "unknown"

    patch_record = benchmark_retrieval.measure("patch-stretch", weights, frames, cases, 1)
    assert patch_record["device"] == "cuda:0"
    assert patch_record["requested_precision"] == "FP16"
    assert patch_record["compute_precision"] == "unverified"
    assert patch_record["workspace_bytes"] is None
    assert patch_record["compute_precision"] != "unknown"

    benchmark_retrieval.measure("roi", weights, frames, cases, 1, model="dinov2_vits14")
    assert load_calls[-1][1]["model"] == "dinov2_vits14"


def test_match_cli_default_output_runs_without_output_flag(tmp_path):
    dataset_dir = tmp_path / "dataset"
    images = dataset_dir / "images"
    labels = dataset_dir / "annotations"
    images.mkdir(parents=True)
    labels.mkdir()
    frame = np.zeros((72, 150), np.uint8)
    for x in (5, 85):
        cv2.circle(frame, (x + 23, 32), 11, 222, -1)
    for name in ("part", "duplicate"):
        cv2.imwrite(str(images / f"{name}.png"), frame)
        shapes = [{"label": "a", "shape_type": "rectangle", "points": [[x, 8], [x + 48, 56]]} for x in (5, 85)]
        (labels / f"{name}.json").write_text(json.dumps({"imagePath": f"{name}.png", "shapes": shapes}), encoding="utf-8")

    tool = Path(__file__).resolve().parents[2] / "tools" / "benchmark_match.py"
    proc = subprocess.run(
        [sys.executable, str(tool), "--dataset", str(dataset_dir), "--methods", "opencv", "--top-k", "1"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "benchmark_output/match/match.json").is_file()


def test_retrieval_cli_default_output_runs_without_output_flag(tmp_path, monkeypatch):
    dataset_dir = tmp_path / "dataset"
    images = dataset_dir / "images"
    labels = dataset_dir / "annotations"
    images.mkdir(parents=True)
    labels.mkdir()
    frame = np.zeros((32, 32, 3), np.uint8)
    cv2.imwrite(str(images / "a.png"), frame)
    shapes = [
        {"label": "part", "shape_type": "rectangle", "points": [[0, 0], [16, 16]]},
        {"label": "part", "shape_type": "rectangle", "points": [[16, 0], [32, 16]]},
    ]
    (labels / "a.json").write_text(json.dumps({"imagePath": "a.png", "shapes": shapes}), encoding="utf-8")
    weights = tmp_path / "dinov3.wts"
    weights.write_bytes(b"stub")

    class FakeRoiEncoder:
        execution_summary = {
            "device": "cuda:0",
            "requested_precision": "FP16",
            "verified_precision": "unverified",
            "workspace_bytes": 1024,
        }

        @staticmethod
        def load(*args, **kwargs):
            return FakeRoiEncoder()

        def explain(self):
            return "dinov3_vits16 / tensorrt:0"

        def __call__(self, _frame, boxes):
            return np.repeat(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), len(boxes), axis=0)

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    monkeypatch.setitem(sys.modules, "inferrt", type("FakeSdk", (), {"__file__": __file__, "RoiEncoder": FakeRoiEncoder}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark_retrieval.py", "--dataset", str(dataset_dir), "--weights", str(weights), "--methods", "roi", "--top-k", "1"],
    )
    import benchmark_retrieval

    assert benchmark_retrieval.main() == 0
    assert (tmp_path / "benchmark_output/retrieval/retrieval.json").is_file()


def test_retrieval_rejects_non_default_model_for_patch_methods_and_reports_short_edge_subset(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    import benchmark_retrieval

    class FakeRoiEncoder:
        execution_summary = {
            "device": "cuda:0",
            "requested_precision": "FP32",
            "verified_precision": "FP32",
            "workspace_bytes": 4096,
        }

        @staticmethod
        def load(*args, **kwargs):
            return FakeRoiEncoder()

        def explain(self):
            return "dinov2_vits14 / tensorrt:0"

        def __call__(self, _frame, boxes):
            return np.repeat(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), len(boxes), axis=0)

    class FakeHit:
        def __init__(self, roi_id: int) -> None:
            self.roi_id = roi_id

    class FakePatchGallery:
        def __init__(self, _weights, _mode) -> None:
            self.ids: list[int] = []

        def add(self, _frame, _boxes, ids) -> None:
            self.ids.extend(ids)

        def encode(self, _frame, boxes):
            return np.ones((len(boxes), 4), dtype=np.float32)

        def search(self, _query, top_k: int):
            return [[FakeHit(idx) for idx in self.ids[:top_k]]]

    monkeypatch.setitem(
        sys.modules,
        "inferrt",
        type("FakeSdk", (), {"__file__": __file__, "RoiEncoder": FakeRoiEncoder, "PatchGallery": FakePatchGallery}),
    )

    dataset_dir = tmp_path / "dataset"
    images = dataset_dir / "images"
    labels = dataset_dir / "annotations"
    images.mkdir(parents=True)
    labels.mkdir()
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    cv2.imwrite(str(images / "a.png"), frame)
    shapes = [
        {"label": "part", "shape_type": "rectangle", "points": [[0, 0], [16, 16]]},
        {"label": "part", "shape_type": "rectangle", "points": [[16, 0], [32, 16]]},
    ]
    (labels / "a.json").write_text(json.dumps({"imagePath": "a.png", "shapes": shapes}), encoding="utf-8")
    weights = tmp_path / "dinov3.wts"
    weights.write_bytes(b"stub")

    frames = {"a.png": frame}
    cases = [
        {"request_id": "q0", "source_path": "a.png", "roi": (0, 0, 16, 16), "tags": ["part"]},
        {"request_id": "q1", "source_path": "a.png", "roi": (16, 0, 16, 16), "tags": ["part"]},
    ]

    with pytest.raises(ValueError, match="PatchGallery with fixed backbone"):
        benchmark_retrieval.measure("patch-stretch", weights, frames, cases, 1, model="dinov2_vits14")

    roi_rec = benchmark_retrieval.measure("roi", weights, frames, cases, 1, model="dinov2_vits14")
    assert roi_rec["model"] == "dinov2_vits14"
    assert roi_rec["results"][0]["short_edge_px"] == 16
    assert roi_rec["short_edge_lt32"]["threshold_px"] == 32
    assert roi_rec["short_edge_lt32"]["queries"] == 2
    assert roi_rec["short_edge_lt32"]["effective_recall"] == pytest.approx(1.0)
    assert "below standard DINO validation range" in roi_rec["short_edge_lt32"]["note"]

    patch_rec = benchmark_retrieval.measure("patch-stretch", weights, frames, cases, 1, model="dinov3_vits16")
    assert patch_rec["model"] == "dinov3_vits16"
    assert patch_rec["short_edge_lt32"]["queries"] == 2

    out_dir = tmp_path / "cli_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_retrieval.py",
            "--dataset",
            str(dataset_dir),
            "--weights",
            str(weights),
            "--model",
            "dinov2_vits14",
            "--methods",
            "roi,patch-stretch",
            "--top-k",
            "1",
            "--output",
            str(out_dir),
        ],
    )
    assert benchmark_retrieval.main() == 1
    report = json.loads((out_dir / "retrieval.json").read_text(encoding="utf-8"))
    assert report["requested_model"] == "dinov2_vits14"
    assert report["methods"]["roi"]["model"] == "dinov2_vits14"
    assert "patch-stretch" in report["failures"]
    assert "PatchGallery with fixed backbone" in report["failures"]["patch-stretch"]


def test_match_summarize_reports_non_empty_short_edge_lt32_subset(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    import benchmark_match

    def _q(qid: str, roi: list[int], target_bbox: list[int]) -> tuple[None, dict]:
        q = {
            "request_id": qid,
            "query_image_id": "img",
            "roi": roi,
            "tags": ["cap"],
            "targets": [{"image_id": "img", "bbox": target_bbox, "source_path": "a.png"}],
        }
        return (None, q)

    cases = [
        _q("s0", [0, 0, 16, 16], [20, 0, 36, 16]),
        _q("s1", [20, 0, 16, 16], [0, 0, 16, 16]),
        _q("big", [40, 40, 48, 48], [100, 40, 148, 88]),
    ]
    responses = [
        {
            "request_id": "s0",
            "status": "completed",
            "results": [{"source_path": "a.png", "bbox": [20, 0, 36, 16], "score": 0.9}],
            "effective_results": [{"source_path": "a.png", "bbox": [20, 0, 36, 16], "score": 0.9}],
        },
        {
            "request_id": "s1",
            "status": "completed",
            "results": [{"source_path": "a.png", "bbox": [0, 0, 16, 16], "score": 0.9}],
            "effective_results": [{"source_path": "a.png", "bbox": [0, 0, 16, 16], "score": 0.9}],
        },
        {
            "request_id": "big",
            "status": "completed",
            "results": [],
            "effective_results": [],
        },
    ]
    report = benchmark_match.summarize(cases, responses, k=1)
    short_sub = report["short_edge_lt32"]
    assert short_sub["queries"] == 2
    assert short_sub["positive_pairs"] == 2
    assert short_sub["effective_recall_at_k"] == pytest.approx(1.0)
    assert short_sub["threshold_px"] == 32
    assert "below standard DINO validation range" in short_sub["note"]
