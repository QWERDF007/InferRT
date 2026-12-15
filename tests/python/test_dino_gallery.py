"""Exercise source exclusion and rotation through the native gallery CLI."""

import json
from types import SimpleNamespace

import pytest

from helpers.model_integration import require_file, require_sample


@pytest.mark.integration
@pytest.mark.parametrize("label, roi, pairs, depth", [
    pytest.param("长螺丝", None, 2, 20, id="screws"),
    pytest.param("大电容", None, 6, 20, id="capacitors"),
    # Exercise candidate coverage independently of the standard Top-20 cutoff.
    pytest.param("小电容", (1024, 642, 29, 65), 19, 128, id="small-repeat"),
])
def test_gallery_finds_parts_without_source_fragments(repo_root, build_dir, model_root, monkeypatch, tmp_path,
                                                      label, roi, pairs, depth):
    monkeypatch.syspath_prepend(str(repo_root / "tools"))
    from benchmark_match import dataset, dino

    args = SimpleNamespace(
        dataset=repo_root / "assets/数据/标注数据",
        weights=require_file(model_root / "dinov3/dinov3_vits16.wts", "DINOv3 S16"),
        profile=repo_root / "samples/features/dino_region_search/profiles/dinov3_vits16.json",
        dino_cli=require_sample(build_dir, "dino_region_search"),
        top_k=20,
        dino_depth=depth,
    )
    if depth > args.top_k:
        profile = json.loads(args.profile.read_text(encoding="utf-8"))
        profile["fine_match"]["supplement_thin_templates"] = True
        args.profile = tmp_path / "thin.json"
        args.profile.write_text(json.dumps(profile), encoding="utf-8")
    cases = [(frame, q) for frame, q in dataset(args.dataset)
             if q["tags"] == [label] and (roi is None or q["roi"] == roi)]
    assert sum(len(q["targets"]) for _, q in cases) == pairs
    report = dino(cases, args)
    assert report["overall"]["incomplete_or_missing"] == 0
    for (_, query), row in zip(cases, report["responses"], strict=True):
        assert len(row["verification_candidates"]) <= report["profile"]["fine_match"]["fine_verify_k"]
        left, top, right, bottom = query["exclude_roi"]["bbox"]
        for stage in ("localized_candidates", "verification_candidates", "effective_results"):
            for hit in row[stage]:
                x, y, u, v = hit["bbox"]
                assert not (left <= (x + u) / 2 < right and top <= (y + v) / 2 < bottom), (stage, hit)
    overall = report["overall"]
    assert report["dino_depth"] == depth
    assert overall["effective_matched_pairs"] + overall["effective_beyond_k"] == pairs


@pytest.mark.integration
def test_native_gallery_owns_query_and_reopens(repo_root, build_dir, model_root, tmp_path):
    import cv2
    from helpers.vision import ensure_module_path
    ensure_module_path(build_dir)
    import inferrt as irt

    weights = require_file(model_root / "dinov3/dinov3_vits16.wts", "DINOv3 S16")
    profile = (repo_root / "samples/features/dino_region_search/profiles/dinov3_vits16.json").read_text("utf8")
    source = repo_root / "assets/pics/shape2.jpg"
    frame = cv2.imread(str(source))
    images = {42: source}
    index = tmp_path / "gallery"
    gallery = irt.RegionGallery.build(weights, profile, images, index)
    query = gallery.encode(frame, roi=(949, 75, 460, 163))
    del frame, gallery
    reopened = irt.RegionGallery.open(weights, profile, images, index)
    first = reopened.find(query, top_k=5)
    assert first.status == irt.RegionStatus.Completed and first.results
    assert first.results[0].image_id == 42
    assert all(v > 0 for v in first.results[0].bbox[2:])
    assert not reopened.find(query, source_id=42, exclude="image").results
    assert reopened.find(query, top_k=1).results[0].bbox == first.results[0].bbox
    with pytest.raises(ValueError):
        reopened.find(query, exclude="roi")


@pytest.mark.integration
def test_patch_gallery_preserves_query_rows(repo_root, build_dir, model_root, tmp_path):
    import cv2
    from helpers.vision import ensure_module_path
    ensure_module_path(build_dir)
    import inferrt as irt

    weights = require_file(model_root / "dinov3/dinov3_vits16.wts", "DINOv3 S16")
    image = cv2.imread(str(repo_root / "assets/pics/bus.jpg"))
    boxes = [(10, 40, 170, 120), (200, 300, 300, 400)]
    gallery = irt.PatchGallery(weights, "stretch")
    gallery.add(image, boxes, [100, 101])
    query = gallery.encode(image, boxes[::-1])
    path = tmp_path / "patch.index"
    gallery.save(path)
    del gallery, image
    restored = irt.PatchGallery(weights, "stretch")
    restored.load(path)
    assert [row[0].roi_id for row in restored.search(query, top_k=1)] == [101, 100]


@pytest.mark.integration
def test_region_gallery_failed_rebuild_preserves_previous_generation_across_process(
    repo_root, build_dir, model_root, tmp_path
):
    import subprocess
    import sys
    import cv2
    from helpers.vision import ensure_module_path
    ensure_module_path(build_dir)
    import inferrt as irt

    weights = require_file(model_root / "dinov3/dinov3_vits16.wts", "DINOv3 S16")
    profile = (repo_root / "samples/features/dino_region_search/profiles/dinov3_vits16.json").read_text("utf8")
    shape2 = repo_root / "assets/pics/shape2.jpg"
    bus = repo_root / "assets/pics/bus.jpg"
    index = tmp_path / "gallery"

    frame = cv2.imread(str(shape2))
    gallery = irt.RegionGallery.build(weights, profile, {1: shape2, 2: bus}, index)
    query = gallery.encode(frame, roi=(949, 75, 460, 163))
    baseline = gallery.find(query, top_k=5)
    assert baseline.status == irt.RegionStatus.Completed and baseline.results
    baseline_hits = [[int(r.image_id), [float(v) for v in r.bbox], float(r.score)] for r in baseline.results]
    bus_frame = cv2.imread(str(bus))
    bus_query = gallery.encode(bus_frame, roi=(50, 200, 300, 300))
    bus_baseline = gallery.find(bus_query, top_k=5)
    assert bus_baseline.status == irt.RegionStatus.Completed
    assert any(r.image_id == 2 for r in bus_baseline.results)
    current_before = (index / "CURRENT").read_text("utf8")
    del gallery, frame, query, bus_frame, bus_query

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"corrupt-non-image-payload")
    with pytest.raises(ValueError):
        irt.RegionGallery.build(weights, profile, {1: shape2, 2: corrupt}, index)

    child_script = f"""
import json
import sys
from pathlib import Path
sys.path.insert(0, {str(repo_root / 'tests' / 'python')!r})
from helpers.vision import ensure_module_path
ensure_module_path(Path({str(build_dir)!r}))
import cv2
import inferrt as irt

index = Path({str(index)!r})
assert (index / "CURRENT").read_text("utf8") == {current_before!r}, "CURRENT changed after failed strict build"
reopened = irt.RegionGallery.open(
    Path({str(weights)!r}),
    {profile!r},
    {{1: Path({str(shape2)!r}), 2: Path({str(bus)!r})}},
    index,
)
assert len(reopened) == 2
frame = cv2.imread({str(shape2)!r})
q = reopened.encode(frame, roi=(949, 75, 460, 163))
res = reopened.find(q, top_k=5)
assert res.status == irt.RegionStatus.Completed
hits = [[int(r.image_id), [float(v) for v in r.bbox], float(r.score)] for r in res.results]
expected = json.loads({json.dumps(baseline_hits)!r})
assert hits == expected, f"{{hits}} != {{expected}}"
bus_frame = cv2.imread({str(bus)!r})
bus_q = reopened.encode(bus_frame, roi=(50, 200, 300, 300))
bus_res = reopened.find(bus_q, top_k=5)
assert bus_res.status == irt.RegionStatus.Completed
assert any(r.image_id == 2 for r in bus_res.results)
"""
    proc = subprocess.run([sys.executable, "-c", child_script], capture_output=True, text=True)
    assert proc.returncode == 0, f"subprocess failed:\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
