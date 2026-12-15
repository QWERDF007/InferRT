import cv2
import numpy as np
import pytest

from helpers.vision import ensure_module_path


@pytest.fixture(scope="module")
def irt(pytestconfig):
    from pathlib import Path

    if directory := pytestconfig.getoption("--inferrt-build-dir"):
        ensure_module_path(Path(directory).resolve())
    import inferrt
    return inferrt


def test_shape_matcher_localizes_another_annotated_resistor(irt, repo_root):
    import json

    image = cv2.imread(str(repo_root / "assets/pics/shape2.jpg"))
    labels = repo_root / "assets/数据/标注数据/annotations/shape2.json"
    annotations = json.loads(labels.read_text(encoding="utf-8-sig"))["shapes"]
    roi = (949, 75, 460, 163)
    matcher = irt.ShapeMatcher.learn(image, roi=roi)
    hits = matcher.find(image, min_score=0.8, exclude=roi, top_k=3)
    assert hits and all(hit.score >= 0.8 for hit in hits)
    restored = irt.ShapeMatcher.deserialize(matcher.serialize())
    prepared = restored.prepare(image).find(min_score=0.8, exclude=roi, top_k=3)
    np.testing.assert_allclose([h.center for h in prepared], [h.center for h in hits])
    for hit in hits:
        x, y = hit.center
        assert not (949 <= x < 1409 and 75 <= y < 238)
        assert any(a < x < c and b < y < d for (a, b), (c, d) in
                   (item["points"] for item in annotations[1:] if item["label"] == annotations[0]["label"]))


def test_grayscale_ops_accept_strided_roi(irt):
    image = np.arange(21 * 37, dtype=np.uint8).reshape(21, 37)[:, 3:29]
    expected = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 0)
    np.testing.assert_array_equal(irt.adaptive_threshold(image, block_size=15, copy=False), expected)
    np.testing.assert_array_equal(irt.integral(image, copy=False), cv2.integral(image, sdepth=cv2.CV_64F))
    with pytest.raises(ValueError):
        irt.adaptive_threshold(image, block_size=2)
    with pytest.raises(ValueError):
        irt.integral(image[:, ::-1], copy=False)


def test_circle_gauge_returns_independent_measurements(irt):
    gauge = irt.CircleGauge(center=(85, 70), radius=23, edge="first_positive")
    image = np.full((141, 171), 190, dtype=np.uint8)
    cv2.circle(image, (85, 70), 23, 25, -1)
    first = gauge.measure(image)
    image.fill(0)
    assert not gauge.measure(image).valid
    assert first.valid
    assert first.radius == pytest.approx(23, abs=1)
    assert first.coverage > 0.8
    assert first.rms < 1


def test_fit_rejects_nonfinite_points(irt):
    points = np.array([[0., 1.], [1., 2.], [2., 3.], [3., 4.]])
    assert irt.fit_line(points).rms < 1e-6
    points[1, 0] = np.nan
    for fit in (irt.fit_line, irt.fit_circle):
        with pytest.raises(ValueError):
            fit(points)


@pytest.mark.parametrize("matcher_type", ["ShapeMatcher", "NccMatcher"])
@pytest.mark.parametrize("color", [False, True])
def test_find_second_copy_after_releasing_training_image(irt, matcher_type, color):
    matcher_type = getattr(irt, matcher_type)
    sample = np.zeros((64, 64), np.uint8)
    cv2.rectangle(sample, (9, 12), (36, 50), 230, -1)
    cv2.circle(sample, (42, 20), 10, 140, -1)
    image = np.zeros((96, 200), np.uint8)
    image[16:80, 12:76] = image[16:80, 112:176] = sample
    if color:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    roi = (12, 16, 64, 64)
    train = image.copy()
    matcher = matcher_type.learn(train, roi=roi, angle_extent=0)
    view = matcher_type.learn(train[16:80, 12:76], angle_extent=0)
    train.fill(0)
    del train
    for model in (matcher, view, matcher_type.deserialize(matcher.serialize())):
        hits = model.find(image, min_score=0.7, top_k=1, exclude=roi)
        assert len(hits) == 1
        assert hits[0].center == pytest.approx((143.5, 47.5), abs=1.5)
        assert hits[0].angle == pytest.approx(0, abs=0.01)
        assert not model.find(np.zeros_like(image), min_score=0.9)

    with pytest.raises(ValueError):
        matcher_type.learn(image, roi=(-1, 0, 10, 10))
    with pytest.raises(ValueError):
        matcher.find(image[:, ::-1], copy=False)


@pytest.mark.parametrize("name", ["ShapeMatcher", "NccMatcher"])
@pytest.mark.parametrize("color", [False, True])
def test_prepared_search_owns_frame_and_isolates_queries(irt, name, color):
    from concurrent.futures import ThreadPoolExecutor

    image = np.zeros((96, 224), np.uint8)
    cv2.rectangle(image, (21, 28), (48, 66), 230, -1)
    cv2.circle(image, (54, 36), 10, 140, -1)
    image[16:80, 112:176] = image[16:80, 12:76]
    if color:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    image = image[:, :200]
    roi = (12, 16, 64, 64)
    matcher = getattr(irt, name).learn(image, roi, angle_extent=0)
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[:, :90] = 255
    queries = [dict(top_k=1, exclude=roi), dict(mask=mask), dict(top_k=2)]

    def values(hits):
        return [(h.center, h.score, h.angle, h.scale, h.transform.tolist()) for h in hits]

    expected = [values(matcher.find(image, min_score=.7, **q)) for q in queries]
    assert [len(row) for row in expected] == [1, 1, 2]
    with pytest.raises(ValueError):
        matcher.prepare(image[:, ::-1], copy=False)
    scene = matcher.prepare(image, copy=False)
    image.fill(0)
    assert not matcher.find(image, min_score=.7)
    del image, matcher
    with pytest.raises(ValueError):
        scene.find(mask=mask[:-1])
    with ThreadPoolExecutor(3) as pool:
        rows = pool.map(lambda q: values(scene.find(min_score=.7, **q)), queries * 3)
        assert list(rows) == expected * 3


def test_pose_drives_gauge_in_template_coordinates(irt):
    tile = np.full((140, 170), 190, dtype=np.uint8)
    cv2.circle(tile, (85, 70), 23, 25, -1)
    cv2.rectangle(tile, (18, 20), (32, 60), 60, -1)
    frame = np.full((220, 360), 190, dtype=np.uint8)
    frame[45:185, 129:299] = tile
    model = irt.NccMatcher.learn(tile, angle_extent=0)
    gauge = irt.CircleGauge(center=(85, 70), radius=23, edge="first_positive",
                            count=48, half_length=10, half_width=2, threshold=25)
    pose, = model.find(frame, min_score=.8, top_k=1)
    reading = gauge.measure(frame, pose)
    assert reading.valid
    assert reading.center == pytest.approx((214, 115), abs=.5)
    assert reading.radius == pytest.approx(23, abs=.5)


def test_weak_inner_edge_and_strong_outer_edge(irt):
    image = np.full((141, 171), 190, dtype=np.uint8)
    cv2.circle(image, (85, 70), 23, 40, -1)
    cv2.circle(image, (85, 70), 18, 25, -1)
    for threshold, expected in ((25, 23), (10, 18)):
        gauge = irt.CircleGauge(center=(85, 70), radius=23, edge="first_positive",
                                count=48, half_length=10, half_width=2, threshold=threshold)
        assert gauge.measure(image).radius == pytest.approx(expected, abs=.5)


def test_circle_evidence_and_search_window(irt):
    image = np.full((141, 171), 190, np.uint8)
    cv2.circle(image, (85, 70), 23, 110, -1)
    cv2.circle(image, (85, 70), 18, 25, -1)
    gauge = irt.CircleGauge((80, 70), 23, edge="first_positive", count=48,
                            half_width=2, search_radius=(17, 25))
    pose = np.array([[1., 0., 5.], [0., 1., 0.]])
    reading = gauge.measure(image, pose=pose, diagnostics=True)
    assert reading.valid and reading.radius == pytest.approx(18, abs=.5)
    assert reading.sample_count == reading.inlier_count == 48
    assert reading.angular_coverage_deg == pytest.approx(352.5, abs=2)
    assert len(reading.edges) == 48 and len(reading.candidates) > 48
    outer = irt.CircleGauge((85, 70), 23, edge="first_positive", search_radius=(21, 25))
    assert outer.measure(image).radius == pytest.approx(23, abs=.5)
    image.fill(0)
    assert gauge.measure(image).reason == "insufficient_edges"
    with pytest.raises(ValueError):
        gauge.measure(image, pose=pose * 1.1)
    with pytest.raises(ValueError):
        irt.CircleGauge((85, 70), 23, search_radius=(19, 17))
    assert gauge.measure(image[:8, :8]).reason == "outside_image"


def test_linear_and_arc_gauges(irt):
    image = np.full((120, 160), 20, np.uint8)
    image[35:55, :] = 180
    a = irt.LineGauge((20, 35), (140, 35), edge="first_positive", half_length=10)
    b = irt.LineGauge((20, 55), (140, 55), edge="first_negative", half_length=10)
    assert a.measure(image).start == pytest.approx((20, 34.5), abs=.02)
    assert irt.DistanceGauge(a, b).measure(image).value == pytest.approx(20, abs=.02)
    width = irt.WidthGauge((20, 45), (140, 45), half_length=20)
    assert width.measure(image).value == pytest.approx(20, abs=.02)
    image.fill(190)
    assert not width.measure(image).valid
    cv2.circle(image, (80, 60), 23, 25, -1)
    arc = irt.ArcGauge((80, 60), 23, start_angle=0, end_angle=np.pi, count=24, half_width=2)
    assert arc.measure(image).radius == pytest.approx(23, abs=.5)


def test_inspection_locates_and_checks_every_instance(irt):
    tile = np.full((120, 160), 190, np.uint8)
    cv2.rectangle(tile, (12, 17), (32, 80), 40, -1)
    cv2.circle(tile, (85, 60), 23, 25, -1)
    matcher = irt.NccMatcher.learn(tile, angle_extent=0)
    task = irt.Inspection(locator=matcher, min_score=.9)
    task.add("bore", irt.CircleGauge((85, 60), 23, edge="first_positive", half_width=2),
             radius_px=(22.5, 23.5))
    image = np.full((160, 400), 190, np.uint8)
    assert task.run(image).decision == irt.Decision.Review
    image[20:140, 15:175] = tile
    plan = task.prepare()
    result = plan.run(image)
    assert result.decision == irt.Decision.Accept
    assert result["bore"].center == pytest.approx((100, 80), abs=.5)
    image[20:140, 215:375] = tile
    assert task.run(image).reasons == ["ambiguous_pose"]
    assert len(plan.run_each(image)) == 2
    assert "bore" in plan.explain()
    with pytest.raises(ValueError):
        task.add("bore", irt.CircleGauge((85, 60), 23), radius_px=(0, 30))


def test_inspection_missing_and_closed_limits(irt):
    image = np.full((120, 160), 20, np.uint8)
    task = irt.Inspection()
    task.add("width", irt.WidthGauge((20, 45), (140, 45)), value_px=(20, 21))
    assert task.run(image).decision == irt.Decision.Review
    image[35:55, :] = 180
    assert task.run(image).decision == irt.Decision.Accept
    image[55:58, :] = 180
    assert task.run(image).decision == irt.Decision.Reject
    assert task.run(image).reasons == ["width:outside_limits"]


def bore_inspection(irt):
    return irt.Inspection().add("bore", irt.CircleGauge(
        (85, 70), 23, edge="first_positive", count=48, half_length=10, half_width=2, threshold=25),
        radius_px=(22.5, 23.5))


def bore_image(gray):
    image = np.full((141, 171), 190, np.uint8)
    cv2.circle(image, (85, 70), 23, gray, -1)
    cv2.circle(image, (85, 70), 18, 25, -1)
    return image


def test_replay_freezes_pixels_template_and_measurements(irt, tmp_path):
    tile = bore_image(25)
    task = irt.Inspection(irt.NccMatcher.learn(tile, angle_extent=0), min_score=.9)
    task.add("孔", irt.CircleGauge((85, 70), 23, search_radius=(17, 25)), radius_px=(22, 24))
    frame = np.pad(tile, 10, constant_values=190)[:, 3:-2]
    original = frame.copy()
    path = tmp_path / "零件.json"
    recorded = task.record(frame, path)
    assert recorded.decision == irt.Decision.Accept
    frame.fill(0)
    task.add("extra", irt.CircleGauge((40, 50), 20), radius_px=(1, 2))

    replay = irt.Inspection.replay(path)
    assert replay.matches and replay.first_difference is None
    np.testing.assert_array_equal(replay.image, original)
    assert not replay.image.flags.writeable
    assert replay.result["孔"].edges == recorded["孔"].edges
    assert replay.result.pose.score == recorded.pose.score
    assert replay.recorded["decision"] == "Accept"
    assert "extra" not in replay.task.explain()
    assert replay.task.explain() == replay.task.prepare().explain()
    candidate = replay.task.with_changes(**{"孔": {"radius_px": (1, 2)}})
    report = replay.task.compare(candidate, [irt.InspectionSample("01", replay.image)], images=False)
    assert report.rows[0]["candidate"]["decision"] == "Reject"
    assert report.versions[0] == replay.version


def test_recording_checks_integrity_and_never_replaces_evidence(irt, tmp_path):
    import json

    path = tmp_path / "evidence.json"
    tile = bore_image(25)
    task = irt.Inspection(irt.ShapeMatcher.learn(tile, angle_extent=0), min_score=.9)
    task.add("hole", irt.CircleGauge((85, 70), 23), radius_px=(22, 24))
    task.record(np.zeros_like(tile), path)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        task.record(tile, path)
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
    replay = irt.Inspection.replay(path)
    assert replay.matches and replay.result.decision == irt.Decision.Review
    assert replay.recorded["reasons"] == replay.result.reasons
    for key in ("frame", "template", "result"):
        doc = json.loads(original)
        if key == "frame":
            doc["payload"]["frame"]["uint8"] = "ABCD"
        elif key == "template":
            doc["payload"]["task"]["locator"]["data"] = "ABCD"
        else:
            doc["payload"]["result"]["decision"] = "Accept"
        path.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(ValueError, match="checksum"):
            irt.Inspection.replay(path)


def test_replay_reports_first_divergent_measurement_in_plan_order(irt, tmp_path):
    import hashlib
    import json

    task = bore_inspection(irt)
    task.add("another", irt.CircleGauge((85, 70), 23), radius_px=(22, 24))
    path = tmp_path / "earlier.json"
    image = cv2.cvtColor(bore_image(25), cv2.COLOR_GRAY2BGRA)
    task.record(image, path)
    # Model a valid recording from a different implementation, including its original digest.
    doc = json.loads(path.read_bytes())
    saved = doc["payload"]["result"]
    saved["measurements"]["another"]["value_px"] = 20
    saved["measurements"]["bore"]["edges"] = []
    saved["elapsed_ns"] = 0
    doc["sha256"] = hashlib.sha256(json.dumps(doc["payload"], sort_keys=True).encode()).hexdigest()
    path.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
    replay = irt.Inspection.replay(path)
    assert not replay.matches
    assert replay.first_difference == "bore:edges"
    assert replay.actual["measurements"]["bore"]["edges"]
    np.testing.assert_array_equal(image, replay.image)


def test_record_linear_checks_and_numpy_limits(irt, tmp_path):
    image = np.full((120, 160, 3), 20, np.uint8)
    image[35:55] = 180
    top = irt.LineGauge((20, 35), (140, 35), edge="first_positive", half_length=10, threshold=18)
    bottom = irt.LineGauge((20, 55), (140, 55), edge="first_negative", half_length=10, threshold=32)
    task = irt.Inspection(min_score=np.float32(.5))
    task.add("line", top, value_px=(-1, 1))
    task.add("span", irt.DistanceGauge(top, bottom), value_px=np.array([19, 21], dtype=np.float32))
    task.add("width", irt.WidthGauge((20, 45), (140, 45)), value_px=(10, 12))
    path = tmp_path / "gauge.json"
    assert task.record(image, path).decision == irt.Decision.Reject
    replay = irt.Inspection.replay(path)
    assert replay.matches and replay.result.reasons == ["width:outside_limits"]
    assert replay.actual["measurements"]["line"]["start"] == pytest.approx((20, 34.5), abs=.02)
    assert "first.threshold=18" in replay.task.explain()
    assert "second.threshold=32" in replay.task.explain()


def test_explicit_change_and_saved_task(irt, tmp_path):
    baseline = bore_inspection(irt)
    path = tmp_path / "量孔.json"
    baseline.save(path)
    candidate = irt.Inspection.load(path).with_changes(bore={"threshold": 10})
    assert candidate.run(bore_image(40)).decision == irt.Decision.Reject
    assert baseline.run(bore_image(40)).decision == irt.Decision.Accept
    with pytest.raises(ValueError):
        baseline.with_changes(unknown={"threshold": 5})
    tile = bore_image(25)
    task = irt.Inspection(irt.NccMatcher.learn(tile, angle_extent=0))
    task.add("hole", irt.CircleGauge((85, 70), 23, search_radius=(17, 25)), radius_px=(22, 24))
    task.save(path)
    restored = irt.Inspection.load(path)
    assert restored.run(tile)["hole"].radius == pytest.approx(23, abs=.5)
    assert restored.prepare().explain() == task.prepare().explain()


def test_manual_comparison_includes_shared_errors_and_unknowns(irt, tmp_path):
    import json
    task = bore_inspection(irt)
    changed = task.with_changes(bore={"threshold": 10})
    samples = [
        irt.InspectionSample("weak", bore_image(40), "Reject", {"bore": (18, .5)}),
        irt.InspectionSample("<script>bad</script>", bore_image(30), "Reject", {"bore": (18, .5)}),
        irt.InspectionSample("good", bore_image(25), "Accept", {"bore": (23, .5)}),
        irt.InspectionSample("other", bore_image(25)),
    ]
    report = task.compare(changed, samples)
    assert report.summary()["shared_errors"] == 1
    assert report.summary()["fixed"] == 1
    assert report.summary()["unknown"] == 1
    assert report.rows[0]["first_difference"] == "bore:edges"
    assert report.rows[1]["candidate"]["measurements"]["bore"]["within_tolerance"] is False
    assert changed.compare(task, samples).summary()["regressions"] == 1
    report.export(tmp_path / "result")
    data = json.loads((tmp_path / "result/report.json").read_text(encoding="utf-8"))
    assert len(data["rows"]) == 4 and "weak" in data["regression_set"]
    assert "<script>bad</script>" not in (tmp_path / "result/index.html").read_text(encoding="utf-8")
    assert (tmp_path / "result/report.csv").exists()
    assert len(list((tmp_path / "result").rglob("*.png"))) >= 2
    with pytest.raises(ValueError):
        task.compare(changed, [samples[0], samples[0]])


@pytest.mark.parametrize("removed", ["baseline", "candidate"])
def test_compare_counts_absent_reference_even_with_other_valid_measurements(irt, removed):
    image = np.full((120, 160), 20, np.uint8)
    image[35:55, :] = 180
    gauge = irt.WidthGauge((20, 45), (140, 45), half_length=20)
    tasks = {k: irt.Inspection().add("width", gauge, value_px=(19, 21))
             for k in ("baseline", "candidate")}
    other = "baseline" if removed == "candidate" else "candidate"
    tasks[other].add("second", gauge, value_px=(19, 21))
    sample = irt.InspectionSample("x", image, "Accept", {"second": (20, 1)}, "line")
    report = tasks["baseline"].compare(tasks["candidate"], [sample], images=False)
    assert report.rows[0]["first_difference"] == "second:missing"
    for stats in (report.summary(), report.groups["line"]):
        assert stats[removed]["missing"] == 1
        assert stats[other]["missing"] == 0
        assert stats[removed]["measurement_errors"] == 0


def test_review_is_neither_a_shared_false_accept_nor_a_correction(irt):
    task = bore_inspection(irt)
    no_reading = task.with_changes(bore={"threshold": 300})
    sample = irt.InspectionSample("weak", bore_image(40), "Reject", {"bore": (18, .5)})
    summary = task.compare(no_reading, [sample], images=False).summary()
    assert summary["shared_errors"] == summary["fixed"] == 0
    assert summary["unresolved"] == summary["candidate"]["review"] == 1
    assert summary["candidate"]["missing"] == 1
    assert summary["baseline"]["false_accept"] == 1


def test_inspection_batch_and_deadline(irt):
    task = bore_inspection(irt)
    assert [r.decision for r in task.run_batch(bore_image(g) for g in (25, 110))] == [
        irt.Decision.Accept, irt.Decision.Reject]
    with pytest.raises(ValueError):
        task.run(bore_image(25), timeout_ms=-1)
    many = irt.Inspection()
    gauge = irt.CircleGauge((85, 70), 23, count=2048, half_width=2)
    for i in range(10):
        many.add(str(i), gauge, radius_px=(22, 24))
    late = many.run(bore_image(25), timeout_ms=1)
    assert late.decision == irt.Decision.Review
    assert "timeout" in late.reasons
    assert many.run(bore_image(25)).decision == irt.Decision.Accept


def test_circle_gauge_per_caliper_failure_counts(irt):
    blank = np.full((100, 100), 40, np.uint8)
    oob = irt.CircleGauge((98, 50), 20).measure(blank)
    assert not oob.valid
    assert oob.out_of_bounds_count > 0
    assert oob.observable_count + oob.out_of_bounds_count == oob.sample_count

    weak = irt.CircleGauge((50, 50), 20).measure(blank)
    assert not weak.valid
    assert weak.out_of_bounds_count == 0
    assert weak.low_contrast_count == weak.sample_count
    assert weak.subpixel_failed_count == 0

    valid = irt.CircleGauge((85, 70), 23, edge="first_positive").measure(bore_image(25))
    assert valid.valid
    assert valid.out_of_bounds_count == 0
    assert valid.low_contrast_count == 0
    assert valid.subpixel_failed_count == 0
