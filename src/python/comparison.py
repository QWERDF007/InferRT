"""Offline, paired inspection evidence. No configuration search or publication."""

from collections import Counter
import csv
from dataclasses import dataclass, field
from html import escape
import json
from math import isfinite
from pathlib import Path
from time import perf_counter_ns

from .inspection import _digest


@dataclass(frozen=True)
class InspectionSample:
    """An independent label and optional per-measurement (reference, error tolerance) in px."""

    id: str
    image: object
    expected: str | None = None
    expected_px: dict = field(default_factory=dict)
    group: str = ""


def _run(plan, image, expected_px, *, full=False):
    start = perf_counter_ns()
    result = plan.run(image, diagnostics=True)
    elapsed = perf_counter_ns() - start
    pose = result.pose
    measurements = {}
    for name, reading in result.measurements.items():
        value = reading.radius if hasattr(reading, "radius") else reading.value
        entry = dict(value_px=value, reason=reading.reason, inliers=reading.inlier_count,
                     samples=reading.sample_count, within_tolerance=None)
        if name in expected_px and value is not None:
            truth, tolerance = expected_px[name]
            entry.update(error_px=value - truth, within_tolerance=bool(abs(value - truth) <= tolerance))
        fields = ("rms", "angular_coverage_deg", "center", "observable_count", "geometry", "candidates", "edges")
        if full:
            fields += ("start", "end")
        for attr in fields:
            if hasattr(type(reading), attr):
                entry[attr] = getattr(reading, attr)
        measurements[name] = entry
    position = None if pose is None else pose.transform.tolist()
    if full and pose is not None:
        position = dict(transform=position, center=pose.center, score=pose.score, angle=pose.angle, scale=pose.scale)
    return result, dict(decision=result.decision.name, reasons=result.reasons, measurements=measurements,
                        pose=position, elapsed_ns=elapsed)


def _difference(a, b, names):
    if a["pose"] != b["pose"]:
        return "pose"
    for name in names:
        if name not in a["measurements"] or name not in b["measurements"]:
            if (name in a["measurements"]) != (name in b["measurements"]):
                return name + ":missing"
            continue
        x, y = a["measurements"][name], b["measurements"][name]
        if x.get("geometry") != y.get("geometry"):
            return name + ":geometry"
        if x.get("candidates") != y.get("candidates") or x["edges"] != y["edges"]:
            return name + ":edges"
        if x != y:
            return name + ":measurement"
    if a["decision"] != b["decision"] or a["reasons"] != b["reasons"]:
        return "decision"
    return None


def _overlay(image, result):
    import cv2
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 or image.shape[2] == 1 else image[:, :, :3].copy()
    for reading in result.measurements.values():
        for x, y in getattr(reading, "candidates", ()):
            cv2.circle(canvas, (round(x), round(y)), 2, (0, 150, 255), -1)
        for x, y in reading.edges:
            cv2.circle(canvas, (round(x), round(y)), 1, (90, 255, 40), -1)
    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise OSError("Could not encode inspection evidence")
    return buf.tobytes()


def _status(expected, a, b):
    if expected is None:
        return "unknown"
    if b == "Review" and expected != "Review":
        return "unresolved"
    if a == expected:
        return "correct" if b == expected else "regressions"
    return "fixed" if b == expected else "shared_errors"


def _summarize(rows):
    totals = Counter(row["status"] for row in rows)
    summary = {key: totals[key] for key in ("correct", "regressions", "fixed", "shared_errors", "unknown", "unresolved")}
    summary["count"] = len(rows)
    for key in ("baseline", "candidate"):
        stats = Counter()
        for row in rows:
            side, expected = row[key], row["expected"]
            decision = side["decision"]
            stats["false_accept"] += int(decision == "Accept" and expected == "Reject")
            stats["false_reject"] += int(decision == "Reject" and expected == "Accept")
            stats["review"] += int(decision == "Review")
            readings = side["measurements"]
            stats["missing"] += int(not readings or not row["expected_px"].keys() <= readings.keys() or
                                    any(m["value_px"] is None for m in readings.values()))
            stats["measurement_errors"] += sum(m["within_tolerance"] is False for m in side["measurements"].values())
        times = sorted(row[key]["elapsed_ns"] for row in rows)
        stats["p50_ns"] = times[(len(times) - 1) // 2]
        stats["p95_ns"] = times[(95 * len(times) - 1) // 100]
        summary[key] = dict(stats)
    return summary


class Comparison:
    """Each row is one paired input. Optional PNG evidence never borrows frame memory."""

    def __init__(self, baseline, candidate, samples, *, images=True):
        plans = baseline.prepare(), candidate.prepare()
        configs = baseline._config(), candidate._config()
        self.versions = [_digest(c) for c in configs]
        names = list(dict.fromkeys(item["name"] for c in configs for item in c["checks"]))
        self.rows = []
        self._images = []
        seen = set()
        groups = {}
        examples = {}
        for sample in samples:
            if not isinstance(sample.id, str) or not sample.id or sample.id in seen:
                raise ValueError("Expected a unique, nonempty sample id")
            if not isinstance(sample.group, str):
                raise ValueError("Expected group name")
            seen.add(sample.id)
            if sample.expected not in (None, "Accept", "Reject", "Review"):
                raise ValueError("Expected Accept, Reject, Review or None")
            for name, (truth, tolerance) in sample.expected_px.items():
                if name not in names or not isfinite(truth) or not isfinite(tolerance) or tolerance < 0:
                    raise ValueError("Invalid measurement truth or tolerance")
            left, a = _run(plans[0], sample.image, sample.expected_px)
            right, b = _run(plans[1], sample.image, sample.expected_px)
            diff = _difference(a, b, names)
            # Batch reports retain summaries only. Single-frame recordings keep full geometry.
            for side in (a, b):
                for reading in side["measurements"].values():
                    for key in ("geometry", "candidates", "edges"):
                        reading.pop(key, None)
            status = _status(sample.expected, a["decision"], b["decision"])
            row = dict(id=sample.id, group=sample.group, expected=sample.expected,
                       expected_px=sample.expected_px.copy(), baseline=a, candidate=b,
                       first_difference=diff, status=status)
            self.rows.append(row)
            groups.setdefault(sample.group, []).append(row)
            # One reproducible witness per observed outcome and measurement failure class.
            signature = (sample.group, status, diff, a["decision"], b["decision"],
                         *(tuple(side["reasons"]) for side in (a, b)),
                         *(tuple(n for n, m in side["measurements"].items()
                                 if m["within_tolerance"] is False) for side in (a, b)))
            examples.setdefault(signature, sample.id)
            if images:
                self._images.append((_overlay(sample.image, left), _overlay(sample.image, right)))
        if not self.rows:
            raise ValueError("No samples to compare")
        self.regression_set = list(examples.values())
        self.groups = {key: _summarize(rows) for key, rows in groups.items()}

    def summary(self):
        return _summarize(self.rows)

    def export(self, directory):
        """Export standalone, local-only evidence in a new or empty directory."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise FileExistsError("Choose an empty report directory")
        data = dict(summary=self.summary(), groups=self.groups, versions=self.versions,
                    regression_set=self.regression_set, rows=self.rows)
        (root / "report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                                          encoding="utf-8")
        with (root / "report.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("id", "group", "expected", "baseline", "candidate", "status", "first_difference"))
            for row in self.rows:
                fields = (row["id"], row["group"], row["expected"], row["baseline"]["decision"],
                          row["candidate"]["decision"], row["status"], row["first_difference"])
                writer.writerow("'" + v if v and v.lstrip().startswith(("=", "+", "-", "@")) else v for v in fields)
        for index, pair in enumerate(self._images):
            for side, image in zip("AB", pair):
                (root / f"{index}-{side}.png").write_bytes(image)
        (root / "index.html").write_text(self._html(), encoding="utf-8")

    def _html(self):
        summary = self.summary()
        labels = {"regressions": "新增错误", "shared_errors": "共同错误", "unresolved": "待复核", "fixed": "已修复",
                  "correct": "均正确", "unknown": "无判定标签"}
        html = ["""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>InferRT · 检测对照</title><style>
body{font:16px/1.6 system-ui;background:#f4f6fa;color:#18324a;max-width:1080px;margin:auto;padding:2em}
header{position:sticky;top:0;background:#f4f6fa;padding:1em 0}details,button{background:white;border:1px solid #c8d4df;
border-radius:8px;margin:.3em;padding:.7em}summary,button{cursor:pointer}section{display:flex;gap:1em}
article{min-width:0;flex:1}img{max-width:100%}pre{white-space:pre-wrap;overflow-wrap:anywhere}
details[data-status=regressions],details[data-status=shared_errors]{border-left:5px solid #c94628}
</style><h1>检测对照 · A / B</h1>"""]
        html.append('<section>')
        for label, key in (("A · 基准", "baseline"), ("B · 对照", "candidate")):
            stats = summary[key]
            html.append(f'<article><b>{label}</b><p>误放 {stats["false_accept"]}　误拒 {stats["false_reject"]}　'
                        f'复核 {stats["review"]}　缺测 {stats["missing"]}　量值错误 {stats["measurement_errors"]}</p>'
                        f'<small>诊断执行 P50 / P95　{stats["p50_ns"]/1e6:.3f} / {stats["p95_ns"]/1e6:.3f} ms</small></article>')
        html.append(f'</section><header><button data-filter="">全部 {len(self.rows)}</button>')
        for key, label in labels.items():
            html.append(f'<button data-filter="{key}">{label} {summary[key]}</button>')
        html.append('<input placeholder="查找样本或分组" aria-label="查找样本或分组">'
                    '<label><input type="checkbox">仅看量值错误</label></header>'
                    '<p>橙色为候选边，绿色为拟合支持点。展开工件查看两版读数与原因。</p>')
        for i, row in sorted(enumerate(self.rows), key=lambda pair: list(labels).index(pair[1]["status"])):
            status = row["status"]
            error = any(m["within_tolerance"] is False for k in ("baseline", "candidate")
                        for m in row[k]["measurements"].values())
            html.append(f'<details data-status="{status}" data-error="{int(error)}"><summary>'
                        f'{escape(row["group"])} {escape(row["id"])} · {labels[status]} · '
                        f'{row["baseline"]["decision"]} → {row["candidate"]["decision"]} · '
                        f'{escape(row["first_difference"] or "无观测差异")} {" · 量值错误" if error else ""}</summary>'
                        f'<p>预期 {escape(row["expected"] or "未知")} · {escape(str(row["expected_px"]))}</p><section>')
            for side, key in zip("AB", ("baseline", "candidate")):
                html.append(f'<article><strong>{side}</strong><br>')
                if self._images:
                    html.append(f'<img loading="lazy" src="{i}-{side}.png" alt="{side}">')
                html.append('<pre>' + escape(json.dumps(row[key], indent=2, ensure_ascii=False)) + '</pre></article>')
            html.append('</section></details>')
        html.append("""<script>
let filter = "";
const [search, errors] = document.querySelectorAll('input');
function update() {
  for (const d of document.querySelectorAll('details')) {
    d.hidden = (filter && d.dataset.status !== filter) || (errors.checked && d.dataset.error !== "1")
      || !d.querySelector("summary").textContent.toLowerCase().includes(search.value.toLowerCase());
  }
}
for (const b of document.querySelectorAll('button')) b.onclick = () => {filter=b.dataset.filter; update()};
search.oninput = errors.onchange = update;
</script></html>""")
        return "".join(html)
