"""Compose native gauges without owning the caller's images."""

import base64
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from inferrt_vision_py import (CircleGauge, DistanceGauge, InspectionPlan, LineGauge,
                               NccMatcher, ShapeMatcher, WidthGauge)


_GAUGES = {g.__name__: g for g in (CircleGauge, LineGauge, WidthGauge, DistanceGauge)}
_MATCHERS = {m.__name__: m for m in (ShapeMatcher, NccMatcher)}


def _number(value):
    # Keep existing integer configuration hashes and detach NumPy scalars from caller storage.
    if isinstance(value, (str, bytes)):
        raise TypeError("Expected a numeric inspection parameter")
    return value if type(value) in (int, float) else float(value)


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _write_json(path, data, *, replace):
    path = Path(path)
    tmp = NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False)
    try:
        with tmp:
            json.dump(data, tmp, ensure_ascii=False, indent=2, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        if replace:
            os.replace(tmp.name, path)
        else:
            os.link(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _restore_gauge(kind, settings):
    if kind not in _GAUGES:
        raise ValueError(f"Unsupported gauge {kind}")
    if kind == "DistanceGauge":
        settings = {name: LineGauge(**params) for name, params in settings.items()}
    return _GAUGES[kind](**settings)


class Inspection:
    """Build an inspection. Prepared plans remain independent of later additions."""

    def __init__(self, locator=None, min_score=.5):
        self._locator = locator
        self._score = _number(min_score)
        self._items = ()
        self._plan = None

    def add(self, name, gauge, *, radius_px=None, value_px=None):
        circle = isinstance(gauge, CircleGauge)
        if circle != (radius_px is not None) or circle == (value_px is not None):
            raise ValueError("Use radius_px for circles and value_px for linear measurements")
        limits = tuple(map(_number, radius_px if circle else value_px))
        items = self._items + ((name, gauge, limits),)
        plan = InspectionPlan(self._locator, self._score, items)
        self._items, self._plan = items, plan
        return self

    def prepare(self):
        if self._plan is None:
            raise ValueError("Inspection requires at least one measurement")
        return self._plan

    def explain(self):
        return self.prepare().explain()

    def record(self, image, path):
        """Inspect one frozen frame with diagnostics and save evidence to a new file."""
        from .replay import record
        return record(self, image, path)

    @staticmethod
    def replay(path):
        """Verify a saved inspection and run it again on the original pixels."""
        from .replay import replay
        return replay(path)

    def run(self, image, **options):
        return self.prepare().run(image, **options)

    def run_each(self, image, **options):
        return self.prepare().run_each(image, **options)

    def run_batch(self, images, **options):
        """Yield results in input order using a single snapshot, with no background workers."""
        plan = self.prepare()
        return (plan.run(image, **options) for image in images)

    def compare(self, candidate, samples, *, images=True):
        """Evaluate exactly two explicit versions on each input, without changing either."""
        from .comparison import Comparison
        return Comparison(self, candidate, samples, images=images)

    def with_changes(self, **changes):
        """Return an independent task with only the supplied gauge settings changed."""
        result = Inspection(self._locator, self._score)
        for name, gauge, limits in self._items:
            patch = dict(changes.pop(name, {}))
            unit = "radius_px" if isinstance(gauge, CircleGauge) else "value_px"
            limits = patch.pop(unit, limits)
            if patch:
                settings = gauge._settings()
                if "search_radius" in patch:
                    settings.pop("half_length", None)
                if "half_length" in patch:
                    settings.pop("search_radius", None)
                if isinstance(gauge, DistanceGauge):
                    for side in patch.keys() & settings.keys():
                        patch[side] = {**settings[side], **patch[side]}
                gauge = _restore_gauge(type(gauge).__name__, {**settings, **patch})
            result.add(name, gauge, **{unit: limits})
        if changes:
            raise ValueError(f"Unknown measurements: {sorted(changes)}")
        return result

    def _config(self):
        self.prepare()
        locator = None
        if self._locator is not None:
            locator = dict(kind=type(self._locator).__name__,
                           data=base64.b64encode(self._locator.serialize()).decode("ascii"))
        return dict(version=1, locator=locator, min_score=self._score,
                    checks=[dict(name=name, kind=type(gauge).__name__, settings=gauge._settings(),
                                 limits_px=limits) for name, gauge, limits in self._items])

    def save(self, path):
        """Save one self-contained task via a same-directory replacement."""
        _write_json(path, self._config(), replace=True)

    @classmethod
    def load(cls, path):
        return cls._from_config(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def _from_config(cls, config):
        if not isinstance(config, dict) or config.get("version") != 1:
            raise ValueError("Unsupported inspection format")
        try:
            locator = config["locator"]
            if locator is not None:
                locator = _MATCHERS[locator["kind"]].deserialize(base64.b64decode(locator["data"], validate=True))
            task = cls(locator, config["min_score"])
            for item in config["checks"]:
                gauge = _restore_gauge(item["kind"], item["settings"])
                key = "radius_px" if isinstance(gauge, CircleGauge) else "value_px"
                task.add(item["name"], gauge, **{key: item["limits_px"]})
            task.prepare()
            return task
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Invalid inspection config: {exc}") from exc
