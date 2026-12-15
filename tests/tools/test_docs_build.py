"""纯标准库、零 skip 的 InferRT 文档同步、模型提取与离线完整性门禁测试。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import build_docs as docs  # noqa: E402
from docs_runtime import publish_html  # noqa: E402


class DocumentationToolingTests(unittest.TestCase):
    def test_check_sync_matches_repository_ssot(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            staged_dir = Path(folder) / "staged"
            staged = docs.stage_manual(ROOT, ROOT / "docs/manual", staged_dir)
            self.assertEqual(len(staged["components"]), 11)
            self.assertIn("task", {c["id"] for c in staged["components"]})
            closures = docs.parse_component_closure(ROOT)
            self.assertEqual(
                closures["task"]["closure"],
                ["core", "util", "ops", "cvcuda", "model", "engine", "features", "search", "task"],
            )
            self.assertGreaterEqual(staged["model_count"], 156)
            samples = (staged_dir / "samples/index.md").read_text(encoding="utf-8")
            targets = re.findall(r"^\|\s*`(inferrt_sample_\w+)`", samples, re.MULTILINE)
            registered = [s["target"] for s in docs.parse_samples(ROOT)]
            self.assertEqual(staged["sample_count"], len(targets))
            self.assertCountEqual(targets, set(registered))
            self.assertIn("inferrt_sample_graph", targets)
            self.assertIn("inferrt_sample_detection_stream", targets)
            presets = {p["name"]: p["cacheVariables"] for p in docs.parse_presets(ROOT)}
            self.assertEqual(staged["preset_count"], len(presets))
            self.assertTrue({"core-only", "cpu-vision", "cpu-ort", "cpu-openvino", "cpu-search",
                             "cuda", "full"} <= presets.keys())
            self.assertEqual(presets["cpu-search"]["INFERRT_ENABLE_OPENCV"], "ON")
            self.assertEqual(presets["cpu-search"]["INFERRT_ENABLE_CUDA"], "OFF")
            for md in staged_dir.rglob("*.md"):
                text = md.read_text(encoding="utf-8")
                self.assertNotIn("<!-- AUTO_", text, f"unexpanded marker in {md}")
                self.assertNotIn("\u00b7", text, f"illegal U+00B7 in {md}")

    def test_registered_models_complete_extraction(self) -> None:
        models = docs.parse_registered_models(ROOT)
        reg_count = 0
        for cpp in (ROOT / "src/model/priv").glob("*.cpp"):
            text = cpp.read_text(encoding="utf-8")
            reg_count += len(re.findall(r"^\s*INFERRT_REGISTER_MODEL\s*\(", text, re.M))
        self.assertEqual(len(models), reg_count)
        keys = [m["key"] for m in models]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(all(keys))
        self.assertEqual({m["family"] for m in models}, set(docs.FAMILY_META.keys()))
        aliases = {m["key"]: m["alias_of"] for m in models}
        self.assertEqual(aliases["sam2"], "sam2_hiera_large")
        self.assertEqual(aliases["yolov8-seg"], "yolov8n_seg")
        self.assertIsNone(aliases["vit_small_patch16_dinov3"])
        for target in filter(None, aliases.values()):
            self.assertIsNone(aliases[target])

    def test_source_drift_fails_fast(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            manual = Path(folder) / "manual"
            shutil.copytree(ROOT / "docs/manual", manual)
            cases = [
                ("components/core.md", None),
                ("components/extra.md", "# Extra\n<!-- AUTO_COMPONENT_SPEC -->\n"),
                ("index.md", "# Missing marker\n"),
                ("components/index.md", "<!-- AUTO_COMPONENT_OVERVIEW -->\n<!-- AUTO_COMPONENT_OVERVIEW -->\n"),
                ("getting_started/quickstart.md", "<!-- AUTO_UNKNOWN -->\n"),
                ("getting_started/quickstart.md", "![bad](../_images/nonexistent.svg)\n"),
            ]
            for rel, replacement in cases:
                with self.subTest(rel=rel, replacement=replacement):
                    page = manual / rel
                    original = page.read_bytes() if page.exists() else None
                    if replacement is None:
                        page.unlink()
                    else:
                        page.write_text(replacement, encoding="utf-8")
                    with self.assertRaises(docs.DocumentationError):
                        docs.stage_manual(ROOT, manual, Path(folder) / "out")
                    if original is None:
                        page.unlink(missing_ok=True)
                    else:
                        page.write_bytes(original)

    def test_docs_integrity_rejects_violations(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            site = root / "site"
            (site / "components").mkdir(parents=True)
            header_bytes = b"#pragma once\n"
            header_sha = hashlib.sha256(header_bytes).hexdigest()

            install = root / "install"
            inc_core = install / "include/inferrt/core"
            inc_core.mkdir(parents=True)
            (inc_core / "Tensor.hpp").write_bytes(header_bytes)
            inc_core.with_suffix(".hpp").write_bytes(header_bytes)
            (inc_core / "Export.h").write_text("// generated\n", encoding="utf-8")
            (inc_core / "VersionDef.h").write_text("// generated\n", encoding="utf-8")

            manifest = {
                "schema_version": 1,
                "product": "InferRT",
                "version": "0.4.0",
                "entry": "index.html",
                "search_page": "search.html",
                "component_doc_url_pattern": "components/{component_id}.html",
                "components": {
                    "core": {
                        "title": "核心契约",
                        "url": "components/core.html",
                        "headers": [
                            {"kind": "public_header", "rel_path": "inferrt/core.hpp", "sha256": header_sha},
                            {"kind": "public_header", "rel_path": "inferrt/core/Tensor.hpp", "sha256": header_sha}
                        ],
                    }
                },
            }
            (site / "doc_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            (site / "index.html").write_text('<html id="top"><body><a href="components/core.html">core</a></body></html>', encoding="utf-8")
            (site / "search.html").write_text("<html><body>search</body></html>", encoding="utf-8")
            (site / "searchindex.js").write_text("Search.setIndex({});", encoding="utf-8")
            (site / "components/core.html").write_text("<html><body>core</body></html>", encoding="utf-8")

            self.assertEqual([], docs.verify_documentation_integrity(site, install_dir=install))

            inventory = install / "share/InferRT/components.json"
            inventory.parent.mkdir(parents=True)
            inventory.write_text('{"core":["Missing.hpp"]}', encoding="utf-8")
            self.assertTrue(docs.verify_documentation_integrity(site, install_dir=install))
            inventory.write_text('{"core":["Tensor.hpp"]}', encoding="utf-8")
            self.assertEqual([], docs.verify_documentation_integrity(site, install_dir=install))

            # 注入多种合规违例
            (site / "_sources").mkdir()
            (site / "leak.md").write_text("# leak\n", encoding="utf-8")
            (site / "bad.css").write_text('@import "https://example.invalid/style.css";', encoding="utf-8")
            (site / "broken.html").write_text(
                '<!-- AUTO_LEFT --><body>'
                'bad\u00b7dot'
                '<a href="absent.html">1</a>'
                '<a href="index.html#missing-anchor">2</a>'
                '<img srcset="//example.invalid/img.png 1x">'
                "</body>",
                encoding="utf-8",
            )
            (inc_core / "Tensor.hpp").write_bytes(b"// changed\n")
            (site / "components/core.html").unlink()

            report = "\n".join(docs.verify_documentation_integrity(site, install_dir=install))
            for issue in (
                "_sources",
                "leak.md",
                "style.css",
                "未展开占位符",
                "U+00B7",
                "absent.html",
                "missing-anchor",
                "img.png",
                "组件页缺失",
                "摘要漂移",
            ):
                self.assertIn(issue, report)

    def test_publish_html_ownership_and_rollback(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            foreign = root / "foreign"
            foreign.mkdir()
            (foreign / "keep.txt").write_text("user", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                publish_html(foreign, lambda _w, s: s.mkdir())
            self.assertEqual((foreign / "keep.txt").read_text(encoding="utf-8"), "user")

            owned = root / "owned"
            owned.mkdir()
            (owned / ".documentation-output").touch()
            (owned / "obsolete.html").write_text("old", encoding="utf-8")

            def fail_builder(_w: Path, _s: Path) -> None:
                raise RuntimeError("boom")

            with self.assertRaises(RuntimeError):
                publish_html(owned, fail_builder)
            self.assertTrue((owned / "obsolete.html").is_file())

            def ok_builder(_w: Path, site: Path) -> None:
                site.mkdir(parents=True)
                (site / "index.html").write_text("new", encoding="utf-8")

            publish_html(owned, ok_builder)
            self.assertFalse((owned / "obsolete.html").exists())
            self.assertEqual((owned / "index.html").read_text(encoding="utf-8"), "new")


if __name__ == "__main__":
    unittest.main()
