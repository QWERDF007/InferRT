"""使用 Sphinx 环境端到端构建 InferRT 离线 HTML 手册的契约测试。"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import build_docs as docs  # noqa: E402


class SphinxDocumentationTests(unittest.TestCase):
    def test_end_to_end_sphinx_build_special_path_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            site = root / "中文 空格 #1"
            with patch.dict(
                os.environ,
                {
                    "PYTHONHOME": str(root / "absent"),
                    "PYTHONPATH": "bad",
                    "PYTHONNOUSERSITE": "1",
                },
            ):
                docs.build_docs(ROOT, ROOT / "docs/manual", site)

            self.assertEqual([], docs.verify_documentation_integrity(site))
            self.assertFalse((site / "_sources").exists())
            self.assertFalse((site / ".buildinfo").exists())
            self.assertGreater((site / "searchindex.js").stat().st_size, 0)

            index_html = (site / "index.html").read_text(encoding="utf-8")
            for needle in (
                "入门与总览",
                "核心概念与架构",
                "组件参考",
                "专题与模型指南",
                "示例与性能基准",
                "辅助与质量门禁",
                'href="components/core.html"',
            ):
                self.assertIn(needle, index_html)

            (site / "obsolete.html").write_text("obsolete", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                docs.build_docs(ROOT, ROOT / "docs/manual", site, python_exe=root / "missing-python")
            self.assertTrue((site / "obsolete.html").is_file())

            docs.build_docs(ROOT, ROOT / "docs/manual", site)
            self.assertFalse((site / "obsolete.html").exists())


if __name__ == "__main__":
    unittest.main()
