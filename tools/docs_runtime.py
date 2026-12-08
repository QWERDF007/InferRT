"""InferRT 离线文档构建运行时与原子发布辅助模块。"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def sanitized_python_env() -> dict[str, str]:
    """清理干扰外部文档环境的 PYTHON* 环境变量。"""
    return {
        k: v
        for k, v in os.environ.items()
        if k.upper() not in {"PYTHONHOME", "PYTHONPATH", "PYTHONNOUSERSITE"}
    }


def resolve_docs_python(explicit: str | Path | None = None) -> Path:
    """解析包含 Sphinx、myst-parser、furo 与 jieba 的 Python 解释器。"""
    selected = str(explicit) if explicit is not None else os.environ.get("INFERRT_DOCS_PYTHON")
    candidates = (
        [selected]
        if selected is not None
        else [sys.executable, shutil.which("python"), shutil.which("python3")]
    )
    for candidate in dict.fromkeys(candidates):
        if not candidate:
            continue
        try:
            probe = subprocess.run(
                [str(candidate), "-B", "-c", "import sphinx,myst_parser,furo,jieba"],
                env=sanitized_python_env(),
                capture_output=True,
            )
            if probe.returncode == 0:
                return Path(shutil.which(str(candidate)) or candidate).resolve()
        except OSError:
            pass
    raise RuntimeError(
        f"文档 Python 不可用：{selected or candidates}。请在所选环境安装 docs/requirements.txt。"
    )


def compile_html(
    source: Path,
    target: Path,
    python_exe: str | Path | None,
    cache: Path,
    version: str | None = None,
) -> None:
    """使用 Sphinx 将 MyST Markdown 编译为严格无警告的离线 HTML 站点。"""
    command = [
        str(resolve_docs_python(python_exe)),
        "-B",
        "-m",
        "sphinx",
        "-q",
        "-b",
        "html",
        "-W",
        "--keep-going",
        "-d",
        str(cache),
    ]
    if version:
        command.extend(["-D", f"version={version}", "-D", f"release={version}"])
    command.extend([str(source), str(target)])
    subprocess.run(command, env=sanitized_python_env(), check=True)
    (target / ".buildinfo").unlink(missing_ok=True)


def publish_html(output: str | Path, builder) -> Path:
    """使用 .documentation-output 哨兵校验目录所有权并原子发布离线站点。"""
    output = Path(output).absolute()
    if output.is_symlink() or (
        output.exists()
        and (
            not output.is_dir()
            or (any(output.iterdir()) and not (output / ".documentation-output").is_file())
        )
    ):
        raise RuntimeError(f"输出目录不属于文档构建器：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".manual-", dir=output.parent) as temp:
        work = Path(temp)
        site = work / "html"
        builder(work, site)
        (site / ".documentation-output").touch()
        old = work / "previous"
        if output.exists():
            output.rename(old)
        try:
            site.rename(output)
        except OSError:
            if old.exists():
                old.rename(output)
            raise
    return output
