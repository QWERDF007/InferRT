from __future__ import annotations

import os
from pathlib import Path

import pytest

from tools.dependency_utils import expand_dependency_pattern, link_file, load_dependencies, resolve_dependency_root


def test_copy_mode_replaces_existing_symlink(tmp_path):
    source = tmp_path / "source.dll"
    destination = tmp_path / "runtime.dll"
    source.write_bytes(b"runtime")

    try:
        os.symlink(source, destination)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symbolic links are unavailable: {exc}")

    link_file(source, destination, mode="copy")

    assert not destination.is_symlink()
    assert destination.read_bytes() == b"runtime"


def test_deploy_uses_linked_cudart_over_stale_toolkit_hint(tmp_path):
    dep = next(d for d in load_dependencies(Path(__file__).resolve().parents[2] / "tools/dependencies.json")
               if d["name"] == "cuda")
    (tmp_path / "CMakeCache.txt").write_text(
        f"CUDAToolkit_ROOT:PATH={tmp_path.as_posix()}/v11.8\n"
        f"CUDA_cudart_LIBRARY:FILEPATH={tmp_path.as_posix()}/v12.8/lib/x64/cudart.lib\n",
        encoding="utf-8")
    assert resolve_dependency_root(dep, tmp_path, platform="windows") == tmp_path / "v12.8"


def test_deploy_uses_cuda_selected_by_cmake(tmp_path, monkeypatch):
    manifest = Path(__file__).resolve().parents[2] / "tools/dependencies.json"
    dep = next(item for item in load_dependencies(manifest) if item["name"] == "cuda")
    toolkit = tmp_path / "v12.8"
    monkeypatch.setenv("CUDA_PATH", str(tmp_path / "v11.8"))
    (tmp_path / "CMakeCache.txt").write_text(
        f"INFERRT_CUDA_ROOT:PATH={toolkit.as_posix()}\n"
        f"CUDAToolkit_ROOT:PATH={toolkit.as_posix()}\n",
        encoding="utf-8",
    )
    assert resolve_dependency_root(dep, tmp_path, platform="windows") == toolkit


def test_manifest_default_precedes_stale_cmake_cache(tmp_path, monkeypatch):
    default_root = tmp_path / "default-opencv"
    stale_root = tmp_path / "stale-opencv"
    default_root.mkdir()
    stale_root.mkdir()

    build_dir = tmp_path / "build"
    build_dir.mkdir()
    (build_dir / "CMakeCache.txt").write_text(
        f"OpenCV_HOME:PATH={stale_root.as_posix()}\n",
        encoding="utf-8",
    )

    monkeypatch.delenv("OpenCV_HOME", raising=False)
    dependency = {
        "name": "opencv",
        "root": "OpenCV_HOME",
        "cmake": "cmake/ConfigOpenCV.cmake",
        "default": default_root.as_posix(),
    }

    assert resolve_dependency_root(dependency, build_dir, repo_root=tmp_path, platform="windows") == (
        default_root.resolve()
    )


@pytest.mark.parametrize(("name", "root"), [
    ("faiss", "Faiss_HOME"),
    ("faiss-mkl-runtime", "MKL_ROOT"),
    ("python-torch-zlib", "Python_ROOT_DIR"),
])
def test_deploy_uses_configured_sdk_even_when_defaults_exist(tmp_path, monkeypatch, name, root):
    manifest = Path(__file__).resolve().parents[2] / "tools/dependencies.json"
    dep = next(item for item in load_dependencies(manifest) if item["name"] == name)
    default = tmp_path / "other-sdk"
    default.mkdir()
    dep["default"] = default.as_posix()
    monkeypatch.setenv(root, default.as_posix())
    configured = tmp_path / "linked-sdk"
    configured.mkdir()
    marker = "PYTHON_ROOT" if root == "Python_ROOT_DIR" else root.upper()
    (tmp_path / "CMakeCache.txt").write_text(
        f"{root}:PATH={configured.as_posix()}\n"
        f"INFERRT_DEPENDENCY_{marker}_LAST_VALUE:INTERNAL={configured.as_posix()}\n",
        encoding="utf-8",
    )
    assert resolve_dependency_root(dep, tmp_path, platform="windows") == configured


def test_link_runtime_uses_selected_build_tree(tmp_path):
    import json
    import shutil
    import subprocess
    import sys

    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("link_dependencies.py", "dependency_utils.py"):
        shutil.copy(Path(__file__).resolve().parents[2] / "tools" / name, tools)
    (tmp_path / "assets").mkdir()
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "fixture.dll").write_bytes(b"runtime fixture")
    (tools / "dependencies.json").write_text(json.dumps({"dependencies": [{
        "name": "fixture", "root": str(runtime), "destinations": ["bin"],
        "windows": ["fixture.dll"], "linux": ["fixture.dll"], "macos": ["fixture.dll"],
    }]}), encoding="utf-8")
    build = tmp_path / "build" / "no-search"
    build.mkdir(parents=True)
    subprocess.run([sys.executable, str(tools / "link_dependencies.py"), "--build-dir", str(build),
                    "--mode", "copy"], cwd=tmp_path, check=True)
    assert (build / "bin/fixture.dll").read_bytes() == b"runtime fixture"
    assert not (tmp_path / "bin/fixture.dll").exists()


def test_cuda_glob_matches_cuda12_and_cuda13_layouts(tmp_path):
    cu12 = tmp_path / "cuda12"
    (cu12 / "bin").mkdir(parents=True)
    (cu12 / "bin" / "cudart64_12.dll").write_bytes(b"12")

    cu13 = tmp_path / "cuda13"
    (cu13 / "bin" / "x64").mkdir(parents=True)
    (cu13 / "bin" / "x64" / "cudart64_13.dll").write_bytes(b"13")

    assert expand_dependency_pattern(cu12, "bin/**/cudart64_*.dll") == [(cu12 / "bin" / "cudart64_12.dll").resolve()]
    assert expand_dependency_pattern(cu13, "bin/**/cudart64_*.dll") == [
        (cu13 / "bin" / "x64" / "cudart64_13.dll").resolve()
    ]


def test_package_runtime_dlls_strict_skips_optional_missing_cudnn(tmp_path, monkeypatch):
    import json
    from tools import package_runtime_dlls

    manifest = tmp_path / "dependencies.json"
    required_root = tmp_path / "req"
    required_root.mkdir()
    (required_root / "req.dll").write_bytes(b"req")

    manifest.write_text(json.dumps({
        "dependencies": [
            {
                "name": "required-dep",
                "requires": [],
                "cmake": "cmake/ConfigCUDA.cmake",
                "root": "REQ_ROOT",
                "default": str(required_root),
                "destinations": ["bin"],
                "windows": ["req.dll"],
                "linux": ["req.dll"],
                "macos": ["req.dll"],
            },
            {
                "name": "cudnn",
                "requires": [],
                "optional": True,
                "cmake": "cmake/ConfigCUDA.cmake",
                "root": "MISSING_CUDNN_ROOT",
                "destinations": ["bin"],
                "windows": ["bin/**/cudnn*.dll", "cudnn*.dll"],
                "linux": ["lib/libcudnn*.so*"],
                "macos": ["lib/libcudnn*.dylib"],
            },
        ]
    }), encoding="utf-8")

    monkeypatch.delenv("MISSING_CUDNN_ROOT", raising=False)
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    (build_dir / "CMakeCache.txt").write_text("", encoding="utf-8")

    files = package_runtime_dlls.dependency_files(build_dir, manifest, "Release", strict=True)
    assert files == [(required_root / "req.dll").resolve()]

    # Required missing root still fails under strict=True.
    manifest_missing_req = tmp_path / "dependencies_missing_req.json"
    manifest_missing_req.write_text(json.dumps({
        "dependencies": [
            {
                "name": "required-missing",
                "requires": [],
                "cmake": "cmake/ConfigCUDA.cmake",
                "root": "MISSING_REQ_ROOT",
                "destinations": ["bin"],
                "windows": ["missing.dll"],
                "linux": ["missing.so"],
                "macos": ["missing.dylib"],
            }
        ]
    }), encoding="utf-8")
    with pytest.raises(RuntimeError, match="required-missing"):
        package_runtime_dlls.dependency_files(build_dir, manifest_missing_req, "Release", strict=True)
