from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.dependency_utils import resolve_dependency_root
from tools.package_runtime_dlls import (
    copy_runtime_files,
    default_install_dir,
    dependency_files,
    project_runtime_files,
)


def write_cache(build_dir: Path, **values: str) -> None:
    build_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"{key}:BOOL={value}" for key, value in values.items()]
    (build_dir / "CMakeCache.txt").write_text("\n".join(lines), encoding="utf-8")


def test_disabled_dependency_is_not_required(tmp_path):
    build_dir = tmp_path / "build"
    root = tmp_path / "optional"
    root.mkdir()
    (root / "optional.dll").write_bytes(b"optional")
    write_cache(build_dir, INFERRT_BUILD_ONNX="OFF")
    manifest = tmp_path / "dependencies.json"
    manifest.write_text(
        json.dumps({"dependencies": [
            {"name": "optional", "requires": ["INFERRT_BUILD_ONNX"], "root": root.as_posix(), "windows": ["optional.dll"]},
        ]}),
        encoding="utf-8",
    )

    assert dependency_files(build_dir, manifest, "Release", strict=True) == []


def test_graph_only_deployment_uses_selected_ort_without_cuda_providers(tmp_path, monkeypatch):
    build_dir = tmp_path / "build"
    root = tmp_path / "ort"
    (root / "lib").mkdir(parents=True)
    for name in ("onnxruntime", "onnxruntime_providers_cuda", "onnxruntime_providers_tensorrt"):
        (root / "lib" / f"{name}.dll").touch()
    write_cache(build_dir, ONNXRUNTIME_ROOT=root.as_posix(), INFERRT_BUILD_ONNX="ON",
                INFERRT_ENABLE_CUDA="OFF", INFERRT_BUILD_TENSORRT="OFF", INFERRT_ENABLE_OPENCV="OFF",
                INFERRT_BUILD_OPENVINO="OFF", INFERRT_BUILD_SEARCH="OFF", INFERRT_ENABLE_ROI_FP8="OFF")
    monkeypatch.setenv("ONNXRUNTIME_ROOT", str(tmp_path / "wrong-sdk"))
    monkeypatch.setattr("tools.package_runtime_dlls.platform_key", lambda: "windows")
    manifest = Path(__file__).parents[2] / "tools" / "dependencies.json"
    assert dependency_files(build_dir, manifest, "Release", strict=True) == [root / "lib" / "onnxruntime.dll"]


def test_strict_mode_rejects_missing_wildcard(tmp_path):
    build_dir = tmp_path / "build"
    root = tmp_path / "runtime"
    root.mkdir()
    write_cache(build_dir, INFERRT_ENABLE_CUDA="ON")
    manifest = tmp_path / "dependencies.json"
    manifest.write_text(
        json.dumps({"dependencies": [
            {"name": "runtime", "root": root.as_posix(), "windows": ["missing-*.dll"]},
        ]}),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="matched no files"):
        dependency_files(build_dir, manifest, "Release", strict=True)


def test_copy_runtime_files_rejects_same_name_from_different_sources(tmp_path):
    first = tmp_path / "first" / "runtime.dll"
    second = tmp_path / "second" / "runtime.dll"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_bytes(b"first")
    second.write_bytes(b"second")

    with pytest.raises(RuntimeError, match="name collision"):
        copy_runtime_files([first, second], tmp_path / "bin")


def test_strict_mode_rejects_missing_project_output(tmp_path):
    with pytest.raises(RuntimeError, match="project runtime output directory is missing"):
        project_runtime_files(tmp_path / "build", "Release", strict=True)


def test_project_runtime_files_filters_python_abi_from_cmake_cache(tmp_path):
    build_dir = tmp_path / "build"
    output_dir = build_dir / "bin"
    output_dir.mkdir(parents=True)
    (output_dir / "inferrt_model_py.cp312-win_amd64.pyd").write_bytes(b"py312")
    (output_dir / "inferrt_model_py.cp39-win_amd64.pyd").write_bytes(b"py39")
    (build_dir / "CMakeCache.txt").write_text(
        "PYTHON_MODULE_EXTENSION:INTERNAL=.cp312-win_amd64.pyd\n",
        encoding="utf-8",
    )

    files = project_runtime_files(build_dir, "Release", strict=True)

    assert [path.name for path in files] == ["inferrt_model_py.cp312-win_amd64.pyd"]


def test_platform_specific_dependency_root_is_used(tmp_path):
    runtime_root = tmp_path / "opencv-bin"
    runtime_root.mkdir()
    dependency = {
        "root": str(tmp_path / "wrong-root"),
        "windows_root": runtime_root.as_posix(),
    }

    assert resolve_dependency_root(
        dependency,
        tmp_path / "build",
        platform="windows",
    ) == runtime_root.resolve()


def test_platform_specific_cache_root_precedes_generic_manifest_default(tmp_path):
    runtime_root = tmp_path / "opencv-bin"
    runtime_root.mkdir()
    generic_root = tmp_path / "opencv-root"
    generic_root.mkdir()
    build_dir = tmp_path / "build"
    write_cache(build_dir, OpenCV_BIN_DIR=runtime_root.as_posix())

    dependency = {
        "root": "OpenCV_HOME",
        "windows_root": "OpenCV_BIN_DIR",
        "cmake": "cmake/ConfigOpenCV.cmake",
        "default": generic_root.as_posix(),
    }

    assert resolve_dependency_root(
        dependency,
        build_dir,
        platform="windows",
    ) == runtime_root.resolve()


def test_manifest_default_precedes_unexpanded_cmake_root(tmp_path, monkeypatch):
    default_root = tmp_path / "mkl"
    default_root.mkdir()
    cmake_dir = tmp_path / "cmake"
    cmake_dir.mkdir()
    (cmake_dir / "ConfigFaiss.cmake").write_text(
        'set(MKL_ROOT "$ENV{MKL_ROOT}" CACHE PATH "Intel MKL installation root")\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("MKL_ROOT", raising=False)
    monkeypatch.delenv("MKLROOT", raising=False)

    dependency = {
        "root": "MKL_ROOT",
        "cmake": "cmake/ConfigFaiss.cmake",
        "default": default_root.as_posix(),
    }

    assert resolve_dependency_root(
        dependency,
        tmp_path / "build",
        repo_root=tmp_path,
        platform="windows",
    ) == default_root.resolve()


def test_default_install_dir_uses_cmake_prefix(tmp_path):
    build_dir = tmp_path / "build"
    install_dir = tmp_path / "custom-install"
    build_dir.mkdir()
    (build_dir / "CMakeCache.txt").write_text(
        f"CMAKE_INSTALL_PREFIX:PATH={install_dir.as_posix()}\n",
        encoding="utf-8",
    )

    assert default_install_dir(build_dir) == install_dir.resolve()


def test_default_install_dir_requires_configured_prefix(tmp_path):
    with pytest.raises(RuntimeError, match="CMAKE_INSTALL_PREFIX"):
        default_install_dir(tmp_path / "build")
