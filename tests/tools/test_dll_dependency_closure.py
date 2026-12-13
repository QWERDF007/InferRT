"""Check the direct and delay-loaded DLLs of the shipped Windows components."""
import os
import struct
import sys
from pathlib import Path

import pytest

from tools.dependency_utils import read_cmake_cache_value

ROOT = Path(__file__).resolve().parents[2]
GPU = ("cudart", "nvml", "nvinfer", "faiss", "mkl")
BASELINE = ("opencv",) + GPU
SEARCH_LIBS = ("faiss", "mkl")
FORBIDDEN = {
    "core": BASELINE,
    "util": BASELINE,
    "ops": BASELINE,
    "vision": GPU,
    "cvcuda": ("nvinfer",) + SEARCH_LIBS,
    "model": SEARCH_LIBS + ("miniz", "safetensors", "torch", "libtorch", "c10", "python"),
    "engine": SEARCH_LIBS,
    "features": SEARCH_LIBS,
    "search": (),
}
if "INFERRT_PE_BIN_DIR" in os.environ:
    RUNTIME_DIRS = [Path(os.environ["INFERRT_PE_BIN_DIR"])]
else:
    build = ROOT / "build/full"
    build_bin = build / "bin"
    build_output = build_bin / "Release" if (build_bin / "Release").is_dir() else build_bin
    install_prefix = read_cmake_cache_value(build / "CMakeCache.txt", "CMAKE_INSTALL_PREFIX")
    RUNTIME_DIRS = [build_output] if build_output.is_dir() else []
    if install_prefix and (Path(install_prefix) / "bin").is_dir():
        RUNTIME_DIRS.append(Path(install_prefix) / "bin")


def imported_dlls(path: Path):
    data = path.read_bytes()
    pe, = struct.unpack_from("<I", data, 0x3c)
    assert data[pe:pe + 4] == b"PE\0\0", path
    count, = struct.unpack_from("<H", data, pe + 6)
    optional_size, = struct.unpack_from("<H", data, pe + 20)
    optional = pe + 24
    magic, = struct.unpack_from("<H", data, optional)
    directories = optional + {0x10b: 96, 0x20b: 112}[magic]
    directory_count, = struct.unpack_from("<I", data, directories - 4)
    sections = [struct.unpack_from("<IIII", data, optional + optional_size + 40 * i + 8)
                for i in range(count)]

    def offset(rva):
        for virtual_size, base, raw_size, raw in sections:
            if base <= rva < base + max(virtual_size, raw_size):
                return raw + rva - base
        raise ValueError(f"{path}: unmapped import address {rva:#x}")

    # Normal import descriptors: name at +12. Delay descriptors: name at +4.
    for index, stride, name_offset in ((1, 20, 12), (13, 32, 4)):
        if index >= directory_count:
            continue
        rva, = struct.unpack_from("<I", data, directories + index * 8)
        if rva:
            cursor = offset(rva)
            while any(data[cursor:cursor + stride]):
                name, = struct.unpack_from("<I", data, cursor + name_offset)
                start = offset(name)
                yield data[start:data.index(b"\0", start)].decode("ascii").lower()
                cursor += stride


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DLL import contract")
@pytest.mark.parametrize("directory", RUNTIME_DIRS, ids=str)
@pytest.mark.parametrize("component", FORBIDDEN)
def test_component_runtime_imports(directory, component):
    dll = directory / f"inferrt_{component}.dll"
    imports = set(imported_dlls(dll))
    assert imports, f"No imports decoded for {dll}"
    assert not (wrong := sorted(name for name in imports if name.startswith(FORBIDDEN[component]))), f"{dll}: {wrong}"
    if component == "vision":
        assert {name for name in imports if name.startswith("inferrt_")} == {"inferrt_core.dll"}


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DLL import contract")
@pytest.mark.parametrize("directory", RUNTIME_DIRS, ids=str)
def test_faiss_runtime_matches_cuda_package(directory):
    search = set(imported_dlls(directory / "inferrt_search.dll"))
    features = set(imported_dlls(directory / "inferrt_features.dll"))
    for name in sorted(lib for lib in search if lib.startswith("faiss")):
        dll = directory / name
        assert dll.is_file(), f"Missing search dependency: {dll}"
        deps = set(imported_dlls(dll))
        runtime = ("cudart64_", "cublas64_", "cublaslt64_", "mkl_", "libiomp")
        missing = sorted(dep for dep in deps if dep.startswith(runtime) and not (directory / dep).is_file())
        assert not missing, f"{dll} requires unpackaged libraries: {missing}"
        for prefix in ("cublas64_", "cublaslt64_", "cudart64_"):
            versions = {dep for dep in features | deps if dep.startswith(prefix)}
            assert len(versions) <= 1, f"Mixed CUDA libraries for {dll}: {versions}"
