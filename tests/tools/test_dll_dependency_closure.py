"""Check the direct and delay-loaded DLLs of the shipped Windows components."""
import os
import struct
import subprocess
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


_SYSTEM_DLL_PREFIXES = (
    "api-ms-win-",
    "ext-ms-win-",
    "msvc",
    "vcruntime",
    "ucrtbase",
    "concrt",
    "vcomp",
)
_SYSTEM_DLL_NAMES = {
    "kernel32.dll",
    "user32.dll",
    "gdi32.dll",
    "winspool.drv",
    "shell32.dll",
    "ole32.dll",
    "oleaut32.dll",
    "uuid.dll",
    "comdlg32.dll",
    "advapi32.dll",
    "ws2_32.dll",
    "shlwapi.dll",
    "psapi.dll",
    "dbghelp.dll",
    "bcrypt.dll",
    "crypt32.dll",
    "secur32.dll",
    "winmm.dll",
    "version.dll",
    "cfgmgr32.dll",
    "setupapi.dll",
    "rpcrt4.dll",
    "ntdll.dll",
    "imm32.dll",
    "iphlpapi.dll",
    "userenv.dll",
    "powrprof.dll",
    "netapi32.dll",
    "wtsapi32.dll",
    "mpr.dll",
    "nvcuda.dll",
    "nvml.dll",
    "nvapi64.dll",
}


def _is_windows_system_or_driver_dll(name: str) -> bool:
    lower = name.lower()
    if lower in _SYSTEM_DLL_NAMES or lower.startswith(_SYSTEM_DLL_PREFIXES):
        return True
    system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    return (system_root / "System32" / name).is_file()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DLL import contract")
@pytest.mark.parametrize("directory", RUNTIME_DIRS, ids=str)
def test_component_transitive_dll_closure(directory):
    """P0-8: recursively verify non-system direct & delay-loaded transitive DLLs exist in runtime dir."""
    queue = sorted(directory.glob("inferrt_*.dll"))
    assert queue, f"No inferrt_*.dll found in {directory}"
    visited: set[str] = set()
    missing: list[str] = []

    while queue:
        current = queue.pop(0)
        key = current.name.lower()
        if key in visited:
            continue
        visited.add(key)
        for dep_name in imported_dlls(current):
            dep_lower = dep_name.lower()
            if _is_windows_system_or_driver_dll(dep_lower):
                continue
            candidate = directory / dep_name
            if not candidate.is_file():
                missing.append(f"{current.name} -> {dep_name}")
            elif dep_lower not in visited:
                queue.append(candidate)

    assert not missing, f"Missing transitive non-system DLLs in {directory}: {missing}"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows isolated PATH contract")
def test_isolated_path_installed_sample_runs():
    """P0-8: execute installed sample under isolated PATH containing only SDK bin + System32."""
    install_dirs = [d for d in RUNTIME_DIRS if "sdk" in str(d).lower() or "install" in str(d).lower()]
    if not install_dirs:
        install_dirs = RUNTIME_DIRS[1:]
    if not install_dirs:
        pytest.skip("No installed SDK bin directory configured for isolated PATH test")

    install_bin = install_dirs[-1]
    sample_candidates = [
        install_bin / "version.exe",
        install_bin / "inferrt_sample_version.exe",
        install_bin / "roi_search.exe",
    ]
    executable = next((p for p in sample_candidates if p.is_file()), None)
    assert executable is not None, f"No installed sample executable found in {install_bin}"

    system_root = os.environ.get("SystemRoot", r"C:\Windows")
    isolated_env = {
        "PATH": f"{install_bin};{system_root}\\System32",
        "SystemRoot": system_root,
        "TEMP": os.environ.get("TEMP", str(install_bin)),
        "TMP": os.environ.get("TMP", str(install_bin)),
    }
    args = [str(executable)]
    if executable.name == "roi_search.exe":
        args.append("--help")
    result = subprocess.run(args, env=isolated_env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, f"{executable} failed in isolated PATH:\n{result.stdout}\n{result.stderr}"
