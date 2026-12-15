"""Types for TensorRT and CUDA-only model and gallery exports."""
from collections.abc import Sequence
from os import PathLike
from typing import Any, Final

from ._streams import _Image

# Other extension exports remain dynamically typed until their contracts are added.
def __getattr__(name: str) -> Any: ...

class RegionStatus:
    Completed: Final[RegionStatus]
    Incomplete: Final[RegionStatus]
    TimedOut: Final[RegionStatus]
    Cancelled: Final[RegionStatus]
    Failed: Final[RegionStatus]

class RegionHit:
    image_id: Final[int]
    bbox: Final[tuple[float, float, float, float]]
    score: Final[float]

class RegionQuery: ...

class RegionResponse:
    status: Final[RegionStatus]
    message: Final[str]
    results: Final[list[RegionHit]]
    def to_json(self) -> str: ...

_Path = PathLike[str] | str

class RegionGallery:
    @staticmethod
    def build(weights: _Path, profile: str, images: dict[int, _Path], index: _Path) -> RegionGallery: ...
    @staticmethod
    def open(weights: _Path, profile: str, images: dict[int, _Path], index: _Path) -> RegionGallery: ...
    def __len__(self) -> int: ...
    def encode(self, image: _Image, *, roi: tuple[float, float, float, float], copy: bool = ...) -> RegionQuery: ...
    def find(self, query: RegionQuery, *, top_k: int = ..., source_id: int = ..., exclude: str = ...,
             deadline_ms: int = ...) -> RegionResponse: ...

class PatchHit:
    roi_id: Final[int]
    score: Final[float]

class PatchQuery: ...

class PatchGallery:
    def __init__(self, weights: _Path, method: str) -> None: ...
    def add(self, image: _Image, boxes: Sequence[tuple[float, float, float, float]], ids: Sequence[int]) -> None: ...
    def encode(self, image: _Image, boxes: Sequence[tuple[float, float, float, float]]) -> PatchQuery: ...
    def search(self, query: PatchQuery, top_k: int = ...) -> list[list[PatchHit]]: ...
    def save(self, path: _Path) -> None: ...
    def load(self, path: _Path) -> None: ...
