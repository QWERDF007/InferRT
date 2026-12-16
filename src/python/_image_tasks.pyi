"""Synchronous image tasks shared by CPU and accelerated packages."""
from collections.abc import Sequence
from os import PathLike
from typing import Any, Final, Generic, Literal, TypeVar, overload

import numpy as np
from numpy.typing import NDArray

_Image = NDArray[np.uint8]
_Size = tuple[int, int]
_T = TypeVar("_T")
_S = TypeVar("_S")

class ModelPrecision:
    FP32: Final[ModelPrecision]
    FP16: Final[ModelPrecision]
    FP8: Final[ModelPrecision]

class InferRTError(Exception): ...

tensorrt_enabled: Final[bool]
onnxruntime_enabled: Final[bool]
openvino_enabled: Final[bool]

class Classification:
    class_id: Final[int]
    label: Final[str]
    logit: Final[float]
    score: Final[float]

class Detection:
    class_id: Final[int]
    label: Final[str]
    score: Final[float]
    box: Final[tuple[float, float, float, float]]

class Instance(Detection):
    @property
    def mask(self) -> _Image: ...

class _ImageTask:
    @property
    def input_size(self) -> _Size: ...
    @property
    def execution_summary(self) -> dict[str, Any]: ...
    def explain(self) -> str: ...

class Classifier(_ImageTask):
    @classmethod
    def load(cls: type[_S], path: str, *, runtime: str = ..., model: str = ..., labels: Sequence[str] = ...,
             input_size: _Size | None = ..., classes: int = ..., max_batch: int = ...,
             precision: ModelPrecision | None = ..., strict_precision: bool = ...) -> _S: ...
    def __call__(self, image: _Image, *, top_k: int = ..., copy: bool = ...) -> list[Classification]: ...
    def batch(self, images: Sequence[_Image], *, top_k: int = ..., copy: bool = ...) -> list[list[Classification]]: ...

class _DetectionTask(_ImageTask, Generic[_T]):
    def __call__(self, image: _Image, *, min_score: float | None = ..., copy: bool = ...) -> list[_T]: ...
    def batch(self, images: Sequence[_Image], *, min_score: float | None = ..., copy: bool = ...) -> list[list[_T]]: ...

class Detector(_DetectionTask[Detection]):
    @classmethod
    def load(cls: type[_S], path: str, *, runtime: str = ..., model: str = ..., labels: Sequence[str] = ...,
             min_score: float = ..., nms_threshold: float = ..., max_detections: int = ...,
             input_size: _Size | None = ..., classes: int = ..., max_batch: int = ...,
             precision: ModelPrecision | None = ..., strict_precision: bool = ...) -> _S: ...

class InstanceSegmenter(_DetectionTask[Instance]):
    @classmethod
    def load(cls: type[_S], path: str, *, runtime: str = ..., model: str = ..., labels: Sequence[str] = ...,
             min_score: float = ..., nms_threshold: float = ..., max_instances: int = ...,
             input_size: _Size | None = ..., classes: int = ..., max_batch: int = ...,
             mask_threshold: float = ..., precision: ModelPrecision | None = ..., strict_precision: bool = ...) -> _S: ...

_Features = NDArray[np.float32]
_Region = tuple[float, float, float, float] | Sequence[tuple[float, float]]
_Frame = tuple[_Image, Sequence[_Region]]

class _Encoder(_ImageTask):
    feature: Final[str]
    feature_dim: Final[int]
    feature_shape: Final[tuple[int, ...]]
    max_batch: Final[int]
    def __call__(self, image: _Image, *, raw: bool = ..., copy: bool = ...) -> _Features: ...
    def batch(self, images: Sequence[_Image], *, raw: bool = ..., copy: bool = ...) -> _Features: ...

class Encoder(_Encoder):
    @staticmethod
    def load(weights: PathLike[str] | str | bytes, *, model: str, feature: str = ..., runtime: str = ...,
             max_batch: int = ..., preprocess: str = ..., precision: ModelPrecision = ...) -> Encoder: ...

class RoiFrameFeatures:
    features: Final[_Features]
    indices: Final[list[int]]
    errors: Final[dict[int, str]]

class RoiFeatureWorkStats:
    decoded_images: Final[int]
    encoded_views: Final[int]
    forward_batches: Final[int]

class RoiViewTrace:
    frame: Final[int]
    region: Final[int]
    view: Final[int]
    crop: Final[tuple[int, int, int, int]]
    placement: Final[tuple[int, int, int, int]]

class RoiEncodingTrace:
    plan: Final[str]
    frames: Final[list[RoiFrameFeatures]]
    batches: Final[list[list[RoiViewTrace]]]
    uploaded_frames: Final[list[int]]

class RoiEncoder:
    feature_dim: Final[int]
    @property
    def execution_summary(self) -> dict[str, Any]: ...
    @staticmethod
    def load(weights: PathLike[str] | str, *, model: str = ..., runtime: str = ..., max_batch: int = ...,
             preprocess: str = ..., max_detail_views: int = ..., patch_size: int = ...) -> RoiEncoder: ...
    def explain(self) -> str: ...
    def stats(self) -> RoiFeatureWorkStats: ...
    def trace(self, frames: Sequence[_Frame], *, copy: bool = ...) -> RoiEncodingTrace: ...
    @overload
    def batch(self, frames: Sequence[_Frame], *, return_details: Literal[False] = ..., copy: bool = ...) -> list[_Features]: ...
    @overload
    def batch(self, frames: Sequence[_Frame], *, return_details: Literal[True], copy: bool = ...) -> list[RoiFrameFeatures]: ...
    @overload
    def __call__(self, image: _Image, regions: Sequence[_Region], *, return_details: Literal[False] = ..., copy: bool = ...) -> _Features: ...
    @overload
    def __call__(self, image: _Image, regions: Sequence[_Region], *, return_details: Literal[True], copy: bool = ...) -> RoiFrameFeatures: ...
