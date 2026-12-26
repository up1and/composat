from __future__ import annotations

import os
from typing import Sequence

PathLike = str | os.PathLike[str]

class ComposatError(RuntimeError): ...

def ahi_segments_for_bbox(bbox: Sequence[float]) -> list[int]: ...

def required_bands(
    composites: str | Sequence[str],
    *,
    sensor: str = "ahi",
    recipes: PathLike | None = None,
) -> list[str]: ...

class AreaDefinition:
    @staticmethod
    def from_proj4(
        name: str,
        proj: str,
        width: int,
        height: int,
        extent: Sequence[float],
    ) -> AreaDefinition: ...
    @staticmethod
    def from_lonlat_bbox(
        name: str,
        proj: str,
        bbox: Sequence[float],
        width: int,
        height: int,
    ) -> AreaDefinition: ...
    @staticmethod
    def from_lonlat_bbox_resolution(
        name: str,
        proj: str,
        bbox: Sequence[float],
        resolution_m: float,
    ) -> AreaDefinition: ...
    @property
    def name(self) -> str: ...
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def extent(self) -> list[float]: ...
    @property
    def pixel_size(self) -> tuple[float, float]: ...

class CompositeRequest:
    def __init__(
        self,
        composite: str,
        output_path: PathLike,
        *,
        target_area: AreaDefinition | None = None,
        enhancement: str | None = None,
    ) -> None: ...
    @property
    def composite(self) -> str: ...
    @property
    def output_path(self) -> str: ...
    @property
    def target_area(self) -> AreaDefinition | None: ...
    @property
    def enhancement(self) -> str | None: ...

class StoreStats:
    @property
    def segments_decompressed(self) -> int: ...
    @property
    def bytes_spilled(self) -> int: ...
    @property
    def bytes_in_memory(self) -> int: ...
    @property
    def lru_hits(self) -> int: ...
    @property
    def lru_misses(self) -> int: ...

class RenderReport:
    @property
    def composite(self) -> str: ...
    @property
    def output_path(self) -> str: ...
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    @property
    def is_bigtiff(self) -> bool: ...
    @property
    def overview_count(self) -> int: ...
    @property
    def tiles_written(self) -> int: ...
    @property
    def used_native_streaming(self) -> bool: ...
    @property
    def used_analytic_rayleigh(self) -> bool: ...
    @property
    def sharpened(self) -> bool: ...
    @property
    def elapsed_seconds(self) -> float: ...
    @property
    def store_stats(self) -> StoreStats: ...

class Scene:
    @staticmethod
    def open(
        path: PathLike,
        *,
        lut_dir: PathLike | None = None,
        recipes: PathLike | None = None,
        night_background: PathLike | None = None,
        store_mode: str = "auto",
        memory_mb: int | None = None,
        cache_dir: PathLike | None = None,
    ) -> Scene: ...
    @staticmethod
    def from_hsd_files(
        paths: Sequence[PathLike],
        *,
        lut_dir: PathLike | None = None,
        recipes: PathLike | None = None,
        night_background: PathLike | None = None,
        store_mode: str = "auto",
        memory_mb: int | None = None,
        cache_dir: PathLike | None = None,
    ) -> Scene: ...
    @staticmethod
    def from_abi_files(
        paths: Sequence[PathLike],
        *,
        lut_dir: PathLike | None = None,
        recipes: PathLike | None = None,
        night_background: PathLike | None = None,
        store_mode: str = "auto",
        memory_mb: int | None = None,
        cache_dir: PathLike | None = None,
    ) -> Scene: ...
    @staticmethod
    def from_fci_files(
        paths: Sequence[PathLike],
        *,
        lut_dir: PathLike | None = None,
        recipes: PathLike | None = None,
        night_background: PathLike | None = None,
        store_mode: str = "auto",
        memory_mb: int | None = None,
        cache_dir: PathLike | None = None,
    ) -> Scene: ...
    @property
    def sensor(self) -> str: ...
    @property
    def platform(self) -> str: ...
    @property
    def available_bands(self) -> list[str]: ...
    @property
    def composites(self) -> list[str]: ...
    @property
    def enhancements(self) -> list[str]: ...
    def render(
        self,
        composite: str,
        output_path: PathLike,
        *,
        target_area: AreaDefinition | None = None,
        enhancement: str | None = None,
        native_resolution_m: int | None = None,
        cog: bool = False,
        tile_size: int = 512,
        stripped_rows: int | None = None,
        compression: str = "deflate",
        format: str = "rgba8",
        nodata: int = 0,
        bigtiff: str = "auto",
        resample: str = "bilinear",
        calib: str = "nominal",
        rayleigh: str = "lut_required",
        allow_sharpen: bool = True,
        threads: int = 0,
    ) -> RenderReport: ...
    def render_many(
        self,
        requests: Sequence[CompositeRequest | tuple[str, PathLike]],
        *,
        target_area: AreaDefinition | None = None,
        native_resolution_m: int | None = None,
        cog: bool = False,
        tile_size: int = 512,
        stripped_rows: int | None = None,
        compression: str = "deflate",
        format: str = "rgba8",
        nodata: int = 0,
        bigtiff: str = "auto",
        resample: str = "bilinear",
        calib: str = "nominal",
        rayleigh: str = "lut_required",
        allow_sharpen: bool = True,
        threads: int = 0,
    ) -> list[RenderReport]: ...
    def clear_cache(self) -> None: ...
    def store_stats(self) -> StoreStats: ...
