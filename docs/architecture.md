# Architecture & Pipeline

Composat is organized as a Cargo workspace with three crates:

| Crate | Role |
| --- | --- |
| `composat` | Core library: readers, band store, geo/projections, resampler, recipe engine, modifiers, compositor, enhancer, and GeoTIFF/COG/PNG/WebP/NetCDF-4 writers. |
| `composat-cli` | Command-line binary (`composat`) for inspecting, listing, rendering, and verifying datasets. |
| `composat-py` | Optional PyO3 Python extension (built via `maturin`, excluded from the root Cargo workspace). |

## Rendering Pipeline

Every render flows through six stages:

1. **Discovery (`reader`)**: Inspects input files and parses metadata/headers without decompressing pixel payloads. Auto-detects Himawari AHI (HSD), GOES ABI (NetCDF-4), and Meteosat-12 FCI (NetCDF-4).
2. **Recipe Resolution (`recipe`)**: Resolves composite names, standard spectral aliases, per-sensor overrides, modifiers, and enhancement presets into a concrete `CompositeSpec`.
3. **Band Storage (`store`)**: Opens only required bands via `BandStore`, providing calibrated 16-bit lookup tables (`CalibrationLut`) and thread-safe rectangular reads.
4. **Scheduling (`scheduler`)**: Partitions the target `AreaDefinition` into tiles (or strips) and executes worker threads with Rayon, streaming finished blocks over a bounded channel to a dedicated writer thread.
5. **Resampling & Evaluation (`resample`, `geo`, `modifier`, `compositor`, `enhancer`)**: Maps target pixels to source coordinates (`nearest` or `bilinear`), computes solar/satellite viewing angles on a coarse grid, applies physical modifiers (SunZ, Rayleigh, NIR reflectance) and optional ratio sharpening, then stretches/packs pixels (`rgba8`, `rgb8`, `gray8`, or `float32`).
6. **Encoding (`writer`)**: Writes GeoTIFF / BigTIFF / COG, PNG, WebP, or NetCDF-4 atomically via a temporary file before rename.

## Storage & Memory Modes

`BandStore` adapts I/O to sensor format and memory constraints:

| Mode | Behavior | Best For |
| --- | --- | --- |
| `auto` | Uses `spill` for HSD and `chunk_cached` for HDF5/NetCDF-4 (ABI/FCI). | Default general use. |
| `streaming` | Zero-temp-file sequential strip decoding (native GEOS HSD only; implies `--layout stripped`). | Lowest disk and RAM footprint on native AHI full disk. |
| `spill` | Decompresses HSD segments once to temporary spill files and reads tile windows via random I/O. | Reprojection, cropping, or multi-composite batch renders on HSD. |
| `memory` | Keeps decompressed segments in RAM up to `--memory-limit`, spilling overflow to disk. | Fast batch renders with ample RAM. |
| `chunk_cached` | Single-flight LRU `SharedBlockCache` (default `512 MiB`) so concurrent tiles decompress each HDF5 chunk once. | GOES ABI and Meteosat-12 FCI NetCDF-4 datasets. |

When rendering multiple composites from the same `Scene`, `BandStore` is reused across renders so cached chunks and spilled segments are not decompressed twice.

## Geometry, Projections & Angles

- **Native GEOS (`geo::geos`)**: Pure-Rust geostationary projection supporting both `sweep=x` (GOES ABI) and `sweep=y` (Himawari AHI, Meteosat FCI), with ellipsoid visibility checks and CGMS/fixed-grid conversions.
- **Reprojection (`geo::projection`)**: Uses `proj4rs` for arbitrary PROJ4 strings and common EPSG shortcuts (`EPSG:4326`, `EPSG:3857` / `web_mercator`).
- **Angles (`geo::angles`)**: Computes solar zenith/azimuth and satellite viewing angles on a coarse tile grid with bilinear interpolation, falling back to exact per-pixel evaluation near the terminator or disk limb.

## Output Formats & COG Layout

Format is inferred from the output file extension (`.tif`/`.tiff`, `.png`, `.webp`, `.nc`/`.nc4`) or overridden via `--output-format` / `RenderOptions.output_format`. All writers persist output atomically through a temporary file in the target directory.

### GeoTIFF / BigTIFF / COG (`.tif` / `.tiff`)
- **Streaming write**: Tiles/strips are compressed and written incrementally as workers finish.
- **Compressions**: `deflate` (default), `zstd`, `lzw`, `none`. Applies TIFF horizontal differencing (`Predictor=2`) for 8-bit outputs and floating-point predictor (`Predictor=3`) for `float32`.
- **BigTIFF**: `auto` switches to 64-bit BigTIFF when uncompressed size exceeds `3.5 GB`; can be forced via `always` or `never`.
- **COG (`--cog`)**: Requires tiled layout. Spools compressed tiles, builds 2×2 downsampled overviews, and rewrites the final file with GDAL-compatible ghost header, IFDs before image data, and tiles ordered from coarsest overview to full resolution.

### PNG (`.png`)
- **Streaming write**: Streams sequential row strips (`O(width × strip_rows)` memory) with a bounded reorder buffer for out-of-order parallel workers.
- **Layout & formats**: Automatically normalizes tiled layouts to `stripped` (capped at `128` rows per strip). Supports `rgba8`, `rgb8`, and `gray8`; rejects `float32` and `--cog`.

### WebP (`.webp`)
- **Lossless encoding**: Backed by pure-Rust `image-webp`. Supports `rgba8` and `rgb8` only (rejects `gray8`, `float32`, and `--cog`).
- **Limits & memory**: Enforces the WebP specification maximum of `16,383 × 16,383` pixels. Does not stream to disk; buffers the full frame in memory and encodes once during `finish()`.

### NetCDF-4 (`.nc` / `.nc4`)
- **Pure-Rust HDF5 emission**: Written directly via `hdf5-writer` with standard HDF5 Dimension Scales (`CLASS`, `NAME`, `_Netcdf4Dimid`, `REFERENCE_LIST`, `DIMENSION_LIST`) and CF-1.8 / GDAL-compatible coordinate and grid-mapping metadata (`lat`/`lon` or `y`/`x`, scalar `crs` with `GeoTransform`, `proj4`, `crs_wkt`, and `spatial_ref`).
- **Layout & compression**: Stores `float32`/`gray8` as 2D `(y, x)` and `rgb8`/`rgba8` as planar 3D `(band, y, x)`. Uses HDF5 chunked storage aligned to `tile_size` / `stripped_rows` with `deflate` (+ `shuffle` for multi-byte types) or `none`; rejects `lzw`, `zstd`, and `--cog`.
- **No streaming disk writes**: NetCDF-4 output **does not support streaming to disk**. All tiles/strips are accumulated in memory and encoded as a complete HDF5 file during `finish()` (passing `--streaming` only streams HSD input decoding, not `.nc` output). For very large rasters under tight RAM budgets, crop with `--bbox`/`--extent` or downscale with `--resolution`, or write GeoTIFF/COG instead.
