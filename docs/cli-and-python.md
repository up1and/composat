# CLI, Rust & Python Reference

## CLI (`composat`)

### Subcommands

| Command | Purpose |
| --- | --- |
| `composat inspect -i <path>` | Inspect a dataset directory or single `.DAT`/`.DAT.bz2`/`.nc`/`.HDF` file without decompressing pixel payloads (lists available resolutions for multi-resolution sensors). |
| `composat list-composites --sensor <ahi\|abi\|fci\|agri> [--recipe <file>]` | List available composites and their resolved bands for a sensor. |
| `composat list-enhancements [--recipe <file>]` | List built-in and custom enhancement presets. |
| `composat render -i <dir> -c <list> ...` | Render one or more composites/bands to GeoTIFF/COG, PNG, WebP, or NetCDF-4. |
| `composat verify-read -i <dir> -b <band> [--resolution <m>] [...]` | Benchmark single-band read/calibration throughput and cache stats across store modes. |
| `composat verify-geo -i <dir> [--resolution <m>] [...]` | Verify GEOS projection round-trip accuracy, viewing angles, and tiled resampling. |

### Common `render` Examples

```bash
# Single composite (native GEOS)
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ -c dust -o output/dust.tif

# Batch render (fused pass sharing BandStore, coordinate maps, and angles)
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c airmass,dust,ash,night_microphysics --out-dir output/

# Persistent mmap cache for fast hot re-renders across runs
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c airmass,dust --cache-dir ./band-cache --out-dir output/

# Reproject to EPSG:4326 and export Cloud Optimized GeoTIFF
composat render -i data/goes/GOES19_2026d100_0400/ \
  -c true_color --rayleigh lut-or-analytic \
  --proj EPSG:4326 --bbox -130,10,-60,55 --resolution 2000 \
  --cog --compression zstd -o output/goes_tc_cog.tif

# Single-band Float32 physical values (Kelvin / %)
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c B13 --format float32 -o output/b13_bt.tif

# Export PNG (streaming strips), lossless WebP (max 16383x16383), or NetCDF-4
# Note: NetCDF-4 buffers the full output frame in memory rather than streaming to disk.
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c dust -o output/dust.png
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c dust --proj EPSG:4326 --bbox 100,15,145,48 --size 2250x1650 -o output/dust.webp
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c B13 --format float32 --proj EPSG:4326 --bbox 100,15,145,48 --resolution 2000 -o output/b13.nc
```

Key flags: `--output-format <geotiff|png|webp|netcdf>`, `--proj`, `--bbox` / `--extent`, `--size`, `--resolution`, `--method <nearest|bilinear>`, `--format <auto|rgba8|rgb8|gray8|float32>`, `--nodata`, `--compression <deflate|zstd|lzw|none>`, `--layout <tiled|stripped>`, `--cog`, `--tile-size`, `--lut-dir`, `--rayleigh <lut-required|lut-or-analytic|analytic-only>`, `--night-background`, `--enhancement`, `--no-sharpen`, `--memory-limit`, `--spill-dir`, `--cache-dir`, `--recipe`, `--threads`.

---

## Rust Library (`composat`)

The crate root re-exports the stable high-level API: `Scene`, `PreparedBatch`, `BatchRenderJob`, `RenderOptions`, `RenderReport`, `RenderTimings`, `AreaDefinition`, `RecipeRegistry`, `segments_for_bbox`, `BandStoreMode`, `StoreStats`, `OutputFormat`, `PixelFormat`, `PixelFormatMode`, `Compression`, `TiffLayout`, `BigTiffMode`, `ResampleMethod`, `CalibMode`, `RayleighMode`, and `ComposatError`.

```rust
use composat::{AreaDefinition, RayleighMode, RenderOptions, Scene};

fn main() -> composat::Result<()> {
    let scene = Scene::open("data/hsd/HS_H09_20261225_0220_FLDK")?
        .with_lut_dir("./luts")
        .with_cache_dir("./band-cache");

    let area = AreaDefinition::from_lonlat_bbox_resolution(
        "east_asia",
        "EPSG:4326",
        [100.0, 15.0, 145.0, 48.0],
        2000.0,
    )?;

    let opts = RenderOptions {
        target_area: Some(area),
        cog: true,
        rayleigh_mode: RayleighMode::LutOrAnalytic,
        ..RenderOptions::default()
    };

    let report = scene.render("true_color", "output/east_asia_tc.tif", &opts)?;
    println!("{}x{} in {:.2?}", report.width, report.height, report.timings.total);
    Ok(())
}
```

Use `Scene::with_cache_dir` (and optional `Scene::with_max_cache_bytes`) for hardened persistent `mmap` band caching across runs, and `Scene::render_batch(&[BatchRenderJob])` (or `prepare_batch` / `render_prepared_batch`) for fused multi-composite passes. `StoreStats` tracks `segments_decompressed`, `chunks_decompressed`, `bytes_spilled`, `bytes_in_memory`, `block_cache_bytes`, `lru_hits`, `lru_misses`, `persistent_cache_hits`, and `persistent_cache_writes`.

---

## Python API (`composat-py`)

Install with `pip install .` or `maturin develop --release` (Python >= 3.9). Heavy I/O and rendering in `composat.required_bands`, `Scene.open`, `Scene.render`, and `Scene.render_batch` release the Python GIL.

### Top-Level Functions

- `composat.required_bands(sensor, composites, *, recipes=None) -> list[str]` — Return native band codes needed for the given composite(s).
- `composat.segments_for_bbox(sensor, bbox) -> list[int]` — Return 1-based full-disk segment/chunk numbers intersecting `[lon_min, lat_min, lon_max, lat_max]` for the given sensor (currently supports `ahi`: `1..=10`).

### `AreaDefinition`

- `AreaDefinition.from_proj4(name, proj, width, height, extent)`
- `AreaDefinition.from_lonlat_bbox(name, proj, bbox, width, height)`
- `AreaDefinition.from_lonlat_bbox_resolution(name, proj, bbox, resolution_m)`
- Properties: `.name`, `.width`, `.height`, `.extent`, `.pixel_size`

### `Scene`

```python
from composat import Scene

scene = Scene.open(
    "data/hsd/HS_H09_20261225_0220_FLDK",
    lut_dir="./luts",          # optional
    recipes=None,              # optional custom TOML/YAML path
    night_background=None,     # optional geographic RGB8/RGBA8 TIFF
    store_mode="auto",         # auto | spill | memory | chunk_cached
    memory_mb=None,            # optional cache budget in MiB
    spill_dir=None,            # optional temporary spill dir
    cache_dir=None,            # optional persistent mmap cache dir
)

report = scene.render(
    "true_color",
    "output/tc.tif",
    target_area=None,          # AreaDefinition or None (native GEOS)
    enhancement=None,          # optional preset override
    native_resolution_m=None,  # override native resolution in meters
    output_format=None,        # geotiff | png | webp | netcdf (inferred from output_path if None)
    cog=True,
    tile_size=512,
    stripped_rows=None,        # set to write stripped layout instead of tiled
    compression="deflate",     # deflate | zstd | lzw | none (NetCDF: deflate | none)
    format="auto",             # auto | rgba8 | rgb8 | gray8 | float32
    nodata=0,
    bigtiff="auto",            # auto | always | never
    resample="bilinear",       # bilinear | nearest
    calib="nominal",           # nominal | radiance
    rayleigh="lut_or_analytic",# lut_required | lut_or_analytic | analytic_only
    allow_sharpen=True,
    threads=0,                 # 0 = auto
)
print(report.to_dict())
```

- `Scene` properties: `.sensor`, `.platform`, `.available_bands`, `.composites`, `.enhancements`
- `Scene` methods: `.native_resolution(composite) -> int`, `.render_batch(jobs, ...) -> list[RenderReport]`, `.clear_cache()`, `.store_stats() -> StoreStats`
- `RenderReport` / `StoreStats`: expose `output_format`, `pixel_format`, timing, dimensions, file size, BigTIFF/COG overview counts, and cache/IO metrics (`segments_decompressed`, `chunks_decompressed`, `bytes_spilled`, `bytes_in_memory`, `block_cache_bytes`, `lru_hits`, `lru_misses`, `persistent_cache_hits`, `persistent_cache_writes`, plus `.to_dict()`).
- Errors raise `composat.ComposatError` (subclass of `RuntimeError`).
