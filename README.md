# Composat

A pure-Rust, zero-C-dependency geostationary satellite imagery compositing and reprojection tool supporting **Himawari-8/9 (AHI)**, **GOES-16/17/18/19 (ABI)**, **Meteosat-12 / MTG-I1 (FCI)**, and **FY-4B (AGRI)**.

## Features

- **Multi-sensor, zero C dependencies**:
  - **Himawari-8/9 AHI**: Native `.DAT` and multi-member `.DAT.bz2` HSD decoding and calibration.
  - **GOES-16/17/18/19 ABI**: NetCDF-4/HDF5 L1b reader via `hdf5-reader` (`sweep=x` fixed-grid GEOS).
  - **Meteosat-12 FCI**: Multi-chunk NetCDF-4/HDF5 L1c reader via `hdf5-reader` (row-sorted chunk assembly, automatic South-to-North flip, dual-gain `ir_38`, FDHSI/HRFI coexistence).
  - **FY-4B AGRI**: HDF5 L1 `DISK`/`REGC` reader via `hdf5-reader` (`sweep=y` CGMS GEOS, multi-resolution `0500M`–`4000M` variant auto-selection & fallback, coarse direct-read, and single-flight spill/LRU handling for `922 MiB` 500 m single-chunk files within the default `512 MiB` budget).
- **Adaptive low-overhead I/O**: Bounded in-memory/spill-backed `BandStore` for HSD and FY-4B AGRI, chunk-cached single-flight `SharedBlockCache` (default `512 MiB` LRU) for HDF5/NetCDF-4, and an optional hardened persistent `mmap` cache (`--cache-dir`) with full streaming CRC32, `sync_all` + atomic rename publication, 4 KiB source header digest, and zero-copy reads/writes for hot re-renders across runs.
- **Pure-Rust geo & output pipeline**: GEOS projection (`sweep=x` and `sweep=y`), `proj4rs` reprojection, viewing/solar angle calculation, fused batch rendering, and atomic output in GeoTIFF / BigTIFF / COG (`deflate` / `zstd` / `lzw` / `none`), streaming PNG, lossless WebP, and CF-1.8 NetCDF-4 (`deflate`+`shuffle` / `none`; buffered in memory before write, no streaming disk output).
- **Built-in RGBs & true color**: 18 meteorological and true-color composites per sensor (17/18 on FY-4B AGRI, skipping `airmass` due to missing 9.7 µm band; real green on AHI/FCI, 3-band synthetic green on ABI/AGRI), with SunZ, Rayleigh correction, dynamic ratio sharpening, and CIRA stretch.
- **Extensible recipe engine**: Add or override composite recipes via external TOML or YAML files.

## Documentation

- [Architecture & Pipeline](docs/architecture.md) — Crate layout, tiled execution, memory/cache modes, projections, and GeoTIFF/COG/PNG/WebP/NetCDF-4 writers.
- [Sensors, Calibration & Rayleigh LUTs](docs/sensors-and-luts.md) — Supported sensors (AHI, ABI, FCI, AGRI), band alias table, calibration modes, and `.rlut` setup.
- [Recipes & Enhancements](docs/recipes.md) — Built-in composites, custom TOML/YAML recipe syntax, modifiers, and enhancement presets.
- [CLI, Rust & Python Reference](docs/cli-and-python.md) — Command-line subcommands, Rust crate facade, and Python (`composat-py`) API.

## Project Layout

```text
composat/
├── crates/
│   ├── composat/       # Sensor-agnostic pipeline, AHI/ABI/FCI/AGRI readers, projections, recipes, GeoTIFF/COG/PNG/WebP/NetCDF-4 writers
│   │   └── recipes/    # Built-in TOML recipes
│   ├── composat-cli/   # Command-line interface (binary name: composat)
│   └── composat-py/    # Optional PyO3 Python bindings
├── docs/               # Reference docs: architecture, sensors/LUTs, recipes, CLI & API
├── scripts/
│   └── pyspectral_h5_to_rlut.py  # One-time Python helper to export Rayleigh .rlut lookup tables
└── pyproject.toml      # Maturin build configuration for Python package
```

## Installation

```bash
cargo install composat-cli
```

## Build & Test

```bash
cargo build --release
cargo test
```

The release binary is written to `target/release/composat` (`target\release\composat.exe` on Windows).

## Preparing Rayleigh LUTs (`.rlut`)

Only `true_color`, `true_color_with_night_ir`, and `geo_color` require `.rlut` lookup tables named `{sensor}_{band}_{atmosphere}.rlut` (e.g. `ahi_B01_us-standard.rlut`). All other built-in composites do not need them.

Export AHI LUTs once using `uv` (generated `.rlut` files can be reused locally and do not need to be committed):

```bash
uv run --with pyspectral --with numpy --with h5py \
  python scripts/pyspectral_h5_to_rlut.py \
  --atmosphere us-standard --aerosol-type rayleigh_only \
  --out-dir ./luts --verify
```

`composat` searches for `.rlut` files in the following order:

1. Directory passed via `--lut-dir`
2. `COMPOSAT_LUT_DIR` environment variable
3. Platform cache directory:
   - Windows: `%LOCALAPPDATA%\composat\luts`
   - Linux / macOS: `$XDG_CACHE_HOME/composat/luts` or `~/.cache/composat/luts`

If `.rlut` files are not available for a sensor, pass `--rayleigh lut-or-analytic` (or `--rayleigh analytic-only`) to use the pure-Rust analytic single-scattering approximation.

## CLI Usage

### Inspect Metadata

`composat` auto-detects HSD, GOES ABI, Meteosat-12 FCI, and FY-4B AGRI inputs without decompressing image payloads:

```bash
# Inspect a dataset directory (summary across all bands)
composat inspect -i data/hsd/HS_H09_20261225_0220_FLDK/
composat inspect -i data/goes/GOES19_2026d100_0400/
composat inspect -i data/meteosat/<fci_product_dir>/
composat inspect -i data/fy4b/FY4B_20261231_0100_DISK/

# Inspect a single file (.DAT, .DAT.bz2, .nc, or .HDF)
composat inspect -i data/hsd/HS_H09_20261225_0220_FLDK/HS_H09_20261225_0220_B13_FLDK_R20_S0110.DAT.bz2
```

### List Composites & Enhancements

```bash
composat list-composites --sensor ahi   # or abi / fci / agri
composat list-composites --sensor fci --recipe custom.toml
composat list-enhancements
```

### Render Composites

```bash
# Single composite (format auto-detected)
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ -c dust -o output/dust.tif
composat render -i data/goes/GOES19_2026d100_0400/ -c true_color --rayleigh lut-or-analytic -o output/goes_tc.tif
composat render -i data/meteosat/<fci_product_dir>/ -c true_color --rayleigh lut-or-analytic -o output/fci_tc.tif
composat render -i data/fy4b/FY4B_20261231_0100_DISK/ -c true_color --resolution 2000 --rayleigh analytic-only -o output/fy4b_tc_2000.tif

# Batch rendering (fused pass shares BandStore, coordinate maps, and angles)
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c airmass,dust,ash,night_microphysics,convection \
  --out-dir output/

# Persistent mmap cache for fast hot re-renders across runs
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c airmass,dust --cache-dir ./band-cache --out-dir output/

# Reproject and crop to a regional extent (e.g. East Asia in EPSG:4326)
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c true_color -o output/east_asia.tif \
  --proj EPSG:4326 --extent 100,15,145,48 --size 2250x1650 \
  --lut-dir ./luts

# Override enhancement preset (global or per-composite in batch mode)
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c true_color --enhancement crefl_true_color -o output/tc_crefl.tif
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c true_color,ir_105 --enhancement true_color=crefl_true_color,ir_105=ir_clouds_spectral \
  --out-dir output/

# Export single-band physical GeoTIFFs (Float32, NaN nodata, Predictor=3)
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c B07,B13 --format float32 \
  --proj EPSG:3857 --bbox 75,0,160,55 --resolution 2000 \
  --out-dir output/single_band_f32/

# Export Cloud Optimized GeoTIFF (2x2 overviews + IFDs-before-data layout)
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c dust --cog --tile-size 512 --compression deflate \
  -o output/dust_cog.tif

# Export PNG (streaming strips, rgba8/rgb8/gray8), WebP (lossless, max 16383x16383, rgba8/rgb8),
# or CF-1.8 NetCDF-4 (buffered in memory, not streamed to disk)
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c dust -o output/dust.png
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c dust --proj EPSG:4326 --bbox 100,15,145,48 --size 2250x1650 -o output/dust.webp
composat render -i data/hsd/HS_H09_20261225_0220_FLDK/ \
  -c B13 --format float32 --proj EPSG:4326 --bbox 100,15,145,48 --resolution 2000 -o output/b13.nc
```

Use `--format gray8` / `--format float32` for explicit single-band output, `--format rgba8` when transparency is required (e.g., single-band PNG space mask), and `--resolution <meters>` to override each composite's default finest band resolution.

### Common `render` Flags

| Flag | Description | Default |
| --- | --- | --- |
| `-i, --input` | Dataset directory or file (HSD, GOES ABI, Meteosat-12 FCI, or FY-4B AGRI) | required |
| `-c, --composites` | Comma-separated composite names or band keys (e.g. `dust`, `B13`, `C13`, `ir_105`) | required |
| `-o, --output` | Output file path (single composite only; `.tif`/`.tiff`, `.png`, `.webp`, `.nc`/`.nc4` infers format) | - |
| `--out-dir` | Output directory for batch renders (`<composite>.<ext>`) | `.` |
| `--output-format` | Output container format: `geotiff` / `png` / `webp` / `netcdf` (`nc`, `nc4`) | inferred from `-o`, or `geotiff` with `--out-dir` |
| `--resolution` | Override target resolution in meters for all outputs | finest band |
| `--proj` | Target PROJ4 string or EPSG code (e.g. `EPSG:4326`, `EPSG:3857`, `web_mercator`) | native GEOS |
| `--extent` | Target extent `min_x,min_y,max_x,max_y` in projection units | - |
| `--bbox` | Geographic bounding box `lon_min,lat_min,lon_max,lat_max` (WGS84; mutually exclusive with `--extent`) | - |
| `--size` | Target raster size `WxH` | derived from `--resolution` |
| `--method` | Resampling kernel: `nearest` / `bilinear` | `bilinear` |
| `--compression` | Codec: `deflate` / `zstd` / `lzw` / `none` (NetCDF supports `deflate` and `none`; ignored by PNG/WebP) | `deflate` |
| `--layout` | Block layout: `tiled` / `stripped` (PNG normalizes to `stripped`; NetCDF aligns HDF5 chunks to block size) | `tiled` |
| `--tile-size` | Tile edge size (multiple of 16) or strip height in rows | `512` |
| `--format` | Output pixel format: `auto` / `rgba8` / `rgb8` / `gray8` / `float32` (`auto` picks `gray8` for uncolored single bands and `rgba8` for RGB, colormapped, or WebP; `gray8`/`float32` require single band) | `auto` |
| `--nodata` | `GDAL_NODATA` value in `rgb8` and `gray8` modes | `0` |
| `--lut-dir` | Directory containing `.rlut` Rayleigh lookup tables | auto search |
| `--night-background` | Optional RGB8/RGBA8 geographic TIFF/GeoTIFF background for day/night composites | black |
| `--rayleigh` | Rayleigh scattering correction policy: `lut-required` / `lut-or-analytic` / `analytic-only` | `lut-required` |
| `--no-sharpen` | Disable RatioSharpenedRGB sharpening for `true_color` | `false` |
| `--enhancement` | Override visual enhancement preset (`preset` or `comp=preset,...`) | recipe default |
| `--cog` | Write Cloud Optimized GeoTIFF (2×2 overviews + IFDs-before-data layout; requires tiled layout) | `false` |
| `--memory-limit` | `MemoryBounded` cache budget (e.g. `512`, `512M`, `1G`) | auto |
| `--spill-dir` | Directory for temporary spill files (removed on exit) | system temp dir |
| `--cache-dir` | Persistent `mmap` cache directory for reusing decoded bands across runs | - |
| `--recipe` | External TOML / YAML recipe override file | - |
| `--threads` | Worker threads (`0` = auto) | `0` |

### Verification Subcommands

- `composat verify-read -i <dir> -b <band> [--mode auto|spill|memory|chunk-cached] [--strip-rows 256] [--memory-limit-mb 512] [--spill-dir <dir>] [--cache-dir <dir>] [--repeat]`: Verify single-band reading, calibration stats, cache reuse, and throughput.
- `composat verify-geo -i <dir> [-b <band>] [--proj ...] [--extent ...] [--bbox ...] [--size ...] [--method bilinear]`: Verify GEOS round-trip accuracy, viewing angles, and tiled resampling.

## Built-in Composites

All 18 built-in composites are defined once in [crates/composat/recipes/composites.toml](crates/composat/recipes/composites.toml) using standard spectral channel aliases (`vis_blue`, `vis_green`, `vis_red`, `nir_086`, `ir_39`, `ir_105`, `ir_112`, `ir_123`, ...). Per-sensor band mappings and minimal overrides live in [crates/composat/recipes/sensors.toml](crates/composat/recipes/sensors.toml), and shared named curve/colormap presets live in [crates/composat/recipes/enhancements.toml](crates/composat/recipes/enhancements.toml):

- **True Color & Day/Night**: `true_color`, `true_color_with_night_ir`, `geo_color`, `natural_color`, `colorized_ir_clouds`
- **Meteorological RGBs**: `airmass`, `dust`, `ash`, `night_microphysics`, `fog`, `day_microphysics`, `convection`, `fire_temperature`, `cloud_phase_distinction`, `cloudtop`, `simple_water_vapor`, `differential_water_vapor`, `snow`

Run `composat list-composites --sensor <ahi|abi|fci|agri>` to inspect the exact resolved band mappings and descriptions. ABI (`C01`–`C16`) overrides `true_color` and `geo_color` to use 3-band synthetic green; FCI (`vis_04`–`ir_133`) maps `ir_112` to `ir_105` and uses real green `vis_05`; AGRI (`C01`–`C15`) uses 3-band synthetic green, overrides `fire_temperature` red to high-dynamic `C07`, maps `ir_112` to `C13`, and automatically skips `airmass` (no 9.7 µm band). External `--recipe` files may use either standard spectral aliases or sensor-native band codes.

### Custom Recipes

Add or override composites with `--recipe custom.toml` (YAML is also supported):

```toml
[composites.my_split_window]
type = "rgb_diff"
description = "Custom split-window composite"
red   = { expr = "B15 - B13", min = -4.0, max = 2.0, gamma = 1.0 }
green = { expr = "B13 - B11", min = 0.0,  max = 15.0, gamma = 2.0 }
blue  = { expr = "B13",       min = 243.0, max = 293.0, gamma = 1.0 }
```

## Using as a Rust Library

```rust
use composat::{RayleighMode, RenderOptions, Scene};

fn main() -> composat::Result<()> {
    let scene = Scene::open("data/hsd/HS_H09_20261225_0220_FLDK")?
        .with_lut_dir("./luts");

    let options = RenderOptions {
        native_resolution_m: Some(1000),
        rayleigh_mode: RayleighMode::LutOrAnalytic,
        ..RenderOptions::default()
    };

    for name in ["dust", "true_color"] {
        let r = scene.render(name, format!("output/{name}.tif"), &options)?;
        println!(
            "{} -> {} ({}x{}, {:.2?})",
            r.composite,
            r.output_path.display(),
            r.width,
            r.height,
            r.timings.total
        );
    }
    Ok(())
}
```

## Using from Python

Build and install the extension module (requires Python >= 3.9 and [maturin](https://www.maturin.rs/)):

```bash
pip install .
# or for local development:
maturin develop --release
```

```python
from composat import Scene, AreaDefinition

scene = Scene.open("data/hsd/HS_H09_20261225_0220_FLDK", lut_dir="./luts")
area = AreaDefinition.from_lonlat_bbox_resolution(
    "east_asia", "EPSG:4326", [75, 0, 160, 55], 2000.0
)
for name in ("true_color", "dust"):
    scene.render(
        name,
        f"output/{name}.tif",
        target_area=area,
        cog=True,
        rayleigh="lut_or_analytic",
    )
```

For selective regional downloads (e.g. fetching only needed Himawari AHI bands and HSD segments from object storage before rendering), use `composat.required_bands("ahi", ["true_color", "dust"])` and `composat.segments_for_bbox("ahi", [75, 0, 160, 55])`, then pass the downloaded paths to `composat.Scene.open(...)`.

## License

`GPL-3.0-or-later`
