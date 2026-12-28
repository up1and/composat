# Sensors, Calibration & Rayleigh LUTs

## Supported Sensors

| Sensor | Satellites | Input Format | GEOS Sweep | Notes |
| --- | --- | --- | --- | --- |
| **AHI** (`ahi`) | Himawari-8 / 9 | `.DAT`, `.DAT.bz2` (HSD) | `y` | Multi-segment full disk (S01–S10); supports multi-member `.bz2` and selective bbox segment filtering. |
| **ABI** (`abi`) | GOES-16 / 17 / 18 / 19 | NetCDF-4 / HDF5 L1b (`.nc`) | `x` | Fixed-grid radian coordinates; lacks native green band (uses 3-band CIMSS synthetic green). |
| **FCI** (`fci`) | Meteosat-12 / MTG-I1 | NetCDF-4 / HDF5 L1c (`.nc`) | `y` | Multi-chunk assembly, automatic South-to-North row flip, dual-gain `ir_38`, FDHSI/HRFI coexistence. |

## Standard Spectral Band Aliases

Built-in recipes reference sensor-agnostic spectral aliases defined in `crates/composat/recipes/sensors.toml`:

| Alias | AHI | ABI | FCI |
| --- | --- | --- | --- |
| `vis_blue` | `B01` | `C01` | `vis_04` |
| `vis_green` | `B02` | *(synthetic)* | `vis_05` |
| `vis_red` | `B03` | `C02` | `vis_06` |
| `nir_086` | `B04` | `C03` | `vis_08` |
| `nir_16` | `B05` | `C05` | `nir_16` |
| `nir_22` | `B06` | `C06` | `nir_22` |
| `ir_39` | `B07` | `C07` | `ir_38` |
| `wv_62` | `B08` | `C08` | `wv_63` |
| `wv_69` | `B09` | `C09` | — |
| `wv_73` | `B10` | `C10` | `wv_73` |
| `ir_86` | `B11` | `C11` | `ir_87` |
| `ir_97` | `B12` | `C12` | `ir_97` |
| `ir_105` | `B13` | `C13` | `ir_105` |
| `ir_112` | `B14` | `C14` | `ir_105` *(reused)* |
| `ir_123` | `B15` | `C15` | `ir_123` |
| `ir_133` | `B16` | `C16` | `ir_133` |

## Calibration Modes

Raw 16-bit digital numbers (DN) are converted via precomputed 65,536-entry `CalibrationLut` tables:

- **`nominal`** (default): Reflectance (%) for VNIR bands; Brightness Temperature (K) for IR bands.
- **`radiance`**: Spectral radiance directly (used by composites like `fire_temperature` or scientific `float32` exports).

## Rayleigh Lookup Tables (`.rlut`)

Only `true_color`, `true_color_with_night_ir`, and `geo_color` use Rayleigh scattering correction. All other built-in composites run without `.rlut` files.

### Exporting `.rlut` Files

Export tables once from `pyspectral` using the bundled script:

```bash
uv run --with pyspectral --with numpy --with h5py \
  python scripts/pyspectral_h5_to_rlut.py \
  --atmosphere us-standard --aerosol-type rayleigh_only \
  --out-dir ./luts --verify
```

Files are named `{sensor}_{band}_{atmosphere}.rlut` (for example, `ahi_B01_us-standard.rlut`).

### Search Order

1. Explicit `--lut-dir` CLI flag / `lut_dir` parameter
2. `COMPOSAT_LUT_DIR` environment variable
3. Platform cache directory:
   - **Linux / macOS**: `$XDG_CACHE_HOME/composat/luts` or `~/.cache/composat/luts`
   - **Windows**: `%LOCALAPPDATA%\composat\luts`

### Fallback Policy (`--rayleigh`)

- `lut-required` (default): Require `.rlut` files; fail with an actionable error if missing.
- `lut-or-analytic`: Use `.rlut` when present, otherwise fall back to pure-Rust analytic single-scattering.
- `analytic-only`: Always use the analytic approximation without reading disk.

### Binary Format (`SRLT` v1)

`.rlut` files use a compact little-endian binary format: 4-byte magic `SRLT`, `u16` version (`1`), `u16` flags (`0x0001` = trailing CRC32), axis lengths and metadata strings (`atmosphere`, `sensor`, `band`), three monotonic `f32` axes (`sec(sunz)`, `sec(satz)`, `relative_azimuth_deg`), and C-order `[sunz, satz, azi]` reflectance values (%).
