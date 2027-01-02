# Recipes & Enhancements

Composat ships 18 sensor-agnostic composites in `crates/composat/recipes/composites.toml`, sensor mappings in `crates/composat/recipes/sensors.toml`, and 5 named enhancement presets in `crates/composat/recipes/enhancements.toml`. You can add or override composites and enhancements at runtime via `--recipe <file.toml|file.yaml>`.

## Built-in Composites

| Category | Composites |
| --- | --- |
| **True Color & Day/Night** | `true_color`, `true_color_with_night_ir`, `geo_color`, `natural_color`, `colorized_ir_clouds` |
| **Meteorological RGBs** | `airmass`, `dust`, `ash`, `night_microphysics`, `fog`, `day_microphysics`, `convection`, `fire_temperature`, `cloud_phase_distinction`, `cloudtop`, `simple_water_vapor`, `differential_water_vapor`, `snow` |

You can also render any individual band directly by native code (e.g. `B13`, `C13`, `ir_105`) or spectral alias.

> **Note**: FY-4B AGRI provides 17/18 built-in composites (`airmass` is automatically skipped because AGRI lacks a 9.7 µm ozone band) and overrides `fire_temperature` red to use high-dynamic `C07` (3.75 µm).

## Composite Types

External recipe files use `[composites.<name>]` (TOML) or `composites:` (YAML) with one of four `type` values:

### 1. `rgb_diff` — Linear / Difference RGB

Each channel (`red`, `green`, `blue`) evaluates a band or linear band expression (`expr`), optionally applies `modifiers`, then stretches `[min, max]` with `gamma` (or a named `enhancement`).

```toml
[composites.my_dust]
type = "rgb_diff"
description = "Custom dust RGB"
red   = { expr = "ir_123 - ir_105", min = -4.0, max = 2.0, gamma = 1.0 }
green = { expr = "ir_105 - ir_86",  min = 0.0,  max = 15.0, gamma = 2.5 }
blue  = { expr = "ir_105",          min = 261.0, max = 289.0, gamma = 1.0 }
```

Expressions support `+`, `-`, and scalar weights (e.g. `0.5 * B13 - B15`). Both spectral aliases (`ir_105`) and sensor-native codes (`B13`, `C13`) are accepted.

### 2. `single_band` — Single-Band Stretched or Colorized

```toml
[composites.my_ir]
type = "single_band"
description = "Colorized 10.5um IR"
band = "ir_105"
enhancement = "ir_clouds_spectral"
```

### 3. `true_color` — True / Natural Color

Supports `red`, `green`, `blue` channels, top-level `modifiers`, optional `sharpen` (`ratio_sharpen`), and `enhancement` (default `cira_true_color`). The `green` channel can be a direct band, `ndvi_hybrid_green`, or `synthetic_green` (3-band weighted blend for ABI and AGRI).

### 4. `day_night` — Day/Night Blend

Blends a daytime `true_color` recipe (referenced by name via `day = "true_color"` or defined inline) with a `[composites.<name>.night]` layer (`kind = "night_ir_alpha"` or `"geo_color_night"`) across the solar terminator.

## Modifiers

Available channel/composite modifiers:

- `sunz_corrected`: Solar zenith cosine correction (`reflectance / cos(sunz)` with high-zenith taper).
- `sunz_reduced`: Smoothly attenuates reflectance at very high solar zenith angles near the terminator.
- `rayleigh_corrected`: Subtracts Rayleigh atmospheric path reflectance (cloud-attenuated using the red band).
- `nir_reflectance`: Separates the daytime solar reflectance component from 3.9 µm NIR/IR bands using a thermal window band (and optional CO₂ band).

## Enhancement Presets

Built-in presets in `crates/composat/recipes/enhancements.toml`:

| Preset | Kind | Purpose |
| --- | --- | --- |
| `cira_true_color` | `cira_stretch` | CIRA logarithmic true-color stretch. |
| `crefl_true_color` | `piecewise_linear` | MODIS/CREFL piecewise-linear true-color curve. |
| `natural_color_gamma` | `linear` | `[0, 120]%` reflectance with gamma `1.8`. |
| `ir_clouds_spectral` | `colormap` | Spectral cold cloud tops (`193–253 K`) + greyscale warm surface (`253–303 K`). |
| `ir_clouds_grey` | `linear` | Inverted IR grayscale (`320 K` dark → `190 K` bright). |

Define custom presets under `[enhancements.<name>]` and apply them in recipes or via `--enhancement <preset>` / `--enhancement comp1=preset1,comp2=preset2`.
