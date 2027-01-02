"""Convert pyspectral HDF5 Rayleigh LUTs (convolved with sensor RSR) to composat `.rlut` files.

Binary format (`SRLT` v1, Little-Endian):
  [0..4]   magic = b"SRLT"
  [4..6]   version = 1 (u16)
  [6..8]   flags (u16; bit 0 = HAS_CRC32)
  [8..14]  atm_len, sensor_len, band_len (u16 * 3)
  [14..26] n_sunz, n_satz, n_azidiff (u32 * 3)
  [26..30] crc32 (u32 IEEE CRC-32 over bytes[30:])
  [30..]   UTF-8 atmosphere, sensor, band + 0..3 zero bytes (4-byte alignment)
           sun_zenith_secant   [f32; n_sunz]
           sat_zenith_secant   [f32; n_satz]
           azimuth_difference  [f32; n_azidiff]
           reflectance         [f32; n_sunz * n_satz * n_azidiff] (C-order, %)

Usage:
  python scripts/pyspectral_h5_to_rlut.py --atmosphere us-standard --aerosol-type rayleigh_only --out-dir ./luts --verify
  python scripts/pyspectral_h5_to_rlut.py --sensor agri --atmosphere us-standard --aerosol-type rayleigh_only --out-dir ./luts --verify
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
import zlib
from pathlib import Path
from typing import Tuple

import numpy as np

RLUT_MAGIC = b"SRLT"
RLUT_VERSION = 1
RLUT_FLAG_HAS_CRC32 = 0x0001
HEADER_FMT = "<4sHH HHH III I"
HEADER_LEN = struct.calcsize(HEADER_FMT)
assert HEADER_LEN == 30

SENSOR_DEFAULTS = {
    "ahi": ("Himawari-8", "B01,B02,B03"),
    "abi": ("GOES-16", "C01,C02"),
    "fci": ("Meteosat-12", "vis_04,vis_05,vis_06"),
    "agri": ("FY-4B", "C01,C02"),
}


def default_cache_dir() -> Path:
    if os.name == "nt":
        local = os.environ.get("LOCALAPPDATA")
        if local:
            return Path(local) / "composat" / "luts"
        return Path.home() / ".cache" / "composat" / "luts"
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "composat" / "luts"
    return Path.home() / ".cache" / "composat" / "luts"


def write_rlut(
    path: Path,
    atmosphere: str,
    sensor: str,
    band: str,
    sunz_sec: np.ndarray,
    satz_sec: np.ndarray,
    azidiff: np.ndarray,
    refl_pct: np.ndarray,
) -> None:
    sunz_sec = np.ascontiguousarray(sunz_sec, dtype="<f4")
    satz_sec = np.ascontiguousarray(satz_sec, dtype="<f4")
    azidiff = np.ascontiguousarray(azidiff, dtype="<f4")
    refl_pct = np.ascontiguousarray(refl_pct, dtype="<f4")

    expected_shape = (sunz_sec.size, satz_sec.size, azidiff.size)
    if refl_pct.shape != expected_shape:
        raise ValueError(f"Reflectance shape {refl_pct.shape} != expected {expected_shape}")

    atm_b = atmosphere.encode("utf-8")
    sensor_b = sensor.encode("utf-8")
    band_b = band.encode("utf-8")
    meta = atm_b + sensor_b + band_b
    pad_len = (4 - ((HEADER_LEN + len(meta)) % 4)) % 4

    payload = bytearray()
    payload.extend(meta)
    payload.extend(b"\x00" * pad_len)
    payload.extend(sunz_sec.tobytes())
    payload.extend(satz_sec.tobytes())
    payload.extend(azidiff.tobytes())
    payload.extend(refl_pct.tobytes())

    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(
        HEADER_FMT,
        RLUT_MAGIC,
        RLUT_VERSION,
        RLUT_FLAG_HAS_CRC32,
        len(atm_b),
        len(sensor_b),
        len(band_b),
        sunz_sec.size,
        satz_sec.size,
        azidiff.size,
        crc,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + payload)


def read_rlut(
    path: Path,
) -> Tuple[str, str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = path.read_bytes()
    magic, version, flags, atm_len, sensor_len, band_len, ns, nv, na, stored_crc = struct.unpack(
        HEADER_FMT, data[:HEADER_LEN]
    )
    if magic != RLUT_MAGIC:
        raise ValueError(f"Invalid magic: {magic!r}")
    if version != RLUT_VERSION:
        raise ValueError(f"Unsupported version: {version}")
    if flags & RLUT_FLAG_HAS_CRC32:
        calc_crc = zlib.crc32(data[HEADER_LEN:]) & 0xFFFFFFFF
        if calc_crc != stored_crc:
            raise ValueError(f"CRC mismatch: stored={stored_crc:#x}, calc={calc_crc:#x}")

    pos = HEADER_LEN
    atmosphere = data[pos : pos + atm_len].decode("utf-8")
    pos += atm_len
    sensor = data[pos : pos + sensor_len].decode("utf-8")
    pos += sensor_len
    band = data[pos : pos + band_len].decode("utf-8")
    pos += band_len
    pos += (4 - (pos % 4)) % 4

    def take_f32(count: int) -> np.ndarray:
        nonlocal pos
        arr = np.frombuffer(data, dtype="<f4", count=count, offset=pos).copy()
        pos += count * 4
        return arr

    sunz_sec = take_f32(ns)
    satz_sec = take_f32(nv)
    azidiff = take_f32(na)
    refl = take_f32(ns * nv * na).reshape((ns, nv, na))
    return atmosphere, sensor, band, sunz_sec, satz_sec, azidiff, refl


def trilinear_interp(
    sunz_sec: np.ndarray,
    satz_sec: np.ndarray,
    azidiff: np.ndarray,
    refl: np.ndarray,
    s_deg: float,
    v_deg: float,
    a_deg: float,
) -> float:
    def bracket(axis: np.ndarray, x: float) -> Tuple[int, int, float]:
        if x <= axis[0]:
            return 0, 0, 0.0
        if x >= axis[-1]:
            return len(axis) - 1, len(axis) - 1, 0.0
        i1 = int(np.searchsorted(axis, x))
        i0 = i1 - 1
        w = float((x - axis[i0]) / (axis[i1] - axis[i0]))
        return i0, i1, w

    sec_s = 1.0 / np.cos(np.radians(s_deg))
    sec_v = 1.0 / np.cos(np.radians(v_deg))
    s0, s1, ws = bracket(sunz_sec, sec_s)
    v0, v1, wv = bracket(satz_sec, sec_v)
    a0, a1, wa = bracket(azidiff, np.clip(a_deg, 0.0, 180.0))

    c00 = refl[s0, v0, a0] * (1.0 - wa) + refl[s0, v0, a1] * wa
    c01 = refl[s0, v1, a0] * (1.0 - wa) + refl[s0, v1, a1] * wa
    c10 = refl[s1, v0, a0] * (1.0 - wa) + refl[s1, v0, a1] * wa
    c11 = refl[s1, v1, a0] * (1.0 - wa) + refl[s1, v1, a1] * wa
    c0 = c00 * (1.0 - wv) + c01 * wv
    c1 = c10 * (1.0 - wv) + c11 * wv
    return float(c0 * (1.0 - ws) + c1 * ws)


def build_grid_for_band(
    ray,
    band: str,
    sunz_sec_axis: np.ndarray,
    satz_sec_axis: np.ndarray,
    azi_axis: np.ndarray,
) -> np.ndarray:
    """Evaluate pyspectral Rayleigh reflectance (%) on the full 3D LUT grid.

    Evaluating directly through `ray.get_reflectance(...)` guarantees exact parity
    with pyspectral's spectral RSR convolution, azimuth orientation, and units.
    """
    sunz_deg = np.degrees(np.arccos(np.clip(1.0 / sunz_sec_axis, -1.0, 1.0)))
    satz_deg = np.degrees(np.arccos(np.clip(1.0 / satz_sec_axis, -1.0, 1.0)))
    ns, nv, na = len(sunz_deg), len(satz_deg), len(azi_axis)
    out = np.empty((ns, nv, na), dtype=np.float32)

    s_grid, v_grid = np.meshgrid(sunz_deg, satz_deg, indexing="ij")
    for ia, a_deg in enumerate(azi_axis):
        a_grid = np.full_like(s_grid, a_deg, dtype=np.float64)
        vals = ray.get_reflectance(s_grid, v_grid, a_grid, band, redband=None)
        out[:, :, ia] = np.asarray(vals, dtype=np.float32)
    return out


def extract_lut_axes(ray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read official secant/azimuth grid axes from pyspectral's HDF5 LUT."""
    from pyspectral.rayleigh import get_reflectance_lut_from_file

    lut_data = get_reflectance_lut_from_file(ray.reflectance_lut_filename)
    if len(lut_data) == 3:
        # pyspectral >= 0.10 returns (azimuth_difference, satellite_zenith_secant, sun_zenith_secant).
        azidiff, satz_sec, sunz_sec = lut_data
    elif len(lut_data) == 4 and isinstance(lut_data[3], dict):
        lut_info = lut_data[3]
        sunz_sec = lut_info["sun_zenith_secant"]
        satz_sec = lut_info["satellite_zenith_secant"]
        azidiff = lut_info["azimuth_difference"]
    else:
        raise ValueError(
            f"Unexpected return format from get_reflectance_lut_from_file: len={len(lut_data)}"
        )

    sunz_arr = np.sort(np.asarray(sunz_sec, dtype=np.float64))
    satz_arr = np.sort(np.asarray(satz_sec, dtype=np.float64))
    azi_arr = np.sort(np.asarray(azidiff, dtype=np.float64))
    for name, arr in (("sunz_sec", sunz_arr), ("satz_sec", satz_arr), ("azidiff", azi_arr)):
        if arr.size == 0 or not np.all(np.isfinite(arr)) or not np.all(np.diff(arr) > 0):
            raise ValueError(f"Invalid native LUT axis '{name}': shape={arr.shape}")
    return sunz_arr, satz_arr, azi_arr


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert pyspectral Rayleigh HDF5 LUTs to composat .rlut binary files."
    )
    parser.add_argument(
        "--platform",
        default=None,
        help="Satellite platform (default: inferred from --sensor, e.g. Himawari-8, GOES-16, Meteosat-12, FY-4B)",
    )
    parser.add_argument(
        "--sensor",
        default="ahi",
        help="Sensor name: ahi, abi, fci, or agri (default: ahi)",
    )
    parser.add_argument("--atmosphere", default="us-standard", help="pyspectral atmosphere profile")
    parser.add_argument(
        "--aerosol-type",
        default="rayleigh_only",
        help="pyspectral aerosol type (default: rayleigh_only, matching Satpy ahi.yaml)",
    )
    parser.add_argument(
        "--bands",
        default=None,
        help="Comma-separated band names (default: inferred from --sensor, e.g. C01,C02 for agri)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_cache_dir(),
        help="Output directory for .rlut files",
    )
    parser.add_argument("--verify", action="store_true", help="Verify round-trip CRC and interpolation")
    args = parser.parse_args()

    try:
        from pyspectral.rayleigh import Rayleigh
    except ImportError as exc:
        print(f"ERROR: pyspectral is required ({exc}). Install with: pip install pyspectral", file=sys.stderr)
        return 1

    sensor_lower = args.sensor.strip().lower()
    default_platform, default_bands = SENSOR_DEFAULTS.get(sensor_lower, ("Himawari-8", "B01,B02,B03"))
    platform = args.platform or default_platform
    bands_arg = args.bands or default_bands

    ray = Rayleigh(
        platform,
        sensor_lower,
        atmosphere=args.atmosphere,
        aerosol_type=args.aerosol_type,
    )
    sunz_sec, satz_sec, azi = extract_lut_axes(ray)
    print(f"Using native HDF5 axes from {ray.reflectance_lut_filename} ({args.aerosol_type})")

    if sensor_lower in ("ahi", "abi", "agri"):
        bands = [b.strip().upper() for b in bands_arg.split(",") if b.strip()]
    else:
        bands = [b.strip() for b in bands_arg.split(",") if b.strip()]
    rng = np.random.default_rng(42)

    for band in bands:
        print(f"Generating {band} ({args.atmosphere}) on grid {len(sunz_sec)}x{len(satz_sec)}x{len(azi)}...")
        refl = build_grid_for_band(ray, band, sunz_sec, satz_sec, azi)
        out_path = args.out_dir / f"{sensor_lower}_{band}_{args.atmosphere}.rlut"
        write_rlut(out_path, args.atmosphere, sensor_lower, band, sunz_sec, satz_sec, azi, refl)
        size_kb = out_path.stat().st_size / 1024.0
        print(f"  Wrote {out_path} ({size_kb:.1f} KiB)")

        if args.verify:
            atm2, sen2, b2, s2, v2, a2, r2 = read_rlut(out_path)
            assert (atm2, sen2, b2) == (args.atmosphere, sensor_lower, band)
            max_err = 0.0
            for _ in range(16):
                sd = float(rng.uniform(5.0, 75.0))
                vd = float(rng.uniform(5.0, 68.0))
                ad = float(rng.uniform(0.0, 180.0))
                lut_val = trilinear_interp(s2, v2, a2, r2, sd, vd, ad)
                ref_val = float(
                    ray.get_reflectance(
                        np.array([sd]),
                        np.array([vd]),
                        np.array([ad]),
                        band,
                        redband=None,
                    )[0]
                )
                max_err = max(max_err, abs(lut_val - ref_val))
            print(f"  Verified CRC-32 OK | max random-point diff vs pyspectral = {max_err:.5f}%")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
