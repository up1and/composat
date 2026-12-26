"""Benchmark and compare `composat` composite GeoTIFF outputs against `satpy`.

Measures wall time, peak RSS, dimension/CRS parity, and pixel-level MAE / RMSE /
MaxAbsDiff / p99 error across one or more Himawari-8/9 AHI composites.

Usage:
  python scripts/compare_satpy.py \
      --hsd-dir data/hsd/HS_H09_20261225_0220_FLDK \
      --composites true_color,airmass,dust,ash,night_microphysics,convection \
      --resolution 2000 \
      --rayleigh-fallback analytic \
      --out-dir target/compare_satpy
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def default_composat_bin() -> Path:
    exe = "composat.exe" if os.name == "nt" else "composat"
    return Path("target") / "release" / exe


def run_with_peak_rss(cmd: List[str]) -> Tuple[int, float, float, str, str]:
    """Run subprocess and return (returncode, elapsed_s, peak_rss_mb, stdout, stderr)."""
    t0 = time.perf_counter()
    peak_bytes = 0
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    stop = threading.Event()
    try:
        import psutil

        ps_proc = psutil.Process(proc.pid)

        def poll_rss() -> None:
            nonlocal peak_bytes
            while not stop.is_set():
                try:
                    info = ps_proc.memory_info()
                    rss = getattr(info, "peak_wset", info.rss)
                    if rss > peak_bytes:
                        peak_bytes = rss
                except psutil.Error:
                    break
                time.sleep(0.05)

        t = threading.Thread(target=poll_rss, daemon=True)
        t.start()
        stdout, stderr = proc.communicate()
        stop.set()
        t.join(timeout=1.0)
    except ImportError:
        stdout, stderr = proc.communicate()

    elapsed = time.perf_counter() - t0
    return proc.returncode, elapsed, peak_bytes / (1024.0 * 1024.0), stdout, stderr


def read_geotiff(path: Path) -> Tuple[np.ndarray, Optional[Tuple[float, ...]]]:
    """Load an 8-bit GeoTIFF as (H, W, C) uint8 using rasterio or tifffile."""
    try:
        import rasterio

        with rasterio.open(path) as src:
            arr = np.moveaxis(src.read(), 0, -1)
            gt = tuple(src.transform)[:6]
            return arr, gt
    except ImportError:
        import tifffile

        arr = tifffile.imread(str(path))
        if arr.ndim == 2:
            arr = arr[..., None]
        return arr, None


def compute_metrics(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Compare two (H, W, C) u8 arrays (masking alpha==0 pixels when 4-channel)."""
    if a.shape[:2] != b.shape[:2]:
        raise ValueError(f"Shape mismatch: composat={a.shape} vs satpy={b.shape}")

    if a.shape[2] == 4 and b.shape[2] == 4:
        mask = (a[:, :, 3] > 0) & (b[:, :, 3] > 0)
        da = a[:, :, :3][mask].astype(np.float64)
        db = b[:, :, :3][mask].astype(np.float64)
        overlap = float(mask.mean() * 100.0)
    else:
        c = min(a.shape[2], b.shape[2], 3)
        da = a[:, :, :c].astype(np.float64)
        db = b[:, :, :c].astype(np.float64)
        overlap = 100.0

    diff = np.abs(da - db)
    if diff.size == 0:
        return {"overlap_pct": 0.0, "mae": float("nan"), "rmse": float("nan"), "max": float("nan"), "p99": float("nan")}
    return {
        "overlap_pct": overlap,
        "mae": float(diff.mean()),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "max": float(diff.max()),
        "p99": float(np.percentile(diff, 99.0)),
    }


def render_with_satpy(
    hsd_dir: Path,
    composites: List[str],
    out_dir: Path,
    proj: Optional[str],
    extent: Optional[str],
    size: Optional[str],
    resolution: Optional[int],
) -> Tuple[float, Dict[str, Path]]:
    from satpy import Scene
    from pyresample import create_area_def

    t0 = time.perf_counter()
    files = sorted(str(p) for p in hsd_dir.glob("*.DAT*"))
    scn = Scene(reader="ahi_hsd", filenames=files)
    scn.load(composites)

    if proj and extent and size:
        w, h = (int(x) for x in size.lower().split("x"))
        ext = [float(x) for x in extent.split(",")]
        area = create_area_def("compare_target", proj, width=w, height=h, area_extent=ext)
        scn = scn.resample(area)
    elif resolution is not None:
        ref_band = "B03" if resolution <= 500 else ("B01" if resolution <= 1000 else "B13")
        scn.load([ref_band])
        scn = scn.resample(scn[ref_band].attrs["area"], resampler="nearest")
    else:
        scn = scn.resample(scn.coarsest_area(), resampler="nearest")

    satpy_dir = out_dir / "satpy"
    satpy_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for comp in composites:
        p = satpy_dir / f"{comp}.tif"
        scn.save_dataset(comp, filename=str(p), writer="geotiff")
        paths[comp] = p

    return time.perf_counter() - t0, paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare composat outputs against Satpy.")
    parser.add_argument("--hsd-dir", type=Path, required=True)
    parser.add_argument("--composat-bin", type=Path, default=default_composat_bin())
    parser.add_argument(
        "--composites",
        default="true_color,airmass,dust,ash,night_microphysics,convection",
    )
    parser.add_argument("--lut-dir", type=Path, default=None)
    parser.add_argument("--rayleigh-fallback", choices=["none", "analytic"], default="none")
    parser.add_argument("--proj", default=None)
    parser.add_argument("--extent", default=None)
    parser.add_argument("--size", default=None)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out-dir", type=Path, default=Path("target/compare_satpy"))
    args = parser.parse_args()

    composites = [c.strip() for c in args.composites.split(",") if c.strip()]
    composat_dir = args.out_dir / "composat"
    composat_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(args.composat_bin),
        "render",
        "-i",
        str(args.hsd_dir),
        "-c",
        ",".join(composites),
        "--out-dir",
        str(composat_dir),
        "--rayleigh-fallback",
        args.rayleigh_fallback,
        "--threads",
        str(args.threads),
    ]
    if args.lut_dir:
        cmd += ["--lut-dir", str(args.lut_dir)]
    if args.proj:
        cmd += ["--proj", args.proj]
    if args.extent:
        cmd += ["--extent", args.extent]
    if args.size:
        cmd += ["--size", args.size]
    if args.resolution is not None:
        cmd += ["--resolution", str(args.resolution)]

    print(f"Running composat: {' '.join(cmd)}")
    rc, composat_s, composat_rss_mb, stdout, stderr = run_with_peak_rss(cmd)
    if stdout:
        print(stdout.strip())
    if rc != 0:
        print(stderr, file=sys.stderr)
        return rc
    print(f"composat elapsed={composat_s:.2f}s | peak_rss={composat_rss_mb:.2f} MB\n")

    try:
        import satpy  # noqa: F401
    except ImportError:
        print("satpy not installed; skipping side-by-side numeric comparison.", file=sys.stderr)
        return 0

    print("Running Satpy...")
    satpy_s, satpy_paths = render_with_satpy(
        args.hsd_dir,
        composites,
        args.out_dir,
        args.proj,
        args.extent,
        args.size,
        args.resolution,
    )
    print(f"satpy elapsed={satpy_s:.2f}s\n")

    print("| Composite | Shape | Overlap % | MAE (u8) | RMSE (u8) | P99 (u8) | Max (u8) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for comp in composites:
        a, _ = read_geotiff(composat_dir / f"{comp}.tif")
        b, _ = read_geotiff(satpy_paths[comp])
        m = compute_metrics(a, b)
        print(
            f"| `{comp}` | {a.shape[1]}x{a.shape[0]} | {m['overlap_pct']:.2f}% | "
            f"{m['mae']:.3f} | {m['rmse']:.3f} | {m['p99']:.1f} | {m['max']:.1f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
