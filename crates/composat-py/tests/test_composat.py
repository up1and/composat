import bz2
import json
import struct
import tempfile
import unittest
from pathlib import Path

import composat

BLOCK1_LEN = 282
BLOCK2_LEN = 50
BLOCK3_LEN = 127
BLOCK4_LEN = 139
BLOCK5_LEN = 147
BLOCK6_LEN = 259
BLOCK7_LEN = 47


def _ascii(text: str, length: int) -> bytes:
    raw = text.encode("ascii")[:length]
    return raw.ljust(length, b" ")


def _write_synth_ir_bz2(
    path: Path,
    band_number: int = 13,
    wavelength_um: float = 10.407,
    width: int = 32,
    height: int = 32,
) -> None:
    pixels = [1000] * (width * height)
    total_header_len = (
        BLOCK1_LEN
        + BLOCK2_LEN
        + BLOCK3_LEN
        + BLOCK4_LEN
        + BLOCK5_LEN
        + BLOCK6_LEN
        + BLOCK7_LEN
    )
    total_data_len = len(pixels) * 2
    buf = bytearray()

    # Block #1 (282 bytes)
    buf += struct.pack("<BHHB", 1, BLOCK1_LEN, 11, 0)
    buf += _ascii("Himawari-9", 16)
    buf += _ascii("MSC", 16)
    buf += _ascii("FLDK", 4)
    buf += _ascii("  ", 2)
    buf += struct.pack("<HdddII", 220, 61399.097, 61399.098, 61399.099, total_header_len, total_data_len)
    buf += b"\x00" * 4
    buf += _ascii("1.3", 32)
    buf += _ascii(path.name, 128)
    buf += b"\x00" * 40

    # Block #2 (50 bytes)
    buf += struct.pack("<BHHHHB", 2, BLOCK2_LEN, 16, width, height, 0)
    buf += b"\x00" * 40

    # Block #3 (127 bytes)
    buf += struct.pack(
        "<BHdIIffdddddddHH",
        3,
        BLOCK3_LEN,
        140.7,
        20_466_275,
        20_466_275,
        width / 2.0 + 0.5,
        height / 2.0 + 0.5,
        42164.0,
        6378.137,
        6356.7523,
        0.00669438444,
        0.993305616,
        1.006739501,
        1737122264.0,
        1,
        4,
    )
    buf += b"\x00" * 40

    # Block #4 (139 bytes)
    buf += struct.pack("<BH", 4, BLOCK4_LEN)
    buf += struct.pack("<dddddddddddd", 61399.0975, 140.7, 0.0, 42164.0, 140.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    buf += b"\x00" * 40

    # Block #5 (147 bytes, IR constants)
    buf += struct.pack(
        "<BHHdHHHddddddddddd",
        5,
        BLOCK5_LEN,
        band_number,
        wavelength_um,
        12,
        65535,
        65534,
        0.0,  # gain
        7.0,  # offset (radiance)
        0.0,  # c0
        1.0,  # c1
        0.0,  # c2
        0.0,
        0.0,
        0.0,
        299_792_458.0,
        6.626_070_15e-34,
        1.380_649e-23,
    )
    buf += b"\x00" * 40

    # Block #6 (259 bytes)
    buf += struct.pack("<BH", 6, BLOCK6_LEN)
    buf += b"\x00" * (BLOCK6_LEN - 3)

    # Block #7 (47 bytes)
    buf += struct.pack("<BHBBH", 7, BLOCK7_LEN, 1, 1, 1)
    buf += b"\x00" * 40

    # Pixel payload (uint16 LE)
    buf += struct.pack(f"<{len(pixels)}H", *pixels)

    path.write_bytes(bz2.compress(bytes(buf)))


class ComposatBindingTest(unittest.TestCase):
    def test_segments_for_bbox(self) -> None:
        self.assertEqual(
            composat.segments_for_bbox("ahi", [75.0, 0.0, 160.0, 55.0]),
            [1, 2, 3, 4, 5],
        )
        self.assertEqual(
            composat.segments_for_bbox("ahi", [160.0, -10.0, -160.0, 10.0]),
            composat.segments_for_bbox("ahi", [160.0, -10.0, 200.0, 10.0]),
        )
        for bad in (
            [160.0, 0.0, 160.0, 55.0],
            [180.0, 0.0, -180.0, 55.0],
            [200.0, 0.0, 170.0, 55.0],
        ):
            with self.assertRaises(composat.ComposatError):
                composat.segments_for_bbox("ahi", bad)
        with self.assertRaises(composat.ComposatError):
            composat.segments_for_bbox("fci", [-20.0, -20.0, 20.0, 20.0])
        with self.assertRaises(composat.ComposatError):
            composat.segments_for_bbox("abi", [75.0, 0.0, 160.0, 55.0])
        with self.assertRaises(ValueError):
            composat.segments_for_bbox("unknown", [75.0, 0.0, 160.0, 55.0])

    def test_required_bands(self) -> None:
        single = composat.required_bands("ahi", "dust")
        self.assertIn("B13", single)
        self.assertIn("B15", single)

        multi = composat.required_bands("ahi", ["dust", "dust", "B13"])
        self.assertEqual(len(multi), len(set(multi)))
        self.assertEqual(multi, single)

        abi = composat.required_bands("abi", "dust")
        self.assertIn("C13", abi)
        fci = composat.required_bands("fci", "dust")
        self.assertIn("ir_105", fci)

        with tempfile.TemporaryDirectory() as tmp:
            recipe_path = Path(tmp) / "custom.toml"
            recipe_path.write_text(
                '[composites.custom_ir]\ntype = "rgb_diff"\n'
                'red = { expr = "ir_105", min = 200.0, max = 300.0 }\n'
                'green = { expr = "ir_123", min = 200.0, max = 300.0 }\n'
                'blue = { expr = "ir_105 - ir_123", min = -4.0, max = 4.0 }\n',
                encoding="utf-8",
            )
            custom = composat.required_bands("ahi", "custom_ir", recipes=recipe_path)
            self.assertEqual(custom, ["B13", "B15"])

        with self.assertRaises(ValueError):
            composat.required_bands("unknown", "dust")

    def test_area_definition(self) -> None:
        area = composat.AreaDefinition.from_lonlat_bbox("test", "EPSG:4326", [100.0, 10.0, 140.0, 40.0], 40, 30)
        self.assertEqual(area.name, "test")
        self.assertEqual((area.width, area.height), (40, 30))
        self.assertEqual(area.extent, [100.0, 10.0, 140.0, 40.0])
        self.assertAlmostEqual(area.pixel_size[0], 1.0)
        self.assertAlmostEqual(area.pixel_size[1], 1.0)

        fiji = composat.AreaDefinition.from_lonlat_bbox("fiji", "EPSG:4326", [170.0, -20.0, -170.0, 20.0], 20, 40)
        self.assertEqual(fiji.extent, [170.0, -20.0, 190.0, 20.0])

        area_res = composat.AreaDefinition.from_lonlat_bbox_resolution("res", "EPSG:4326", [100.0, 10.0, 101.0, 11.0], 11132.0)
        self.assertEqual((area_res.width, area_res.height), (10, 10))

        with self.assertRaises(composat.ComposatError):
            composat.AreaDefinition.from_proj4("bad", "EPSG:4326", 0, 10, [0.0, 0.0, 1.0, 1.0])

    def test_scene_open_missing_path(self) -> None:
        missing = "/tmp/definitely_missing_composat_dataset"
        with self.assertRaises(composat.ComposatError):
            composat.Scene.open(missing)

        # store_mode validation runs before any disk I/O (ValueError, not ComposatError).
        for kwargs in (
            {"store_mode": "bogus"},
            {"store_mode": "streaming", "memory_mb": 16},
            {"store_mode": "streaming", "spill_dir": "/tmp/s"},
            {"store_mode": "spill"},
            {"store_mode": "chunk_cached"},
            {"store_mode": "chunk_cached", "spill_dir": "/tmp/s"},
        ):
            with self.assertRaises(ValueError):
                composat.Scene.open(missing, **kwargs)

    def test_scene_hsd_render_cog_and_cache_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hsd_path = root / "HS_H09_20261225_0220_B13_FLDK_R20_S0110.DAT.bz2"
            _write_synth_ir_bz2(hsd_path, band_number=13, wavelength_um=10.407, width=32, height=32)

            # Scene.open accepts a directory, a single file, or a homogeneous file list.
            dir_scene = composat.Scene.open(root)
            self.assertEqual(dir_scene.sensor, "AHI")
            self.assertEqual(dir_scene.available_bands, ["B13"])

            single_scene = composat.Scene.open(str(hsd_path))
            self.assertEqual(single_scene.sensor, "AHI")
            self.assertEqual(single_scene.available_bands, ["B13"])

            with self.assertRaises(composat.ComposatError):
                composat.Scene.open([])

            scene = composat.Scene.open([hsd_path], store_mode="memory", memory_mb=16)
            self.assertEqual(scene.sensor, "AHI")
            self.assertEqual(scene.platform, "Himawari-9")
            self.assertEqual(scene.available_bands, ["B13"])
            self.assertIn("dust", scene.composites)
            self.assertEqual(scene.native_resolution("B13"), 2000)
            self.assertEqual(scene.native_resolution("ir_105"), 2000)
            with self.assertRaises(composat.ComposatError):
                scene.native_resolution("no_such_comp")
            with self.assertRaises(composat.ComposatError):
                scene.native_resolution("true_color")

            # Use a tiny EPSG:4326 area inside the synthetic disk to exercise persistent BandStore caching.
            area = composat.AreaDefinition.from_lonlat_bbox("mini", "EPSG:4326", [139.0, -1.0, 142.0, 1.0], 16, 16)
            out1 = root / "b13_cog.tif"
            r1 = scene.render(
                "B13",
                out1,
                target_area=area,
                format="float32",
                tile_size=16,
                cog=True,
                rayleigh="lut-or-analytic",
            )
            self.assertTrue(out1.exists() and out1.stat().st_size > 0)
            self.assertEqual((r1.width, r1.height), (16, 16))
            self.assertEqual(r1.file_bytes, out1.stat().st_size)
            self.assertEqual(r1.overview_count, 0)
            self.assertEqual(r1.pixel_format, "float32")
            self.assertGreaterEqual(r1.prepare_seconds, 0.0)
            self.assertGreaterEqual(r1.render_seconds, 0.0)
            self.assertGreaterEqual(r1.finalize_seconds, 0.0)
            self.assertGreaterEqual(r1.elapsed_seconds, r1.finalize_seconds)
            self.assertGreaterEqual(r1.store_stats.segments_decompressed, 1)
            decompressed_after_first = scene.store_stats().segments_decompressed

            report_dict = r1.to_dict()
            self.assertIsInstance(report_dict["store_stats"], dict)
            self.assertEqual(report_dict["store_stats"], r1.store_stats.to_dict())
            self.assertEqual(report_dict["file_bytes"], r1.file_bytes)
            self.assertEqual(report_dict["pixel_format"], "float32")
            self.assertEqual(report_dict["elapsed_seconds"], r1.elapsed_seconds)
            json.dumps(report_dict)

            # Invalid enum values raise ValueError via core FromStr parsing.
            for kwargs in (
                {"compression": "lz4"},
                {"bigtiff": "maybe"},
                {"resample": "cubic"},
                {"calib": "raw"},
                {"rayleigh": "disabled"},
            ):
                with self.assertRaises(ValueError):
                    scene.render("B13", root / "invalid.tif", target_area=area, **kwargs)

            out2 = root / "b13_a.tif"
            out3 = root / "b13_b.tif"
            r2 = scene.render("B13", out2, target_area=area, format="gray8", tile_size=16, cog=False)
            r3 = scene.render("B13", out3, target_area=area, format="gray8", tile_size=16, cog=False)
            self.assertEqual(r2.composite, "B13")
            self.assertEqual(r3.composite, "B13")
            self.assertTrue(out2.exists() and out3.exists())
            self.assertEqual(r2.store_stats.segments_decompressed, 0)
            self.assertGreater(r2.store_stats.bytes_in_memory, 0)
            self.assertEqual(scene.store_stats().segments_decompressed, decompressed_after_first)

            scene.clear_cache()
            self.assertEqual(scene.store_stats().segments_decompressed, 0)

            # Default store_mode="auto" with stripped native GEOS reuses tiered spill cache across render() calls.
            auto_scene = composat.Scene.open([hsd_path])
            s1 = auto_scene.render("B13", root / "auto_s1.tif", stripped_rows=16, format="gray8")
            s2 = auto_scene.render("B13", root / "auto_s2.tif", stripped_rows=16, format="gray8")
            self.assertEqual(s1.store_stats.segments_decompressed, 1)
            self.assertEqual(s2.store_stats.segments_decompressed, 0)
            self.assertEqual(auto_scene.store_stats().segments_decompressed, 1)

            # Default store_mode="auto" forwards spill_dir and memory_mb.
            auto_spill = root / "auto_spill"
            auto_zero = composat.Scene.open([hsd_path], memory_mb=0, spill_dir=auto_spill)
            az1 = auto_zero.render("B13", root / "az1.tif", target_area=area, tile_size=16, format="gray8")
            az2 = auto_zero.render("B13", root / "az2.tif", target_area=area, tile_size=16, format="gray8")
            self.assertTrue(auto_spill.is_dir())
            self.assertGreater(az1.store_stats.bytes_spilled, 0)
            self.assertEqual(az1.store_stats.segments_decompressed, 1)
            self.assertEqual(az2.store_stats.segments_decompressed, 0)
            self.assertEqual(auto_zero.store_stats().segments_decompressed, 1)
            self.assertEqual(auto_zero.store_stats().lru_hits, 0)

            # Persistent mmap cache_dir survives across distinct Scene instances.
            mmap_cache = root / "mmap_cache"
            cold_scene = composat.Scene.open([hsd_path], cache_dir=mmap_cache)
            c1 = cold_scene.render("B13", root / "mc1.tif", target_area=area, tile_size=16, format="gray8")
            self.assertEqual(c1.store_stats.segments_decompressed, 1)
            self.assertEqual(c1.store_stats.persistent_cache_writes, 1)
            self.assertEqual(c1.store_stats.persistent_cache_hits, 0)
            self.assertEqual(c1.store_stats.bytes_spilled, 0)

            warm_scene = composat.Scene.open([hsd_path], cache_dir=mmap_cache)
            w1 = warm_scene.render("B13", root / "mw1.tif", target_area=area, tile_size=16, format="gray8")
            self.assertEqual(w1.store_stats.segments_decompressed, 0)
            self.assertEqual(w1.store_stats.chunks_decompressed, 0)
            self.assertEqual(w1.store_stats.persistent_cache_writes, 0)
            self.assertEqual(w1.store_stats.persistent_cache_hits, 1)
            self.assertEqual(w1.store_stats.bytes_spilled, 0)
            self.assertIn("block_cache_bytes", w1.store_stats.to_dict())
            self.assertIn("chunks_decompressed", w1.store_stats.to_dict())
            self.assertEqual((root / "mc1.tif").read_bytes(), (root / "mw1.tif").read_bytes())

            auto_cached = composat.Scene.open([hsd_path], memory_mb=16)
            auto_cached.render("B13", root / "ac1.tif", target_area=area, tile_size=16, format="gray8")
            auto_cached.render("B13", root / "ac2.tif", target_area=area, tile_size=16, format="gray8")
            self.assertGreater(auto_cached.store_stats().lru_hits, 0)

            # PNG output inferred from extension and explicit override.
            png_out = root / "b13.png"
            pr = scene.render("B13", png_out, target_area=area, format="gray8")
            self.assertTrue(png_out.exists() and png_out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(pr.output_format, "png")
            self.assertEqual(pr.to_dict()["output_format"], "png")
            self.assertFalse(pr.is_bigtiff)
            self.assertEqual(pr.overview_count, 0)

            png_explicit = root / "b13.out"
            pr2 = scene.render("B13", png_explicit, target_area=area, output_format="png", format="rgba8")
            self.assertTrue(png_explicit.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(pr2.output_format, "png")

            with self.assertRaises(ValueError):
                scene.render("B13", root / "bad.png", target_area=area, output_format="bmp")
            with self.assertRaises(composat.ComposatError):
                scene.render("B13", root / "bad_f32.png", target_area=area, format="float32")
            with self.assertRaises(composat.ComposatError):
                scene.render("B13", root / "bad_cog.png", target_area=area, format="rgba8", cog=True)

            # WebP output inferred from extension and explicit override.
            webp_out = root / "b13.webp"
            wr = scene.render("B13", webp_out, target_area=area, format="rgba8")
            webp_bytes = webp_out.read_bytes()
            self.assertTrue(webp_bytes.startswith(b"RIFF") and webp_bytes[8:12] == b"WEBP")
            self.assertEqual(wr.output_format, "webp")
            self.assertEqual(wr.to_dict()["output_format"], "webp")
            self.assertFalse(wr.is_bigtiff)
            self.assertEqual(wr.overview_count, 0)

            webp_explicit = root / "b13_webp.out"
            wr2 = scene.render("B13", webp_explicit, target_area=area, output_format="webp", format="rgb8")
            webp_explicit_bytes = webp_explicit.read_bytes()
            self.assertTrue(webp_explicit_bytes.startswith(b"RIFF") and webp_explicit_bytes[8:12] == b"WEBP")
            self.assertEqual(wr2.output_format, "webp")

            with self.assertRaises(composat.ComposatError):
                scene.render("B13", root / "bad_gray.webp", target_area=area, format="gray8")
            with self.assertRaises(composat.ComposatError):
                scene.render("B13", root / "bad_f32.webp", target_area=area, format="float32")
            with self.assertRaises(composat.ComposatError):
                scene.render("B13", root / "bad_cog.webp", target_area=area, format="rgba8", cog=True)

            # NetCDF-4 output inferred from extension and explicit override.
            nc_out = root / "b13.nc"
            nr = scene.render("B13", nc_out, target_area=area, format="float32")
            self.assertTrue(nc_out.exists() and nc_out.read_bytes().startswith(b"\x89HDF\r\n\x1a\n"))
            self.assertEqual(nr.output_format, "netcdf")
            self.assertEqual(nr.to_dict()["output_format"], "netcdf")
            self.assertFalse(nr.is_bigtiff)
            self.assertEqual(nr.overview_count, 0)

            nc_explicit = root / "b13_nc.out"
            nr2 = scene.render("B13", nc_explicit, target_area=area, output_format="netcdf", format="rgba8")
            self.assertTrue(nc_explicit.read_bytes().startswith(b"\x89HDF\r\n\x1a\n"))
            self.assertEqual(nr2.output_format, "netcdf")

            with self.assertRaises(composat.ComposatError):
                scene.render("B13", root / "bad_cog.nc", target_area=area, cog=True)
            with self.assertRaises(composat.ComposatError):
                scene.render("B13", root / "bad_lzw.nc", target_area=area, compression="lzw")

            # Default format="auto" selects gray8 for uncolored single-band, rgba8 for colormapped / WebP.
            auto_tif = scene.render("B13", root / "auto_b13.tif", target_area=area)
            self.assertEqual(auto_tif.pixel_format, "gray8")
            self.assertEqual(auto_tif.to_dict()["pixel_format"], "gray8")

            auto_col = scene.render(
                "B13",
                root / "auto_b13_color.tif",
                target_area=area,
                enhancement="ir_clouds_spectral",
            )
            self.assertEqual(auto_col.pixel_format, "rgba8")

            auto_webp = scene.render("B13", root / "auto_b13.webp", target_area=area)
            self.assertEqual(auto_webp.output_format, "webp")
            self.assertEqual(auto_webp.pixel_format, "rgba8")


if __name__ == "__main__":
    unittest.main()
