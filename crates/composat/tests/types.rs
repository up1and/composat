use std::fmt::Debug;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use composat::store::{mib_to_bytes, parse_memory_limit_bytes, DEFAULT_LRU_BUDGET_BYTES};
use composat::{
    BandStoreMode, BigTiffMode, CalibMode, Compression, OutputFormat, PixelFormat,
    PixelFormatMode, RayleighMode, ResampleMethod, TiffLayout,
};

fn assert_parse<T: FromStr + PartialEq + Debug>(ok: &[(&str, T)], err: &[&str]) {
    for (s, exp) in ok {
        let got = T::from_str(s).unwrap_or_else(|_| panic!("expected Ok for '{s}'"));
        assert_eq!(&got, exp, "input '{s}'");
    }
    for s in err {
        assert!(T::from_str(s).is_err(), "expected Err for '{s}'");
    }
}

#[test]
fn test_core_enum_from_str() {
    assert_parse(&[("none", Compression::None), (" DEFLATE ", Compression::Deflate), ("Lzw", Compression::Lzw), ("zstd", Compression::Zstd)], &["lz4"]);
    assert_parse(&[("auto", BigTiffMode::Auto), (" NEVER ", BigTiffMode::Never), ("Always", BigTiffMode::Always)], &["maybe"]);
    assert_parse(&[("nearest", ResampleMethod::Nearest), (" Bilinear ", ResampleMethod::Bilinear)], &["cubic"]);
    assert_parse(&[("nominal", CalibMode::Nominal), (" UPDATE ", CalibMode::Update)], &["raw"]);
    assert_parse(&[("lut_required", RayleighMode::LutRequired), (" lut-or-analytic ", RayleighMode::LutOrAnalytic), ("ANALYTIC-ONLY", RayleighMode::AnalyticOnly)], &["disabled"]);

    assert_parse(
        &[("rgba8", PixelFormat::Rgba8), (" RGB8 ", PixelFormat::Rgb8 { nodata: 0 }), ("float32", PixelFormat::Float32)],
        &["uint16"],
    );
    assert_eq!(PixelFormat::from_str("Gray8").unwrap().with_nodata(7), PixelFormat::Gray8 { nodata: 7 });
    assert_eq!(PixelFormat::parse_with_nodata("rgb8", 255).unwrap(), PixelFormat::Rgb8 { nodata: 255 });
    assert_eq!(PixelFormat::Rgba8.with_nodata(9), PixelFormat::Rgba8);
    assert_eq!(PixelFormat::Rgba8.name(), "rgba8");
    for (pf, s) in [(PixelFormat::Rgb8 { nodata: 7 }, "rgb8"), (PixelFormat::Gray8 { nodata: 9 }, "gray8"), (PixelFormat::Float32, "float32")] {
        assert_eq!(pf.to_string(), s);
    }

    assert_eq!(PixelFormatMode::default(), PixelFormatMode::Auto { nodata: 0 });
    assert_eq!(PixelFormatMode::from(PixelFormat::Rgb8 { nodata: 3 }), PixelFormatMode::Explicit(PixelFormat::Rgb8 { nodata: 3 }));
    assert_parse(&[(" AUTO ", PixelFormatMode::Auto { nodata: 0 })], &["uint16"]);
    assert_eq!(PixelFormatMode::parse_with_nodata("auto", 11).unwrap(), PixelFormatMode::Auto { nodata: 11 });
    assert_eq!(PixelFormatMode::parse_with_nodata("gray8", 5).unwrap(), PixelFormatMode::Explicit(PixelFormat::Gray8 { nodata: 5 }));
    assert_eq!((PixelFormatMode::Auto { nodata: 11 }.to_string(), PixelFormatMode::Explicit(PixelFormat::Float32).to_string()), ("auto".into(), "float32".into()));

    let bs = TiffLayout::DEFAULT_BLOCK_SIZE;
    assert_parse(
        &[("tiled", TiffLayout::Tiled { tile_width: bs, tile_height: bs }), (" STRIPPED ", TiffLayout::Stripped { rows_per_strip: bs })],
        &["chunked"],
    );
    assert!(TiffLayout::tiled(0).is_err() && TiffLayout::stripped(0).is_err());
    assert_eq!(TiffLayout::from_options(256, None).unwrap(), TiffLayout::Tiled { tile_width: 256, tile_height: 256 });
    assert_eq!(TiffLayout::from_options(256, Some(64)).unwrap(), TiffLayout::Stripped { rows_per_strip: 64 });
    assert_eq!(TiffLayout::from_str("stripped").unwrap().with_block_size(128).unwrap(), TiffLayout::Stripped { rows_per_strip: 128 });

    assert_parse(
        &[
            ("auto", BandStoreMode::auto()),
            ("spill", BandStoreMode::SpillBacked { cache_dir: None, lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES }),
            ("memory_bounded", BandStoreMode::MemoryBounded { max_memory_bytes: DEFAULT_LRU_BUDGET_BYTES, spill_dir: None }),
            ("chunk-cached", BandStoreMode::ChunkCached { lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES }),
        ],
        &["native-streaming", "streaming", "disk"],
    );
    assert_eq!(
        BandStoreMode::parse_with_options("memory", Some(128), Some(PathBuf::from("/tmp/spill"))).unwrap(),
        BandStoreMode::MemoryBounded { max_memory_bytes: 128, spill_dir: Some(PathBuf::from("/tmp/spill")) }
    );

    assert_eq!(mib_to_bytes(2).unwrap(), 2 * 1024 * 1024);
    assert!(mib_to_bytes(usize::MAX).is_err());
    for (s, exp) in [("512", 512 << 20), ("64M", 64 << 20), ("64mib", 64 << 20), ("2G", 2 << 30), ("1GiB", 1 << 30), ("16K", 16 << 10), ("32KiB", 32 << 10), ("4096B", 4096)] {
        assert_eq!(parse_memory_limit_bytes(s).unwrap(), exp, "{s}");
    }
    for bad in ["", "abc", &format!("{}G", usize::MAX)] {
        assert!(parse_memory_limit_bytes(bad).is_err(), "{bad}");
    }

    assert_parse(
        &[
            ("geotiff", OutputFormat::GeoTiff), (" TIF ", OutputFormat::GeoTiff), ("tiff", OutputFormat::GeoTiff),
            (" PNG ", OutputFormat::Png), (" WebP ", OutputFormat::Webp),
            ("netcdf", OutputFormat::NetCdf), ("nc", OutputFormat::NetCdf), (" NC4 ", OutputFormat::NetCdf), ("netcdf4", OutputFormat::NetCdf),
        ],
        &["bmp"],
    );
    for (fmt, name, ext) in [(OutputFormat::GeoTiff, "geotiff", "tif"), (OutputFormat::Png, "png", "png"), (OutputFormat::Webp, "webp", "webp"), (OutputFormat::NetCdf, "netcdf", "nc")] {
        assert_eq!((fmt.to_string(), fmt.extension()), (name.to_string(), ext));
    }
    for (p, exp) in [("out.tif", OutputFormat::GeoTiff), ("out.TIFF", OutputFormat::GeoTiff), ("out.png", OutputFormat::Png), ("out.PNG", OutputFormat::Png), ("out.webp", OutputFormat::Webp), ("out.WEBP", OutputFormat::Webp), ("out.nc", OutputFormat::NetCdf), ("out.NC", OutputFormat::NetCdf), ("out.nc4", OutputFormat::NetCdf)] {
        assert_eq!(OutputFormat::from_path(Path::new(p)).unwrap(), exp, "{p}");
    }
    for bad in ["out.bmp", "out_no_ext"] {
        assert!(OutputFormat::from_path(Path::new(bad)).is_err(), "{bad}");
    }
}
