use std::path::Path;

use composat::{
    BandStoreMode, BigTiffMode, Compression, PixelFormat, PixelFormatMode,
    TiffLayout,
};

#[test]
fn test_core_enum_from_str() {
    use std::str::FromStr;
    use composat::{CalibMode, RayleighMode, ResampleMethod};

    assert_eq!(Compression::from_str("none").unwrap(), Compression::None);
    assert_eq!(Compression::from_str(" DEFLATE ").unwrap(), Compression::Deflate);
    assert_eq!(Compression::from_str("Lzw").unwrap(), Compression::Lzw);
    assert_eq!(Compression::from_str("zstd").unwrap(), Compression::Zstd);
    assert!(Compression::from_str("lz4").is_err());

    assert_eq!(BigTiffMode::from_str("auto").unwrap(), BigTiffMode::Auto);
    assert_eq!(BigTiffMode::from_str(" NEVER ").unwrap(), BigTiffMode::Never);
    assert_eq!(BigTiffMode::from_str("Always").unwrap(), BigTiffMode::Always);
    assert!(BigTiffMode::from_str("maybe").is_err());

    assert_eq!(ResampleMethod::from_str("nearest").unwrap(), ResampleMethod::Nearest);
    assert_eq!(ResampleMethod::from_str(" Bilinear ").unwrap(), ResampleMethod::Bilinear);
    assert!(ResampleMethod::from_str("cubic").is_err());

    assert_eq!(CalibMode::from_str("nominal").unwrap(), CalibMode::Nominal);
    assert_eq!(CalibMode::from_str(" UPDATE ").unwrap(), CalibMode::Update);
    assert!(CalibMode::from_str("raw").is_err());

    assert_eq!(RayleighMode::from_str("lut_required").unwrap(), RayleighMode::LutRequired);
    assert_eq!(RayleighMode::from_str(" lut-or-analytic ").unwrap(), RayleighMode::LutOrAnalytic);
    assert_eq!(RayleighMode::from_str("ANALYTIC-ONLY").unwrap(), RayleighMode::AnalyticOnly);
    assert!(RayleighMode::from_str("disabled").is_err());

    // PixelFormat FromStr + nodata helpers
    assert_eq!(PixelFormat::from_str("rgba8").unwrap(), PixelFormat::Rgba8);
    assert_eq!(
        PixelFormat::from_str(" RGB8 ").unwrap(),
        PixelFormat::Rgb8 { nodata: 0 }
    );
    assert_eq!(
        PixelFormat::from_str("Gray8").unwrap().with_nodata(7),
        PixelFormat::Gray8 { nodata: 7 }
    );
    assert_eq!(
        PixelFormat::parse_with_nodata("rgb8", 255).unwrap(),
        PixelFormat::Rgb8 { nodata: 255 }
    );
    assert_eq!(PixelFormat::from_str("float32").unwrap(), PixelFormat::Float32);
    assert_eq!(
        PixelFormat::Rgba8.with_nodata(9),
        PixelFormat::Rgba8
    );
    assert!(PixelFormat::from_str("uint16").is_err());
    assert_eq!(PixelFormat::Rgba8.name(), "rgba8");
    assert_eq!(PixelFormat::Rgb8 { nodata: 7 }.to_string(), "rgb8");
    assert_eq!(PixelFormat::Gray8 { nodata: 9 }.to_string(), "gray8");
    assert_eq!(PixelFormat::Float32.to_string(), "float32");

    // PixelFormatMode FromStr + nodata + Display + From<PixelFormat>
    assert_eq!(PixelFormatMode::default(), PixelFormatMode::Auto { nodata: 0 });
    assert_eq!(
        PixelFormatMode::from(PixelFormat::Rgb8 { nodata: 3 }),
        PixelFormatMode::Explicit(PixelFormat::Rgb8 { nodata: 3 })
    );
    assert_eq!(
        PixelFormatMode::from_str(" AUTO ").unwrap(),
        PixelFormatMode::Auto { nodata: 0 }
    );
    assert_eq!(
        PixelFormatMode::parse_with_nodata("auto", 11).unwrap(),
        PixelFormatMode::Auto { nodata: 11 }
    );
    assert_eq!(
        PixelFormatMode::parse_with_nodata("gray8", 5).unwrap(),
        PixelFormatMode::Explicit(PixelFormat::Gray8 { nodata: 5 })
    );
    assert_eq!(PixelFormatMode::Auto { nodata: 11 }.to_string(), "auto");
    assert_eq!(PixelFormatMode::Explicit(PixelFormat::Float32).to_string(), "float32");
    assert!(PixelFormatMode::from_str("uint16").is_err());

    // TiffLayout FromStr + builders
    assert_eq!(
        TiffLayout::from_str("tiled").unwrap(),
        TiffLayout::Tiled {
            tile_width: TiffLayout::DEFAULT_BLOCK_SIZE,
            tile_height: TiffLayout::DEFAULT_BLOCK_SIZE,
        }
    );
    assert_eq!(
        TiffLayout::from_str(" STRIPPED ").unwrap(),
        TiffLayout::Stripped {
            rows_per_strip: TiffLayout::DEFAULT_BLOCK_SIZE,
        }
    );
    assert!(TiffLayout::from_str("chunked").is_err());
    assert!(TiffLayout::tiled(0).is_err());
    assert!(TiffLayout::stripped(0).is_err());
    assert_eq!(
        TiffLayout::from_options(256, None).unwrap(),
        TiffLayout::Tiled {
            tile_width: 256,
            tile_height: 256,
        }
    );
    assert_eq!(
        TiffLayout::from_options(256, Some(64)).unwrap(),
        TiffLayout::Stripped { rows_per_strip: 64 }
    );
    assert_eq!(
        TiffLayout::from_str("stripped")
            .unwrap()
            .with_block_size(128)
            .unwrap(),
        TiffLayout::Stripped {
            rows_per_strip: 128
        }
    );

    // BandStoreMode FromStr + parse_with_options
    use composat::store::{mib_to_bytes, parse_memory_limit_bytes, DEFAULT_LRU_BUDGET_BYTES};
    assert_eq!(BandStoreMode::from_str("auto").unwrap(), BandStoreMode::auto());
    assert_eq!(
        BandStoreMode::from_str("native-streaming").unwrap(),
        BandStoreMode::NativeStreaming
    );
    assert_eq!(
        BandStoreMode::from_str("streaming").unwrap(),
        BandStoreMode::NativeStreaming
    );
    assert_eq!(
        BandStoreMode::from_str("spill").unwrap(),
        BandStoreMode::SpillBacked {
            cache_dir: None,
            lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES,
        }
    );
    assert_eq!(
        BandStoreMode::from_str("memory_bounded").unwrap(),
        BandStoreMode::MemoryBounded {
            max_memory_bytes: DEFAULT_LRU_BUDGET_BYTES,
            spill_dir: None,
        }
    );
    assert_eq!(
        BandStoreMode::from_str("chunk-cached").unwrap(),
        BandStoreMode::ChunkCached {
            lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES,
        }
    );
    assert!(BandStoreMode::from_str("disk").is_err());
    assert!(BandStoreMode::parse_with_options("streaming", Some(16), None).is_err());
    assert!(
        BandStoreMode::parse_with_options("streaming", None, Some(std::path::PathBuf::from("/tmp")))
            .is_err()
    );
    assert!(
        BandStoreMode::parse_with_options("chunk_cached", None, Some(std::path::PathBuf::from("/tmp")))
            .is_err()
    );
    assert_eq!(
        BandStoreMode::parse_with_options(
            "memory",
            Some(128),
            Some(std::path::PathBuf::from("/tmp/spill"))
        )
        .unwrap(),
        BandStoreMode::MemoryBounded {
            max_memory_bytes: 128,
            spill_dir: Some(std::path::PathBuf::from("/tmp/spill")),
        }
    );

    // Memory limit parsing and overflow checks
    assert_eq!(mib_to_bytes(2).unwrap(), 2 * 1024 * 1024);
    assert!(mib_to_bytes(usize::MAX).is_err());
    assert_eq!(parse_memory_limit_bytes("512").unwrap(), 512 * 1024 * 1024);
    assert_eq!(parse_memory_limit_bytes("64M").unwrap(), 64 * 1024 * 1024);
    assert_eq!(parse_memory_limit_bytes("64mib").unwrap(), 64 * 1024 * 1024);
    assert_eq!(parse_memory_limit_bytes("2G").unwrap(), 2 * 1024 * 1024 * 1024);
    assert_eq!(parse_memory_limit_bytes("1GiB").unwrap(), 1024 * 1024 * 1024);
    assert_eq!(parse_memory_limit_bytes("16K").unwrap(), 16 * 1024);
    assert_eq!(parse_memory_limit_bytes("32KiB").unwrap(), 32 * 1024);
    assert_eq!(parse_memory_limit_bytes("4096B").unwrap(), 4096);
    assert!(parse_memory_limit_bytes("").is_err());
    assert!(parse_memory_limit_bytes("abc").is_err());
    assert!(parse_memory_limit_bytes(&format!("{}G", usize::MAX)).is_err());

    // OutputFormat FromStr + Display + from_path
    use composat::OutputFormat;
    assert_eq!(OutputFormat::from_str("geotiff").unwrap(), OutputFormat::GeoTiff);
    assert_eq!(OutputFormat::from_str(" TIF ").unwrap(), OutputFormat::GeoTiff);
    assert_eq!(OutputFormat::from_str("tiff").unwrap(), OutputFormat::GeoTiff);
    assert_eq!(OutputFormat::from_str(" PNG ").unwrap(), OutputFormat::Png);
    assert_eq!(OutputFormat::from_str(" WebP ").unwrap(), OutputFormat::Webp);
    assert_eq!(OutputFormat::from_str("netcdf").unwrap(), OutputFormat::NetCdf);
    assert_eq!(OutputFormat::from_str("nc").unwrap(), OutputFormat::NetCdf);
    assert_eq!(OutputFormat::from_str(" NC4 ").unwrap(), OutputFormat::NetCdf);
    assert_eq!(OutputFormat::from_str("netcdf4").unwrap(), OutputFormat::NetCdf);
    assert!(OutputFormat::from_str("bmp").is_err());
    assert_eq!(OutputFormat::GeoTiff.to_string(), "geotiff");
    assert_eq!(OutputFormat::Png.to_string(), "png");
    assert_eq!(OutputFormat::Webp.to_string(), "webp");
    assert_eq!(OutputFormat::NetCdf.to_string(), "netcdf");
    assert_eq!(OutputFormat::GeoTiff.extension(), "tif");
    assert_eq!(OutputFormat::Png.extension(), "png");
    assert_eq!(OutputFormat::Webp.extension(), "webp");
    assert_eq!(OutputFormat::NetCdf.extension(), "nc");
    assert_eq!(OutputFormat::from_path(Path::new("out.tif")).unwrap(), OutputFormat::GeoTiff);
    assert_eq!(OutputFormat::from_path(Path::new("out.TIFF")).unwrap(), OutputFormat::GeoTiff);
    assert_eq!(OutputFormat::from_path(Path::new("out.png")).unwrap(), OutputFormat::Png);
    assert_eq!(OutputFormat::from_path(Path::new("out.PNG")).unwrap(), OutputFormat::Png);
    assert_eq!(OutputFormat::from_path(Path::new("out.webp")).unwrap(), OutputFormat::Webp);
    assert_eq!(OutputFormat::from_path(Path::new("out.WEBP")).unwrap(), OutputFormat::Webp);
    assert_eq!(OutputFormat::from_path(Path::new("out.nc")).unwrap(), OutputFormat::NetCdf);
    assert_eq!(OutputFormat::from_path(Path::new("out.NC")).unwrap(), OutputFormat::NetCdf);
    assert_eq!(OutputFormat::from_path(Path::new("out.nc4")).unwrap(), OutputFormat::NetCdf);
    assert!(OutputFormat::from_path(Path::new("out.bmp")).is_err());
    assert!(OutputFormat::from_path(Path::new("out_no_ext")).is_err());
}
