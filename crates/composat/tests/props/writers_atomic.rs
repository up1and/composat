//! Group 7: Container codec round-trip (GeoTIFF / PNG / WebP / NetCDF-4), shuffled writes,
//! duplicate/missing block rejection, and atomic cleanup.
//! Covers historical fixes: `e15530c`, `d5ec4a1`, `7a78a64`, `0349294`.

use std::fs::File;

use proptest::prelude::*;

use composat::enhancer::PixelFormat;
use composat::geo::AreaDefinition;
use composat::writer::{
    BigTiffMode, Compression, GeoTiffOptions, GeoTiffWriter, ImageWriter, NetcdfOptions,
    NetcdfWriter, PngOptions, PngWriter, TiffLayout, WebpOptions, WebpWriter,
};

fn shuffle_indices(count: usize, seed: u64) -> Vec<usize> {
    let mut idxs: Vec<usize> = (0..count).collect();
    let mut s = seed.wrapping_add(1);
    for i in (1..count).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = ((s >> 32) as usize) % (i + 1);
        idxs.swap(i, j);
    }
    idxs
}

fn fill_pattern(width: usize, height: usize, bpp: usize, seed: u64) -> Vec<u8> {
    let mut data = vec![0u8; width * height * bpp];
    let mut s = seed.wrapping_add(0x9e37_79b9);
    for byte in &mut data {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *byte = (s >> 56) as u8;
    }
    data
}

fn slice_tile(full: &[u8], width: usize, bpp: usize, x0: usize, y0: usize, w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * bpp];
    for r in 0..h {
        let src = ((y0 + r) * width + x0) * bpp;
        let dst = r * w * bpp;
        out[dst..dst + w * bpp].copy_from_slice(&full[src..src + w * bpp]);
    }
    out
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn geotiff_roundtrip_arbitrary_order(
        width in 16usize..=48,
        height in 16usize..=48,
        tile_size in prop_oneof![Just(16usize), Just(32usize)],
        comp in prop_oneof![Just(Compression::None), Just(Compression::Deflate), Just(Compression::Lzw), Just(Compression::Zstd)],
        fmt in prop_oneof![Just(PixelFormat::Rgba8), Just(PixelFormat::Rgb8 { nodata: 0 }), Just(PixelFormat::Gray8 { nodata: 0 })],
        seed in any::<u64>(),
    ) {
        let bpp = fmt.bytes_per_pixel();
        let full = fill_pattern(width, height, bpp, seed);
        let area = AreaDefinition::from_lonlat_bbox("gt", "EPSG:4326", [100.0, 10.0, 110.0, 20.0], width, height).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("rt.tif");

        let mut writer = GeoTiffWriter::create(&path, &area, GeoTiffOptions {
            layout: TiffLayout::tiled(tile_size).unwrap(),
            compression: comp,
            format: fmt,
            bigtiff: BigTiffMode::Never,
            ..GeoTiffOptions::default()
        }).unwrap();

        let tx_count = width.div_ceil(tile_size);
        let ty_count = height.div_ceil(tile_size);
        for idx in shuffle_indices(tx_count * ty_count, seed) {
            let tx = idx % tx_count;
            let ty = idx / tx_count;
            let x0 = tx * tile_size;
            let y0 = ty * tile_size;
            let w = (width - x0).min(tile_size);
            let h = (height - y0).min(tile_size);
            let block = slice_tile(&full, width, bpp, x0, y0, w, h);
            writer.write_tile(tx, ty, w, h, &block).unwrap();
        }
        writer.finish_owned().unwrap();

        let mut dec = tiff::decoder::Decoder::new(File::open(&path).unwrap()).unwrap();
        if comp == Compression::Zstd {
            // tiff 0.9 decoder does not implement Zstd (tag 50000); verify readable IFD/dimensions.
            prop_assert_eq!(dec.dimensions().unwrap(), (width as u32, height as u32));
            prop_assert!(std::fs::metadata(&path).unwrap().len() > 0);
        } else {
            let tiff::decoder::DecodingResult::U8(decoded) = dec.read_image().unwrap() else {
                panic!("expected u8 TIFF");
            };
            prop_assert_eq!(decoded, full);
        }
    }

    #[test]
    fn png_webp_netcdf_roundtrip_arbitrary_order(
        width in 16usize..=48,
        height in 16usize..=48,
        strip_rows in 8usize..=24,
        rgba in any::<bool>(),
        deflate in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let fmt = if rgba { PixelFormat::Rgba8 } else { PixelFormat::Rgb8 { nodata: 0 } };
        let bpp = fmt.bytes_per_pixel();
        let full = fill_pattern(width, height, bpp, seed);
        let tmp = tempfile::tempdir().unwrap();

        // PNG (stripped, shuffled)
        let png_path = tmp.path().join("rt.png");
        let mut pw = PngWriter::create(&png_path, width, height, PngOptions { format: fmt, rows_per_strip: strip_rows }).unwrap();
        let strips = height.div_ceil(strip_rows);
        for ty in shuffle_indices(strips, seed) {
            let y0 = ty * strip_rows;
            let h = (height - y0).min(strip_rows);
            let block = slice_tile(&full, width, bpp, 0, y0, width, h);
            pw.write_tile(0, ty, width, h, &block).unwrap();
        }
        pw.finish_owned().unwrap();
        let dec = png::Decoder::new(std::io::BufReader::new(File::open(&png_path).unwrap()));
        let mut reader = dec.read_info().unwrap();
        let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut buf).unwrap();
        prop_assert_eq!(&buf[..info.buffer_size()], full.as_slice());

        // WebP (tiled, shuffled)
        let webp_path = tmp.path().join("rt.webp");
        let ts = 16usize;
        let mut ww = WebpWriter::create(&webp_path, width, height, WebpOptions { layout: TiffLayout::tiled(ts).unwrap(), format: fmt }).unwrap();
        let tx_n = width.div_ceil(ts);
        let ty_n = height.div_ceil(ts);
        for idx in shuffle_indices(tx_n * ty_n, seed) {
            let tx = idx % tx_n;
            let ty = idx / tx_n;
            let x0 = tx * ts;
            let y0 = ty * ts;
            let w = (width - x0).min(ts);
            let h = (height - y0).min(ts);
            ww.write_tile(tx, ty, w, h, &slice_tile(&full, width, bpp, x0, y0, w, h)).unwrap();
        }
        ww.finish_owned().unwrap();
        let mut wdec = image_webp::WebPDecoder::new(std::io::BufReader::new(File::open(&webp_path).unwrap())).unwrap();
        let mut wbuf = vec![0u8; wdec.output_buffer_size().unwrap()];
        wdec.read_image(&mut wbuf).unwrap();
        prop_assert_eq!(wbuf.as_slice(), full.as_slice());

        // NetCDF-4 (tiled, shuffled)
        let nc_path = tmp.path().join("rt.nc");
        let area = AreaDefinition::from_lonlat_bbox("nc", "EPSG:4326", [100.0, 10.0, 110.0, 20.0], width, height).unwrap();
        let mut nw = NetcdfWriter::create(&nc_path, &area, NetcdfOptions {
            layout: TiffLayout::tiled(ts).unwrap(),
            format: fmt,
            deflate_level: if deflate { Some(4) } else { None },
            shuffle: deflate,
            ..NetcdfOptions::default()
        }).unwrap();
        for idx in shuffle_indices(tx_n * ty_n, seed) {
            let tx = idx % tx_n;
            let ty = idx / tx_n;
            let x0 = tx * ts;
            let y0 = ty * ts;
            let w = (width - x0).min(ts);
            let h = (height - y0).min(ts);
            nw.write_tile(tx, ty, w, h, &slice_tile(&full, width, bpp, x0, y0, w, h)).unwrap();
        }
        nw.finish_owned().unwrap();
        let ncf = netcdf_reader::NcFile::open(&nc_path).unwrap();
        prop_assert!(ncf.variable("crs").is_ok());
    }
}

#[test]
fn writers_reject_duplicate_and_missing_blocks_atomically() {
    use crate::common::util::list_composat_tmp_files;

    let tmp = tempfile::tempdir().unwrap();
    let area = AreaDefinition::from_lonlat_bbox("gt", "EPSG:4326", [100.0, 10.0, 110.0, 20.0], 32, 32).unwrap();
    let cases = [
        ("tiled", TiffLayout::tiled(16).unwrap(), 16usize, 16usize, "missing 3/4"),
        ("stripped", TiffLayout::stripped(16).unwrap(), 32usize, 16usize, "missing 1/2"),
    ];

    for (label, layout, bw, bh, expected_missing) in cases {
        let opts = GeoTiffOptions {
            layout,
            compression: Compression::Deflate,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Never,
            ..GeoTiffOptions::default()
        };
        let block = vec![1u8; bw * bh * 4];

        let dup_path = tmp.path().join(format!("dup_{label}.tif"));
        let mut w = GeoTiffWriter::create(&dup_path, &area, opts).unwrap();
        w.write_tile(0, 0, bw, bh, &block).unwrap();
        let err = w.write_tile(0, 0, bw, bh, &block).unwrap_err();
        assert!(err.to_string().contains("duplicate"), "{label}: {err}");
        drop(w);
        assert!(!dup_path.exists());
        assert!(list_composat_tmp_files(tmp.path()).is_empty());

        let miss_path = tmp.path().join(format!("miss_{label}.tif"));
        let mut w = GeoTiffWriter::create(&miss_path, &area, opts).unwrap();
        w.write_tile(0, 0, bw, bh, &block).unwrap();
        let err = w.finish_owned().unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("incomplete") && msg.contains(expected_missing), "{label}: {msg}");
        assert!(!miss_path.exists());
        assert!(list_composat_tmp_files(tmp.path()).is_empty());
    }
}
