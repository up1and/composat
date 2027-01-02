use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::band::{BandMeta, CalibMode, CalibrationLut, CalibrationTarget};
use crate::error::{ComposatError, Result};
use crate::reader::agri::discovery::{AgriBandEntry, AGRI_MAX_CHUNK_BYTES, AGRI_MAX_READ_BYTES};
use crate::reader::hdf5_util::{h5_err, open_hdf5_streaming_with_limits, read_h5_full_u16};
use crate::reader::spill::{TieredSlotSpec, TieredU16Decoder, TieredU16Slot};
use crate::reader::{validate_read_rect, BandAccessPattern, BandSource};
use crate::store::{BandStoreContext, SegmentRing, SharedBlockCache, TieredBacking};

/// Chunk size threshold (16 MiB) below which genuinely sub-tiled AGRI files are routed to
/// `Hdf5ChunkedBandSource` instead of the monolithic `TieredU16Slot` path.
pub(crate) const MONOLITHIC_CHUNK_THRESHOLD_BYTES: usize = 16 * 1024 * 1024;

/// Return `Some((chunk_h, chunk_w))` when `entry` is genuinely sub-tiled with chunks `<= 16 MiB`.
pub(crate) fn is_subtiled_small_chunk(entry: &AgriBandEntry) -> Option<(usize, usize)> {
    let (width, height) = (entry.meta.area.width(), entry.meta.area.height());
    let (ch, cw) = entry.chunk_shape?;
    if ch >= height && cw >= width {
        return None;
    }
    let chunk_bytes = ch.min(height).saturating_mul(cw.min(width)).saturating_mul(2);
    (chunk_bytes <= MONOLITHIC_CHUNK_THRESHOLD_BYTES).then_some((ch, cw))
}

struct AgriBandInner {
    entry: AgriBandEntry,
    backing: TieredBacking,
    band_slot: u32,
    cache: Arc<SharedBlockCache>,
    ring: Arc<SegmentRing>,
    slot: Arc<TieredU16Slot>,
    cancelled: AtomicBool,
}

impl TieredU16Decoder for AgriBandInner {
    fn decode_full(&self) -> Result<Vec<u16>> {
        let (width, height) = (self.entry.meta.area.width(), self.entry.meta.area.height());
        let expected_len = width
            .checked_mul(height)
            .ok_or_else(|| ComposatError::Store(format!("AGRI band dimensions overflow: {width}x{height}")))?;
        let file = open_hdf5_streaming_with_limits(
            &self.entry.path,
            AGRI_MAX_CHUNK_BYTES,
            AGRI_MAX_READ_BYTES,
        )?;
        let ds = file
            .dataset(&self.entry.dataset_path)
            .map_err(|e| h5_err(&self.entry.path, e))?;
        read_h5_full_u16(&ds, &self.entry.path, &self.entry.dataset_path, expected_len)
    }
}

/// FY-4B AGRI `BandSource` backed by [`TieredU16Slot`] for monolithic single-chunk HDF5 bands.
pub struct AgriBandSource {
    inner: Arc<AgriBandInner>,
}

impl Drop for AgriBandSource {
    fn drop(&mut self) {
        self.inner.cancelled.store(true, Ordering::Release);
    }
}

impl AgriBandSource {
    pub fn new(entry: AgriBandEntry, ctx: &BandStoreContext) -> Self {
        let stats = Arc::clone(ctx.stats());
        Self {
            inner: Arc::new(AgriBandInner {
                entry,
                backing: ctx.backing().clone(),
                band_slot: ctx.band_slot(),
                cache: Arc::clone(ctx.cache()),
                ring: Arc::clone(ctx.segment_ring()),
                slot: Arc::new(TieredU16Slot::new(stats)),
                cancelled: AtomicBool::new(false),
            }),
        }
    }
}

impl BandSource for AgriBandSource {
    #[inline]
    fn meta(&self) -> &BandMeta {
        &self.inner.entry.meta
    }

    #[inline]
    fn access_pattern(&self) -> BandAccessPattern {
        BandAccessPattern::SequentialSegments
    }

    fn read_rect_raw(&self, x: usize, y: usize, w: usize, h: usize, dst: &mut [u16]) -> Result<()> {
        let inner = &self.inner;
        let (width, height) = (inner.entry.meta.area.width(), inner.entry.meta.area.height());
        if !validate_read_rect(&inner.entry.meta.key, width, height, x, y, w, h, dst.len())? {
            return Ok(());
        }
        let spec = TieredSlotSpec {
            source_path: &inner.entry.path,
            band: &inner.entry.meta.key,
            nominal_resolution_m: inner.entry.meta.nominal_resolution_m,
            cache_tag: &inner.entry.dataset_path,
            width,
            height,
            raw_file: None,
        };
        inner.slot.read_rect(
            &inner.backing,
            &inner.ring,
            &inner.cache,
            inner.band_slot,
            0,
            &inner.cancelled,
            spec,
            inner.as_ref(),
            x,
            y,
            w,
            h,
            dst,
        )
    }

    fn build_calibrator(&self, mode: CalibMode, target: CalibrationTarget) -> Result<CalibrationLut> {
        self.inner.entry.calib.build_lut(mode, target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::band::BandKey;
    use crate::reader::agri::discovery::{test_util::write_synth_agri_file, AgriDataset};
    use crate::reader::SatelliteDataset;
    use crate::store::{BandStore, BandStoreMode};

    fn expected_rect(dim: usize, base_dn: u16, x: usize, y: usize, w: usize, h: usize) -> Vec<u16> {
        let mut out = Vec::with_capacity(w * h);
        for r in 0..h {
            for c in 0..w {
                let idx = (y + r) * dim + (x + c);
                out.push(base_dn + (idx as u16 % 10));
            }
        }
        out
    }

    #[test]
    fn segment_ring_single_flight_spill_evicts_ring_persistent_mmap_and_subtiled_routes_chunked() {
        let dir = tempfile::TempDir::new().unwrap();
        let name = "FY4B-_AGRI--_N_DISK_1050E_L1-_FDI-_MULT_NOM_20261231010000_20261231011459_4000M_V0001.HDF";
        let path = write_synth_agri_file(dir.path(), name, "DISK", 105.0, 112.0, 16, 0, 0, &[(13, 500)], None);
        let ds = Arc::new(AgriDataset::from_files(&[path]).unwrap());
        assert_eq!(ds.access_pattern(), BandAccessPattern::SequentialSegments);
        let c13 = BandKey::new("C13");
        let want = expected_rect(16, 500, 3, 2, 7, 9);

        // 1. Default Auto -> SegmentRing with concurrent single-flight dedup.
        let store_ring = Arc::new(BandStore::new(Arc::clone(&ds) as Arc<dyn SatelliteDataset>, BandStoreMode::auto()));
        let src_ring = store_ring.open_band(&c13).unwrap();
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let s = Arc::clone(&src_ring);
                std::thread::spawn(move || {
                    let mut buf = vec![0u16; 7 * 9];
                    s.read_rect_raw(3, 2, 7, 9, &mut buf).unwrap();
                    buf
                })
            })
            .collect();
        for h in handles {
            assert_eq!(h.join().unwrap(), want);
        }
        assert_eq!(store_ring.stats().segments_decompressed, 1);

        // 2. Tiny LRU budget (64 B < 512 B raster) forces SpillFile fallback without failing.
        let store_spill = BandStore::new(
            Arc::clone(&ds) as Arc<dyn SatelliteDataset>,
            BandStoreMode::SpillBacked { spill_dir: Some(dir.path().join("spill")), lru_budget_bytes: 64 },
        );
        let mut buf = vec![0u16; 7 * 9];
        store_spill.read_rect(&c13, 3, 2, 7, 9, &mut buf).unwrap();
        assert_eq!(buf, want);
        assert_eq!(store_spill.stats().segments_decompressed, 1);
        assert!(store_spill.stats().bytes_spilled > 0);

        // 3. Monolithic fallback drains resident SegmentRing entries before decoding oversized band.
        let evict_dir = tempfile::TempDir::new().unwrap();
        let p4000 = write_synth_agri_file(
            evict_dir.path(),
            "FY4B-_AGRI--_N_DISK_1050E_L1-_FDI-_MULT_NOM_20261231010000_20261231011459_4000M_V0001.HDF",
            "DISK",
            105.0,
            112.0,
            8,
            0,
            0,
            &[(13, 400)],
            None,
        ); // 128 B
        let p2000 = write_synth_agri_file(
            evict_dir.path(),
            "FY4B-_AGRI--_N_DISK_1050E_L1-_FDI-_MULT_NOM_20261231010000_20261231011459_2000M_V0001.HDF",
            "DISK",
            105.0,
            56.0,
            16,
            0,
            0,
            &[(2, 200)],
            None,
        ); // 512 B
        let ds_mixed = Arc::new(AgriDataset::from_files(&[p4000, p2000]).unwrap());
        let store_evict = BandStore::new(
            ds_mixed as Arc<dyn SatelliteDataset>,
            BandStoreMode::SpillBacked { spill_dir: Some(evict_dir.path().join("spill")), lru_budget_bytes: 256 },
        );
        let mut small_buf = vec![0u16; 64];
        store_evict.read_rect(&c13, 0, 0, 8, 8, &mut small_buf).unwrap();
        assert_eq!(store_evict.stats().bytes_in_memory, 128);
        assert_eq!(store_evict.stats().bytes_spilled, 0);
        let mut big_buf = vec![0u16; 256];
        store_evict.read_rect(&BandKey::new("C02"), 0, 0, 16, 16, &mut big_buf).unwrap();
        assert_eq!(store_evict.stats().bytes_in_memory, 0);
        assert_eq!(store_evict.stats().bytes_spilled, 128 + 512);

        // 4. Persistent `.cmmap` cold write & warm hit.
        let cache_dir = dir.path().join("cache");
        let store_cold = BandStore::with_cache_dir(Arc::clone(&ds) as Arc<dyn SatelliteDataset>, BandStoreMode::auto(), Some(cache_dir.clone()));
        buf.fill(0);
        store_cold.read_rect(&c13, 3, 2, 7, 9, &mut buf).unwrap();
        assert_eq!(buf, want);
        assert_eq!(store_cold.stats().persistent_cache_writes, 1);

        let store_warm = BandStore::with_cache_dir(ds as Arc<dyn SatelliteDataset>, BandStoreMode::auto(), Some(cache_dir));
        buf.fill(0);
        store_warm.read_rect(&c13, 3, 2, 7, 9, &mut buf).unwrap();
        assert_eq!(buf, want);
        assert_eq!((store_warm.stats().persistent_cache_hits, store_warm.stats().segments_decompressed), (1, 0));

        // 5. Sub-tiled small chunk path routes through `Hdf5ChunkedBandSource` (`RandomChunks`).
        let sub_dir = tempfile::TempDir::new().unwrap();
        let sub_path = write_synth_agri_file(sub_dir.path(), name, "DISK", 105.0, 112.0, 16, 0, 0, &[(13, 700)], Some((4, 4)));
        let sub_ds = Arc::new(AgriDataset::from_files(&[sub_path]).unwrap());
        assert_eq!(sub_ds.access_pattern(), BandAccessPattern::RandomChunks);
        let store_sub = BandStore::new(sub_ds as Arc<dyn SatelliteDataset>, BandStoreMode::auto());
        let want_sub = expected_rect(16, 700, 3, 2, 7, 9);
        buf.fill(0);
        store_sub.read_rect(&c13, 3, 2, 7, 9, &mut buf).unwrap();
        assert_eq!(buf, want_sub);
        assert!(store_sub.stats().chunks_decompressed > 0);
        assert_eq!(store_sub.stats().segments_decompressed, 0);
    }
}
