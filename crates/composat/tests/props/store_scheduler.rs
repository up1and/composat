//! Group 6: Concurrent memory budget reservations, BandStoreMode validation, and
//! TileScheduler error propagation (writer errors never masked, finish() skipped on error).
//! Covers historical fixes: `686553d`, `84d5ce6`, `1bbdc66`, `b0f8598`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use proptest::prelude::*;

use composat::band::{
    BandKey, BandMeta, CalibMode, CalibrationLut, CalibrationTarget, PhysicalQuantity, SensorKind,
};
use composat::enhancer::PixelFormat;
use composat::error::{ComposatError, Result};
use composat::geo::{AreaDefinition, SatellitePosition};
use composat::reader::{BandSource, SatelliteDataset};
use composat::recipe::RecipeRegistry;
use composat::scheduler::{
    BatchCompositeTarget, BatchScheduleOptions, ScheduleOptions, TileScheduler,
};
use composat::store::{AtomicStoreStats, BandStore, BandStoreContext, BandStoreMode};
use composat::writer::{ImageWriter, TiffLayout};
use composat::RayleighMode;

struct ConstSource {
    meta: BandMeta,
}

impl BandSource for ConstSource {
    fn meta(&self) -> &BandMeta {
        &self.meta
    }
    fn read_rect_raw(&self, _x: usize, _y: usize, _w: usize, _h: usize, dst: &mut [u16]) -> Result<()> {
        dst.fill(100);
        Ok(())
    }
    fn build_calibrator(
        &self,
        _mode: CalibMode,
        _target: CalibrationTarget,
    ) -> Result<CalibrationLut> {
        Ok(CalibrationLut::from_fn(
            self.meta.key.clone(),
            PhysicalQuantity::BrightnessTemperatureK,
            |_| 260.0_f32,
        ))
    }
}

struct SingleBandDataset {
    meta: BandMeta,
    source: Arc<dyn BandSource>,
}

impl SatelliteDataset for SingleBandDataset {
    fn sensor(&self) -> SensorKind {
        SensorKind::Ahi
    }
    fn platform(&self) -> &str {
        "Mock"
    }
    fn obs_time_midpoint_mjd(&self) -> f64 {
        60_000.0
    }
    fn satellite_position(&self) -> SatellitePosition {
        SatellitePosition {
            lon_deg: 140.7,
            lat_deg: 0.0,
            r_s_km: 42_164.0,
            r_eq_km: 6_378.137,
            r_pol_km: 6_356.7523,
        }
    }
    fn available_bands(&self) -> Vec<BandKey> {
        vec![self.meta.key.clone()]
    }
    fn band_meta(&self, _band: &BandKey) -> Result<&BandMeta> {
        Ok(&self.meta)
    }
    fn open_band(&self, _band: &BandKey, _ctx: &BandStoreContext) -> Result<Arc<dyn BandSource>> {
        Ok(Arc::clone(&self.source))
    }
}

struct FailingWriter {
    fail_at: usize,
    seen: AtomicUsize,
    finish_called: Arc<AtomicBool>,
    token: String,
}

impl ImageWriter for FailingWriter {
    fn write_tile(&mut self, _tx: usize, _ty: usize, _w: usize, _h: usize, _data: &[u8]) -> Result<()> {
        let idx = self.seen.fetch_add(1, Ordering::SeqCst);
        if idx == self.fail_at {
            return Err(ComposatError::Writer(self.token.clone()));
        }
        Ok(())
    }

    fn finish(self: Box<Self>) -> Result<()> {
        self.finish_called.store(true, Ordering::SeqCst);
        Ok(())
    }
}

proptest! {
    #[test]
    fn atomic_memory_reservation_respects_budget_and_never_leaks(
        limit in 10usize..1000,
        ops in prop::collection::vec((1usize..300, any::<bool>()), 1..64),
    ) {
        let stats = AtomicStoreStats::default();
        let mut committed = 0usize;
        for (bytes, do_commit) in ops {
            if let Some(res) = stats.try_reserve_memory(bytes, limit) {
                let live = stats.snapshot().bytes_in_memory as usize;
                prop_assert!(live <= limit, "exceeded limit: {live} > {limit}");
                if do_commit {
                    res.commit();
                    committed += bytes;
                } else {
                    drop(res);
                }
            }
            let live_after = stats.snapshot().bytes_in_memory as usize;
            prop_assert_eq!(live_after, committed, "leaked reservation bytes");
        }
        stats.release_memory(committed);
        prop_assert_eq!(stats.snapshot().bytes_in_memory, 0);
    }

    #[test]
    fn scheduler_preserves_writer_error_and_skips_finish(
        fail_at in 0usize..9,
        threads in 1usize..=4,
    ) {
        let area = AreaDefinition::from_lonlat_bbox("m", "EPSG:4326", [100.0, 10.0, 148.0, 58.0], 48, 48).unwrap();
        let meta = BandMeta {
            key: BandKey::new("B13"),
            area: area.clone(),
            central_wavelength_um: 10.4,
            nominal_resolution_m: 2000,
            quantity: PhysicalQuantity::BrightnessTemperatureK,
        };
        let ds: Arc<dyn SatelliteDataset> = Arc::new(SingleBandDataset {
            meta: meta.clone(),
            source: Arc::new(ConstSource { meta }),
        });
        let store = BandStore::new(ds, BandStoreMode::Auto { spill_dir: None, lru_budget_bytes: 0 });
        let reg = RecipeRegistry::builtin().unwrap();
        let recipe = reg.resolve_for_dataset("B13", store.dataset()).unwrap();

        let finish_called = Arc::new(AtomicBool::new(false));
        let token = format!("inject_fail_{fail_at}");
        let writer = Box::new(FailingWriter {
            fail_at,
            seen: AtomicUsize::new(0),
            finish_called: Arc::clone(&finish_called),
            token: token.clone(),
        });
        let opts = ScheduleOptions {
            layout: TiffLayout::tiled(16).unwrap(), // 3x3 = 9 tiles
            format: PixelFormat::Gray8 { nodata: 0 },
            threads,
            ..ScheduleOptions::default()
        };

        let err = TileScheduler::render_composite(&store, &recipe, &area, writer, opts)
            .expect_err("writer failure must propagate");
        prop_assert!(
            err.to_string().contains(&token),
            "expected original error '{token}', got '{err}'"
        );
        prop_assert!(!finish_called.load(Ordering::SeqCst), "finish() must not run on incomplete render");
    }

    #[test]
    fn batch_scheduler_preserves_writer_error_and_skips_all_finish(
        n_comps in 2usize..=4,
        fail_comp_seed in 0usize..4,
        fail_at in 0usize..9,
        threads in 1usize..=4,
    ) {
        let fail_comp = fail_comp_seed % n_comps;
        let area = AreaDefinition::from_lonlat_bbox("m", "EPSG:4326", [100.0, 10.0, 148.0, 58.0], 48, 48).unwrap();
        let meta = BandMeta {
            key: BandKey::new("B13"),
            area: area.clone(),
            central_wavelength_um: 10.4,
            nominal_resolution_m: 2000,
            quantity: PhysicalQuantity::BrightnessTemperatureK,
        };
        let ds: Arc<dyn SatelliteDataset> = Arc::new(SingleBandDataset {
            meta: meta.clone(),
            source: Arc::new(ConstSource { meta }),
        });
        let store = BandStore::new(ds, BandStoreMode::Auto { spill_dir: None, lru_budget_bytes: 0 });
        let reg = RecipeRegistry::builtin().unwrap();
        let recipe = reg.resolve_for_dataset("B13", store.dataset()).unwrap();

        let token = format!("batch_fail_c{fail_comp}_t{fail_at}");
        let mut flags = Vec::with_capacity(n_comps);
        let mut targets = Vec::with_capacity(n_comps);
        for ci in 0..n_comps {
            let finish_called = Arc::new(AtomicBool::new(false));
            let writer = Box::new(FailingWriter {
                fail_at: if ci == fail_comp { fail_at } else { usize::MAX },
                seen: AtomicUsize::new(0),
                finish_called: Arc::clone(&finish_called),
                token: token.clone(),
            });
            flags.push(finish_called);
            targets.push(BatchCompositeTarget {
                recipe: &recipe,
                writer,
                format: PixelFormat::Gray8 { nodata: 0 },
                calib_mode: CalibMode::Nominal,
                rayleigh_mode: RayleighMode::LutRequired,
                lut_dir: None,
                rayleigh_set: None,
                allow_sharpen: false,
            });
        }
        let batch_opts = BatchScheduleOptions {
            layout: TiffLayout::tiled(16).unwrap(), // 3x3 = 9 tiles
            threads,
            ..BatchScheduleOptions::default()
        };

        let err = TileScheduler::render_batch(&store, &area, targets, batch_opts)
            .expect_err("batch writer failure must propagate");
        prop_assert!(
            err.to_string().contains(&token),
            "expected original error '{token}', got '{err}'"
        );
        for (ci, flag) in flags.iter().enumerate() {
            prop_assert!(
                !flag.load(Ordering::SeqCst),
                "writer {ci} finish() must not run on incomplete batch render"
            );
        }
    }
}

#[test]
fn store_mode_parse_rejects_invalid_option_combos() {
    assert!(BandStoreMode::parse_with_options("streaming", None, None).is_err());
    assert!(BandStoreMode::parse_with_options("streaming", Some(1024), None).is_err());
    assert!(BandStoreMode::parse_with_options("streaming", None, Some("spill".into())).is_err());
    assert!(BandStoreMode::parse_with_options("spill", None, None).is_err());
    assert!(BandStoreMode::parse_with_options("spill_backed", None, Some("spill".into())).is_err());
    assert!(BandStoreMode::parse_with_options("chunk_cached", None, None).is_err());
    assert!(BandStoreMode::parse_with_options("chunk_cached", None, Some("spill".into())).is_err());
    assert!(BandStoreMode::parse_with_options("auto", Some(1024), Some("spill".into())).is_ok());
    assert!(BandStoreMode::parse_with_options("memory", Some(1024), Some("spill".into())).is_ok());
}
