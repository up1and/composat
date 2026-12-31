use std::hint::black_box;
use std::path::PathBuf;
use std::time::Duration;

use composat::reader::abi::AbiDataset;
use composat::reader::hsd::HsdDataset;
use composat::{AreaDefinition, BatchRenderJob, Compression, RenderOptions, Scene};
use criterion::{criterion_group, criterion_main, Criterion};

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn bench_discovery(c: &mut Criterion) {
    let root = workspace_root();
    let hsd_dir = root.join("data/hsd/HS_H09_20261225_0220_FLDK");
    let goes_dir = root.join("data/goes/GOES19_2026d100_0400");

    let mut g = c.benchmark_group("discovery");
    g.sample_size(10).measurement_time(Duration::from_secs(5));

    if hsd_dir.is_dir() {
        g.bench_function("hsd_discovery_160_files", |b| {
            b.iter(|| {
                let ds = HsdDataset::from_dir(&hsd_dir).expect("hsd discovery");
                black_box(ds);
            })
        });
    }
    if goes_dir.is_dir() {
        g.bench_function("goes_discovery_16_files", |b| {
            b.iter(|| {
                let ds = AbiDataset::from_dir(&goes_dir).expect("goes discovery");
                black_box(ds);
            })
        });
    }
    g.finish();
}

fn bench_render_pipelines(c: &mut Criterion) {
    let root = workspace_root();
    let hsd_dir = root.join("data/hsd/HS_H09_20261225_0220_FLDK");
    let goes_dir = root.join("data/goes/GOES19_2026d100_0400");
    let tmp = tempfile::tempdir().unwrap();

    let east_asia = AreaDefinition::from_lonlat_bbox(
        "east_asia",
        "EPSG:4326",
        [75.0, 0.0, 160.0, 55.0],
        2048,
        1536,
    )
    .unwrap();
    let americas = AreaDefinition::from_lonlat_bbox(
        "americas",
        "EPSG:4326",
        [-110.0, 5.0, -40.0, 45.0],
        2048,
        1536,
    )
    .unwrap();

    let mut g = c.benchmark_group("pipeline");
    g.sample_size(10).measurement_time(Duration::from_secs(5));

    if hsd_dir.is_dir() {
        let opts = RenderOptions {
            target_area: Some(east_asia.clone()),
            compression: Compression::Deflate,
            ..RenderOptions::default()
        };
        g.bench_function("hsd_dust_epsg4326_2048x1536", |b| {
            b.iter(|| {
                let out = tmp.path().join("hsd_dust.tif");
                let scene = Scene::open(&hsd_dir).expect("open hsd");
                let report = scene.render("dust", &out, &opts).expect("render dust");
                black_box(report);
            })
        });

        let batch = ["airmass", "dust", "ash", "night_microphysics", "convection"];
        g.bench_function("hsd_batch_5_composites_epsg4326", |b| {
            b.iter(|| {
                let scene = Scene::open(&hsd_dir).expect("open hsd");
                let jobs: Vec<BatchRenderJob> = batch
                    .iter()
                    .map(|name| {
                        BatchRenderJob::new(
                            *name,
                            tmp.path().join(format!("batch_{name}.tif")),
                            opts.clone(),
                        )
                    })
                    .collect();
                let reports = scene.render_batch(&jobs).expect("render batch");
                black_box(reports);
            })
        });
    }

    if goes_dir.is_dir() {
        let opts = RenderOptions {
            target_area: Some(americas),
            compression: Compression::Deflate,
            ..RenderOptions::default()
        };
        g.bench_function("goes_dust_epsg4326_2048x1536", |b| {
            b.iter(|| {
                let out = tmp.path().join("goes_dust.tif");
                let scene = Scene::open(&goes_dir).expect("open goes");
                let report = scene.render("dust", &out, &opts).expect("render goes dust");
                black_box(report);
            })
        });
    }
    g.finish();
}

criterion_group!(benches, bench_discovery, bench_render_pipelines);
criterion_main!(benches);
