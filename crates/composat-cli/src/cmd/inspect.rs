use std::path::PathBuf;

use clap::Args;
use composat::reader::abi::is_abi_file;
use composat::reader::fci::is_fci_file;
use composat::reader::hsd::{
    is_hsd_dir, read_hsd_header_from_path, BandCalibrationHeader, HsdDataset,
};
use composat::reader::mjd_to_utc_string;
use composat::{SatelliteDataset, Scene};

use super::CliResult;

#[derive(Args)]
pub struct InspectArgs {
    /// Path to an HSD/ABI/FCI file or directory.
    #[arg(short, long)]
    pub input: PathBuf,
}

pub fn run(args: InspectArgs) -> CliResult {
    let input = &args.input;
    if input.is_file() && !is_abi_file(input) && !is_fci_file(input) {
        let hdr = read_hsd_header_from_path(input)?;
        println!("File: {}", input.display());
        println!(
            "Satellite: {} | Area: {} | Timeline: {:04}",
            hdr.basic.satellite_name, hdr.basic.observation_area, hdr.basic.observation_timeline
        );
        println!(
            "Obs UTC: {} -> {}",
            mjd_to_utc_string(hdr.basic.observation_start_time_mjd),
            mjd_to_utc_string(hdr.basic.observation_end_time_mjd)
        );
        println!(
            "Format: {} | ByteOrder: {:?} | HeaderLen: {} | DataLen: {}",
            hdr.basic.file_format_version,
            hdr.basic.byte_order,
            hdr.basic.total_header_length,
            hdr.basic.total_data_length
        );
        let band_label = hdr
            .band_key()
            .map(|k| k.to_string())
            .unwrap_or_else(|| format!("band_{}", hdr.calib.band_number));
        println!(
            "Band: {} ({:.4} um) | ValidBits: {} | Dims: {}x{} | Seg: {}/{} (first line {})",
            band_label,
            hdr.calib.central_wavelength_um,
            hdr.calib.valid_bits_per_pixel,
            hdr.data.num_cols,
            hdr.data.num_lines,
            hdr.segment.segment_seq_no,
            hdr.segment.total_segments,
            hdr.segment.first_line_no
        );
        println!(
            "Proj: sub_lon={:.4} cfac={} lfac={} coff={:.2} loff={:.2} r_s={:.3} r_eq={:.3} r_pol={:.3}",
            hdr.proj.sub_lon,
            hdr.proj.cfac,
            hdr.proj.lfac,
            hdr.proj.coff,
            hdr.proj.loff,
            hdr.proj.distance_from_earth_center,
            hdr.proj.earth_equatorial_radius,
            hdr.proj.earth_polar_radius
        );
        println!(
            "Calib: gain={:.8} offset={:.8} err={} outside={}",
            hdr.calib.gain,
            hdr.calib.offset,
            hdr.calib.error_pixel_count,
            hdr.calib.outside_scan_count
        );
        return Ok(());
    }

    if input.is_dir() && is_hsd_dir(input) {
        let ds = HsdDataset::from_dir(input)?;
        let Some(first) = ds.first_header() else {
            println!("No HSD files found in {}", input.display());
            return Ok(());
        };

        println!("Dataset: {}", input.display());
        println!(
            "Satellite: {} | Area: {} | Timeline: {:04}",
            first.basic.satellite_name, first.basic.observation_area, first.basic.observation_timeline
        );
        println!(
            "Obs UTC: {} -> {}",
            mjd_to_utc_string(first.basic.observation_start_time_mjd),
            mjd_to_utc_string(first.basic.observation_end_time_mjd)
        );
        println!(
            "Sub-satellite lon: {:.4} deg | r_s: {:.3} km | r_eq: {:.3} km | r_pol: {:.3} km | ByteOrder: {:?}",
            first.proj.sub_lon,
            first.proj.distance_from_earth_center,
            first.proj.earth_equatorial_radius,
            first.proj.earth_polar_radius,
            first.basic.byte_order
        );
        println!();
        println!(
            "{:<5} {:>8} {:>6} {:>12} {:>7} {:>6} {:>14} {:>14}",
            "Band", "Wave(um)", "Res(m)", "Size(WxH)", "Segs", "Bits", "Gain", "Offset"
        );
        println!("{}", "-".repeat(80));
        for (band, segs) in ds.bands() {
            let h = segs.first_header();
            let seg_str = format!("{}/{}", segs.segments().len(), segs.expected_segments());
            let status = if segs.is_complete() { "" } else { "!" };
            let res_m = ds
                .band_meta(band)
                .map(|m| m.nominal_resolution_m)
                .unwrap_or(0);
            println!(
                "{:<5} {:>8.4} {:>6} {:>12} {:>6}{} {:>6} {:>14.6e} {:>14.6e}",
                band.as_str(),
                h.calib.central_wavelength_um,
                res_m,
                format!("{}x{}", segs.width(), segs.height()),
                seg_str,
                status,
                h.calib.valid_bits_per_pixel,
                h.calib.gain,
                h.calib.offset,
            );
            if let BandCalibrationHeader::Vnir(v) = &h.calib.band_specific {
                tracing::debug!("{band} rad_to_albedo={}", v.rad_to_albedo);
            }
        }
        return Ok(());
    }

    let scene = Scene::open(input)?;
    let ds = scene.dataset();
    let sat = ds.satellite_position();
    let bands = ds.available_bands();
    let sweep = bands
        .first()
        .and_then(|b| ds.band_meta(b).ok())
        .and_then(|m| m.area.projection().as_geos())
        .map(|g| g.sweep().as_char())
        .unwrap_or('?');

    println!("Dataset: {}", input.display());
    println!(
        "Sensor: {} | Platform: {} | Access: {:?}",
        ds.sensor(),
        ds.platform(),
        ds.access_pattern()
    );
    println!("Obs UTC (mid): {}", mjd_to_utc_string(ds.obs_time_midpoint_mjd()));
    println!(
        "Sub-satellite lon: {:.4} deg | r_s: {:.3} km | r_eq: {:.3} km | r_pol: {:.3} km | sweep={}",
        sat.lon_deg, sat.r_s_km, sat.r_eq_km, sat.r_pol_km, sweep
    );
    println!();
    println!(
        "{:<10} {:>8} {:>6} {:>14}  {}",
        "Band", "Wave(um)", "Res(m)", "Size(WxH)", "Quantity"
    );
    println!("{}", "-".repeat(70));
    for b in &bands {
        if let Ok(m) = ds.band_meta(b) {
            println!(
                "{:<10} {:>8.4} {:>6} {:>14}  {}",
                m.key.as_str(),
                m.central_wavelength_um,
                m.nominal_resolution_m,
                format!("{}x{}", m.area.width(), m.area.height()),
                m.quantity
            );
        }
    }
    Ok(())
}
