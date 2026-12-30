use crate::geo::area::AreaDefinition;
use crate::geo::geos::GeosProjection;
use crate::geo::projection::wrap_lon_180;
use crate::resample::TileRect;

/// Default coarse-grid stride (pixels) for per-tile observation angle interpolation.
/// On a `512x512` tile this evaluates exact trigonometry on a `17x17` grid.
pub const DEFAULT_ANGLE_COARSE_STEP: usize = 32;

/// Geocentric sub-solar coordinates computed from observation epoch (MJD).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SolarPosition {
    pub sub_solar_lon_deg: f64,
    pub declination_deg: f64,
}

/// Geostationary satellite nominal position and Earth ellipsoid radii.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SatellitePosition {
    pub lon_deg: f64,
    pub lat_deg: f64,
    pub r_s_km: f64,
    pub r_eq_km: f64,
    pub r_pol_km: f64,
}

impl SatellitePosition {
    pub fn from_geos(geos: &GeosProjection) -> Self {
        Self {
            lon_deg: geos.sub_lon_deg(),
            lat_deg: 0.0,
            r_s_km: geos.r_s_km(),
            r_eq_km: geos.r_eq_km(),
            r_pol_km: geos.r_pol_km(),
        }
    }
}

/// Full solar and satellite viewing geometry at a single pixel (all angles in degrees).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct PixelAngles {
    pub sun_zenith: f64,
    pub sun_azimuth: f64,
    pub sat_zenith: f64,
    pub sat_azimuth: f64,
    pub relative_azimuth: f64,
}

/// Reusable per-tile observation angle buffers (`f32` degrees; `NaN` outside Earth disk).
#[derive(Clone, Debug, Default)]
pub struct TileAngles {
    pub width: usize,
    pub height: usize,
    pub sun_zenith: Vec<f32>,
    pub sat_zenith: Vec<f32>,
    pub relative_azimuth: Vec<f32>,
    pub latitude: Vec<f32>,
}

impl TileAngles {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn resize(&mut self, width: usize, height: usize) {
        let len = width * height;
        self.width = width;
        self.height = height;
        self.sun_zenith.resize(len, f32::NAN);
        self.sat_zenith.resize(len, f32::NAN);
        self.relative_azimuth.resize(len, f32::NAN);
        self.latitude.resize(len, f32::NAN);
    }
}

/// Compute solar declination and sub-solar longitude from Modified Julian Date (UTC).
///
/// Uses the Meeus/NOAA analytical ephemeris (~0.01 deg accuracy).
pub fn solar_position_from_mjd(mjd: f64) -> SolarPosition {
    // Days and Julian centuries since J2000.0 (MJD 51544.5).
    let d = mjd - 51_544.5;
    let t = d / 36_525.0;

    // Mean longitude and mean anomaly of the Sun (degrees).
    let l0 = (280.466_46 + t * (36_000.769_83 + t * 0.000_303_2)).rem_euclid(360.0);
    let m = (357.529_11 + t * (35_999.050_29 - t * 0.000_153_7)).rem_euclid(360.0);
    let m_rad = m.to_radians();

    // Equation of center (degrees).
    let c = (1.914_602 - t * (0.004_817 + 0.000_014 * t)) * m_rad.sin()
        + (0.019_993 - 0.000_101 * t) * (2.0 * m_rad).sin()
        + 0.000_289 * (3.0 * m_rad).sin();

    // True and apparent ecliptic longitude (aberration & nutation).
    let true_lon = l0 + c;
    let omega_rad = (125.04 - 1_934.136 * t).to_radians();
    let app_lon_rad = (true_lon - 0.005_69 - 0.004_78 * omega_rad.sin()).to_radians();

    // Mean and corrected obliquity of the ecliptic.
    let eps0_deg = 23.439_291_1 - t * (0.013_004_2 + t * (1.64e-7 - 5.04e-7 * t));
    let eps_rad = (eps0_deg + 0.002_56 * omega_rad.cos()).to_radians();

    let (sin_lam, cos_lam) = app_lon_rad.sin_cos();
    let (sin_eps, cos_eps) = eps_rad.sin_cos();

    let decl_rad = (sin_eps * sin_lam).clamp(-1.0, 1.0).asin();
    let ra_deg = (cos_eps * sin_lam).atan2(cos_lam).to_degrees().rem_euclid(360.0);

    // Greenwich Mean Sidereal Time (IAU 1982, degrees).
    let gmst_deg = (280.460_618_37
        + 360.985_647_366_29 * d
        + 0.000_387_933 * t * t
        - (t * t * t) / 38_710_000.0)
        .rem_euclid(360.0);

    let sub_solar_lon_deg = wrap_lon_180(ra_deg - gmst_deg);
    SolarPosition {
        sub_solar_lon_deg,
        declination_deg: decl_rad.to_degrees(),
    }
}

/// Compute the Earth–Sun distance in Astronomical Units (AU) from Modified Julian Date (UTC).
///
/// Uses the Meeus Chapter 25 analytical ephemeris (~1e-5 AU accuracy).
/// Returns `1.0` if `mjd` is non-finite.
pub fn sun_earth_distance_au(mjd: f64) -> f64 {
    if !mjd.is_finite() {
        return 1.0;
    }
    let d = mjd - 51_544.5;
    let t = d / 36_525.0;

    // Mean anomaly of the Sun (degrees) and equation of center (degrees).
    let m = (357.529_11 + t * (35_999.050_29 - t * 0.000_153_7)).rem_euclid(360.0);
    let m_rad = m.to_radians();
    let c = (1.914_602 - t * (0.004_817 + 0.000_014 * t)) * m_rad.sin()
        + (0.019_993 - 0.000_101 * t) * (2.0 * m_rad).sin()
        + 0.000_289 * (3.0 * m_rad).sin();

    let e = 0.016_708_634 - t * (0.000_042_037 + 0.000_000_126_7 * t);
    let nu_rad = (m + c).to_radians();
    1.000_001_018 * (1.0 - e * e) / (1.0 + e * nu_rad.cos())
}

/// Compute `(sun_zenith_deg, sun_azimuth_deg)` at geodetic `(lon_deg, lat_deg)`.
/// Azimuth is measured clockwise from North in `[0, 360)`.
#[inline]
pub fn solar_angles(lon_deg: f64, lat_deg: f64, sun: SolarPosition) -> (f64, f64) {
    let lat_rad = lat_deg.to_radians();
    let decl_rad = sun.declination_deg.to_radians();
    let h_rad = (lon_deg - sun.sub_solar_lon_deg).to_radians();

    let (sin_lat, cos_lat) = lat_rad.sin_cos();
    let (sin_dec, cos_dec) = decl_rad.sin_cos();
    let (sin_h, cos_h) = h_rad.sin_cos();

    let east = -cos_dec * sin_h;
    let north = cos_lat * sin_dec - sin_lat * cos_dec * cos_h;
    let up = sin_lat * sin_dec + cos_lat * cos_dec * cos_h;

    let zenith = up.clamp(-1.0, 1.0).acos().to_degrees();
    let azimuth = east.atan2(north).to_degrees().rem_euclid(360.0);
    (zenith, azimuth)
}

/// Compute `(sat_zenith_deg, sat_azimuth_deg)` at geodetic `(lon_deg, lat_deg)`
/// using the ellipsoidal ECEF-to-local-ENU vector.
#[inline]
pub fn satellite_angles(lon_deg: f64, lat_deg: f64, sat: SatellitePosition) -> (f64, f64) {
    let r_eq = sat.r_eq_km;
    let r_pol = sat.r_pol_km;
    let e2 = (r_eq * r_eq - r_pol * r_pol) / (r_eq * r_eq);

    let lat_rad = lat_deg.to_radians();
    let lon_rad = lon_deg.to_radians();
    let (sin_lat, cos_lat) = lat_rad.sin_cos();
    let (sin_lon, cos_lon) = lon_rad.sin_cos();

    let n = r_eq / (1.0 - e2 * sin_lat * sin_lat).sqrt();
    let obs_x = n * cos_lat * cos_lon;
    let obs_y = n * cos_lat * sin_lon;
    let obs_z = n * (1.0 - e2) * sin_lat;

    let sat_lat_rad = sat.lat_deg.to_radians();
    let sat_lon_rad = sat.lon_deg.to_radians();
    let (sin_slat, cos_slat) = sat_lat_rad.sin_cos();
    let (sin_slon, cos_slon) = sat_lon_rad.sin_cos();
    let sat_x = sat.r_s_km * cos_slat * cos_slon;
    let sat_y = sat.r_s_km * cos_slat * sin_slon;
    let sat_z = sat.r_s_km * sin_slat;

    let dx = sat_x - obs_x;
    let dy = sat_y - obs_y;
    let dz = sat_z - obs_z;
    let range = (dx * dx + dy * dy + dz * dz).sqrt();
    if range == 0.0 {
        return (0.0, 0.0);
    }

    let east = -sin_lon * dx + cos_lon * dy;
    let north = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz;
    let up = cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz;

    let zenith = (up / range).clamp(-1.0, 1.0).acos().to_degrees();
    let azimuth = east.atan2(north).to_degrees().rem_euclid(360.0);
    (zenith, azimuth)
}

/// Compute relative azimuth difference folded into `[0, 180]` degrees.
/// `0` = backscatter (Sun and satellite on the same side), `180` = forward scatter.
#[inline]
pub fn relative_azimuth_deg(sun_azi_deg: f64, sat_azi_deg: f64) -> f64 {
    let mut d = (sun_azi_deg - sat_azi_deg).abs() % 360.0;
    if d > 180.0 {
        d = 360.0 - d;
    }
    d
}

/// Compute exact solar and satellite viewing angles for a single geodetic point.
#[inline]
pub fn pixel_angles(
    lon_deg: f64,
    lat_deg: f64,
    sun: SolarPosition,
    sat: SatellitePosition,
) -> PixelAngles {
    let (sun_zenith, sun_azimuth) = solar_angles(lon_deg, lat_deg, sun);
    let (sat_zenith, sat_azimuth) = satellite_angles(lon_deg, lat_deg, sat);
    let relative_azimuth = relative_azimuth_deg(sun_azimuth, sat_azimuth);
    PixelAngles {
        sun_zenith,
        sun_azimuth,
        sat_zenith,
        sat_azimuth,
        relative_azimuth,
    }
}

/// Build coarse node coordinates `0, step, 2*step, ..., dim - 1`.
fn coarse_nodes(dim: usize, step: usize) -> Vec<usize> {
    let step = step.max(1);
    let mut nodes = Vec::with_capacity((dim + step - 1) / step + 1);
    let mut pos = 0usize;
    while pos < dim - 1 {
        nodes.push(pos);
        pos += step;
    }
    nodes.push(dim - 1);
    nodes
}

/// Fill `out` with observation angles (`sun_zenith`, `sat_zenith`, `relative_azimuth`)
/// over `tile` using coarse-grid bilinear interpolation with exact per-pixel fallback
/// near the Earth limb, space mask, or sub-solar/sub-satellite points.
pub fn fill_tile_angles(
    area: &AreaDefinition,
    tile: TileRect,
    sun: SolarPosition,
    sat: SatellitePosition,
    coarse_step: usize,
    out: &mut TileAngles,
) {
    out.resize(tile.width, tile.height);
    if tile.width == 0 || tile.height == 0 {
        return;
    }

    if coarse_step <= 1 || tile.width == 1 || tile.height == 1 {
        fill_tile_angles_exact(area, tile, sun, sat, out);
        return;
    }

    let xs = coarse_nodes(tile.width, coarse_step);
    let ys = coarse_nodes(tile.height, coarse_step);
    let nx = xs.len();
    let ny = ys.len();

    let mut grid: Vec<Option<(f64, f64, f64, f64)>> = Vec::with_capacity(nx * ny);
    for &ly in &ys {
        let py = (tile.y + ly) as f64;
        for &lx in &xs {
            let px = (tile.x + lx) as f64;
            let val = area.pixel_to_lonlat(px, py).map(|(lon, lat)| {
                let a = pixel_angles(lon, lat, sun, sat);
                (a.sun_zenith, a.sat_zenith, a.relative_azimuth, lat)
            });
            grid.push(val);
        }
    }

    let w = tile.width;
    for cy in 0..(ny - 1) {
        let y0 = ys[cy];
        let y1 = ys[cy + 1];
        let y_end = if cy + 1 == ny - 1 { y1 + 1 } else { y1 };
        let dy_inv = 1.0 / ((y1 - y0) as f64);
        for cx in 0..(nx - 1) {
            let x0 = xs[cx];
            let x1 = xs[cx + 1];
            let x_end = if cx + 1 == nx - 1 { x1 + 1 } else { x1 };
            let dx_inv = 1.0 / ((x1 - x0) as f64);

            let c00 = grid[cy * nx + cx];
            let c10 = grid[cy * nx + (cx + 1)];
            let c01 = grid[(cy + 1) * nx + cx];
            let c11 = grid[(cy + 1) * nx + (cx + 1)];

            let safe_bilinear = match (c00, c10, c01, c11) {
                (Some(a00), Some(a10), Some(a01), Some(a11)) => {
                    let min_sunz = a00.0.min(a10.0).min(a01.0).min(a11.0);
                    let min_satz = a00.1.min(a10.1).min(a01.1).min(a11.1);
                    let max_satz = a00.1.max(a10.1).max(a01.1).max(a11.1);
                    let min_azi = a00.2.min(a10.2).min(a01.2).min(a11.2);
                    let max_azi = a00.2.max(a10.2).max(a01.2).max(a11.2);
                    min_sunz >= 10.0
                        && min_satz >= 10.0
                        && max_satz <= 72.0
                        && min_azi >= 5.0
                        && max_azi <= 175.0
                        && (max_azi - min_azi) <= 10.0
                }
                _ => false,
            };

            if safe_bilinear {
                let (s00, v00, a00, l00) = c00.unwrap();
                let (s10, v10, a10, l10) = c10.unwrap();
                let (s01, v01, a01, l01) = c01.unwrap();
                let (s11, v11, a11, l11) = c11.unwrap();

                for ly in y0..y_end {
                    let wy = ((ly - y0) as f64) * dy_inv;
                    let w0y = 1.0 - wy;
                    let row_off = ly * w;
                    for lx in x0..x_end {
                        let wx = ((lx - x0) as f64) * dx_inv;
                        let w0x = 1.0 - wx;
                        let w00 = w0x * w0y;
                        let w10 = wx * w0y;
                        let w01 = w0x * wy;
                        let w11 = wx * wy;
                        let idx = row_off + lx;
                        out.sun_zenith[idx] = (w00 * s00 + w10 * s10 + w01 * s01 + w11 * s11) as f32;
                        out.sat_zenith[idx] = (w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11) as f32;
                        out.relative_azimuth[idx] =
                            (w00 * a00 + w10 * a10 + w01 * a01 + w11 * a11) as f32;
                        out.latitude[idx] = (w00 * l00 + w10 * l10 + w01 * l01 + w11 * l11) as f32;
                    }
                }
            } else {
                // Exact per-pixel fallback for limb, space mask, or zenith-singularity cells.
                for ly in y0..y_end {
                    let py = (tile.y + ly) as f64;
                    let row_off = ly * w;
                    for lx in x0..x_end {
                        let px = (tile.x + lx) as f64;
                        let idx = row_off + lx;
                        match area.pixel_to_lonlat(px, py) {
                            Some((lon, lat)) => {
                                let a = pixel_angles(lon, lat, sun, sat);
                                out.sun_zenith[idx] = a.sun_zenith as f32;
                                out.sat_zenith[idx] = a.sat_zenith as f32;
                                out.relative_azimuth[idx] = a.relative_azimuth as f32;
                                out.latitude[idx] = lat as f32;
                            }
                            None => {
                                out.sun_zenith[idx] = f32::NAN;
                                out.sat_zenith[idx] = f32::NAN;
                                out.relative_azimuth[idx] = f32::NAN;
                                out.latitude[idx] = f32::NAN;
                            }
                        }
                    }
                }
            }
        }
    }
}

fn fill_tile_angles_exact(
    area: &AreaDefinition,
    tile: TileRect,
    sun: SolarPosition,
    sat: SatellitePosition,
    out: &mut TileAngles,
) {
    let w = tile.width;
    for ly in 0..tile.height {
        let py = (tile.y + ly) as f64;
        let row_off = ly * w;
        for lx in 0..w {
            let px = (tile.x + lx) as f64;
            let idx = row_off + lx;
            match area.pixel_to_lonlat(px, py) {
                Some((lon, lat)) => {
                    let a = pixel_angles(lon, lat, sun, sat);
                    out.sun_zenith[idx] = a.sun_zenith as f32;
                    out.sat_zenith[idx] = a.sat_zenith as f32;
                    out.relative_azimuth[idx] = a.relative_azimuth as f32;
                    out.latitude[idx] = lat as f32;
                }
                None => {
                    out.sun_zenith[idx] = f32::NAN;
                    out.sat_zenith[idx] = f32::NAN;
                    out.relative_azimuth[idx] = f32::NAN;
                    out.latitude[idx] = f32::NAN;
                }
            }
        }
    }
}

/// Convenience wrapper allocating and returning a filled `TileAngles`.
pub fn compute_tile_angles(
    area: &AreaDefinition,
    tile: TileRect,
    sun: SolarPosition,
    sat: SatellitePosition,
    coarse_step: usize,
) -> TileAngles {
    let mut angles = TileAngles::new();
    fill_tile_angles(area, tile, sun, sat, coarse_step, &mut angles);
    angles
}
