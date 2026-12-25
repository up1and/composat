use crate::error::{Result, SatrsError};
use crate::geo::projection::{wrap_lon_180, CrsDescriptor, Projection};
use crate::reader::hsd::{HsdHeader, ProjectionInfo};

/// Hand-written CGMS/JMA normalized geostationary projection (`+proj=geos +sweep=y`).
///
/// Pixel coordinates `(col, line)` used by public methods are **0-based** pixel centers,
/// with `line = 0` at the northernmost row and `y_m` positive North.
#[derive(Clone, Debug)]
pub struct GeosProjection {
    sub_lon_deg: f64,
    cfac: u32,
    lfac: u32,
    coff: f64,
    loff: f64,
    r_s_km: f64,
    r_eq_km: f64,
    r_pol_km: f64,
    h_m: f64,
    alpha: f64,
    beta: f64,
    e2: f64,
    coeff_sd: f64,
    x_rad_per_px: f64,
    y_rad_per_px: f64,
}

impl GeosProjection {
    /// Construct a `GeosProjection` directly from JMA HSD Block #3 metadata.
    pub fn from_hsd_projection(proj: &ProjectionInfo) -> Result<Self> {
        let sub_lon_deg = proj.sub_lon;
        let cfac = proj.cfac;
        let lfac = proj.lfac;
        let coff = proj.coff as f64;
        let loff = proj.loff as f64;
        let r_s_km = proj.distance_from_earth_center;
        let r_eq_km = proj.earth_equatorial_radius;
        let r_pol_km = proj.earth_polar_radius;

        if cfac == 0 || lfac == 0 {
            return Err(SatrsError::Projection(
                "GEOS cfac/lfac must be > 0".to_string(),
            ));
        }
        if !sub_lon_deg.is_finite()
            || !coff.is_finite()
            || !loff.is_finite()
            || !r_s_km.is_finite()
            || !r_eq_km.is_finite()
            || !r_pol_km.is_finite()
        {
            return Err(SatrsError::Projection(
                "GEOS projection parameters must be finite".to_string(),
            ));
        }
        if !(r_s_km > r_eq_km && r_eq_km > r_pol_km && r_pol_km > 0.0) {
            return Err(SatrsError::Projection(format!(
                "invalid GEOS radii: r_s={r_s_km}, r_eq={r_eq_km}, r_pol={r_pol_km}"
            )));
        }

        let r_eq2 = r_eq_km * r_eq_km;
        let r_pol2 = r_pol_km * r_pol_km;
        let h_m = (r_s_km - r_eq_km) * 1000.0;
        let alpha = r_eq2 / r_pol2;
        let beta = r_pol2 / r_eq2;
        let e2 = (r_eq2 - r_pol2) / r_eq2;
        let coeff_sd = r_s_km * r_s_km - r_eq2;
        let x_rad_per_px = (65_536.0 / (cfac as f64)).to_radians();
        let y_rad_per_px = (65_536.0 / (lfac as f64)).to_radians();

        Ok(Self {
            sub_lon_deg,
            cfac,
            lfac,
            coff,
            loff,
            r_s_km,
            r_eq_km,
            r_pol_km,
            h_m,
            alpha,
            beta,
            e2,
            coeff_sd,
            x_rad_per_px,
            y_rad_per_px,
        })
    }

    /// Construct a `GeosProjection` from an `HsdHeader`.
    pub fn from_header(hdr: &HsdHeader) -> Result<Self> {
        Self::from_hsd_projection(&hdr.proj)
    }

    #[inline]
    pub fn sub_lon_deg(&self) -> f64 {
        self.sub_lon_deg
    }

    #[inline]
    pub fn cfac(&self) -> u32 {
        self.cfac
    }

    #[inline]
    pub fn lfac(&self) -> u32 {
        self.lfac
    }

    #[inline]
    pub fn coff(&self) -> f64 {
        self.coff
    }

    #[inline]
    pub fn loff(&self) -> f64 {
        self.loff
    }

    #[inline]
    pub fn r_s_km(&self) -> f64 {
        self.r_s_km
    }

    #[inline]
    pub fn r_eq_km(&self) -> f64 {
        self.r_eq_km
    }

    #[inline]
    pub fn r_pol_km(&self) -> f64 {
        self.r_pol_km
    }

    #[inline]
    pub fn h_m(&self) -> f64 {
        self.h_m
    }

    /// Convert 0-based pixel center `(col, line)` to North-up scan angles `(x_rad, y_rad)`.
    #[inline]
    pub fn pixel_to_scan_rad(&self, col: f64, line: f64) -> (f64, f64) {
        let x_rad = (col + 1.0 - self.coff) * self.x_rad_per_px;
        let y_rad = -((line + 1.0 - self.loff) * self.y_rad_per_px);
        (x_rad, y_rad)
    }

    /// Convert North-up scan angles `(x_rad, y_rad)` to 0-based pixel center `(col, line)`.
    #[inline]
    pub fn scan_rad_to_pixel(&self, x_rad: f64, y_rad: f64) -> (f64, f64) {
        let col = x_rad / self.x_rad_per_px + self.coff - 1.0;
        let line = -y_rad / self.y_rad_per_px + self.loff - 1.0;
        (col, line)
    }

    /// Convert 0-based pixel center `(col, line)` to GEOS projection coordinates `(x_m, y_m)`.
    #[inline]
    pub fn pixel_to_xy(&self, col: f64, line: f64) -> (f64, f64) {
        let (x_rad, y_rad) = self.pixel_to_scan_rad(col, line);
        (x_rad * self.h_m, y_rad * self.h_m)
    }

    /// Convert GEOS projection coordinates `(x_m, y_m)` to 0-based pixel center `(col, line)`.
    #[inline]
    pub fn xy_to_pixel(&self, x_m: f64, y_m: f64) -> (f64, f64) {
        self.scan_rad_to_pixel(x_m / self.h_m, y_m / self.h_m)
    }

    /// Inverse CGMS/JMA projection: North-up scan angles `(x_rad, y_rad)` -> WGS84 `(lon_deg, lat_deg)`.
    /// Returns `None` when the ray misses the Earth ellipsoid (space mask).
    #[inline]
    pub fn scan_rad_to_lonlat(&self, x_rad: f64, y_rad: f64) -> Option<(f64, f64)> {
        let (sx, cx) = x_rad.sin_cos();
        let (sy, cy) = y_rad.sin_cos();
        let a_term = cy * cy + self.alpha * sy * sy;
        let rs_cx_cy = self.r_s_km * cx * cy;
        let disc = rs_cx_cy * rs_cx_cy - a_term * self.coeff_sd;
        if !disc.is_finite() || disc < 0.0 {
            return None;
        }
        let sd = disc.sqrt();
        let sn = (rs_cx_cy - sd) / a_term;
        let s1 = self.r_s_km - sn * cx * cy;
        let s2 = sn * sx * cy;
        let s3 = sn * sy;
        let sxy = (s1 * s1 + s2 * s2).sqrt();
        let lon_deg = wrap_lon_180(self.sub_lon_deg + s2.atan2(s1).to_degrees());
        let lat_deg = (self.alpha * s3).atan2(sxy).to_degrees();
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return None;
        }
        Some((lon_deg, lat_deg))
    }

    /// Forward CGMS/JMA projection: WGS84 `(lon_deg, lat_deg)` -> North-up scan angles `(x_rad, y_rad)`.
    /// Returns `None` when the point lies on the far side of the Earth (horizon visibility check).
    #[inline]
    pub fn lonlat_to_scan_rad(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        if !lon_deg.is_finite() || !lat_deg.is_finite() || lat_deg.abs() > 90.0 {
            return None;
        }
        let dlon = wrap_lon_180(lon_deg - self.sub_lon_deg).to_radians();
        let lat_rad = lat_deg.to_radians();
        let phi_c = (self.beta * lat_rad.sin()).atan2(lat_rad.cos());
        let (spc, cpc) = phi_c.sin_cos();
        let r_l = self.r_pol_km / (1.0 - self.e2 * cpc * cpc).sqrt();
        let (sdl, cdl) = dlon.sin_cos();
        let s1 = r_l * cpc * cdl;
        let s2 = r_l * cpc * sdl;
        let s3 = r_l * spc;

        // Backside visibility check against the tangent cone on the ellipsoid.
        if self.r_s_km * s1 < self.r_eq_km * self.r_eq_km {
            return None;
        }
        let r1 = self.r_s_km - s1;
        if r1 <= 0.0 {
            return None;
        }
        let x_rad = s2.atan2(r1);
        let y_rad = s3.atan2((r1 * r1 + s2 * s2).sqrt());
        if !x_rad.is_finite() || !y_rad.is_finite() {
            return None;
        }
        Some((x_rad, y_rad))
    }

    /// Convert 0-based pixel center `(col, line)` -> WGS84 `(lon_deg, lat_deg)`.
    #[inline]
    pub fn pixel_to_lonlat(&self, col: f64, line: f64) -> Option<(f64, f64)> {
        let (x_rad, y_rad) = self.pixel_to_scan_rad(col, line);
        self.scan_rad_to_lonlat(x_rad, y_rad)
    }

    /// Convert WGS84 `(lon_deg, lat_deg)` -> 0-based pixel center `(col, line)`.
    #[inline]
    pub fn lonlat_to_pixel(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        let (x_rad, y_rad) = self.lonlat_to_scan_rad(lon_deg, lat_deg)?;
        Some(self.scan_rad_to_pixel(x_rad, y_rad))
    }

    /// Compute outer pixel-edge extent `[min_x, min_y, max_x, max_y]` in meters
    /// for a band spanning `width` columns and `height` rows starting at 0-based `first_line_0`.
    pub fn band_extent(&self, width: usize, height: usize, first_line_0: usize) -> [f64; 4] {
        let min_x = (0.5 - self.coff) * self.x_rad_per_px * self.h_m;
        let max_x = ((width as f64) + 0.5 - self.coff) * self.x_rad_per_px * self.h_m;
        let max_y = -((first_line_0 as f64) + 0.5 - self.loff) * self.y_rad_per_px * self.h_m;
        let min_y =
            -(((first_line_0 + height) as f64) + 0.5 - self.loff) * self.y_rad_per_px * self.h_m;
        [min_x, min_y, max_x, max_y]
    }

    /// Check whether two `GeosProjection` instances share the same nominal satellite geometry.
    pub fn is_compatible_nominal(&self, other: &Self) -> bool {
        (self.sub_lon_deg - other.sub_lon_deg).abs() < 1e-4
            && (self.r_s_km - other.r_s_km).abs() < 1e-4
            && (self.r_eq_km - other.r_eq_km).abs() < 1e-4
            && (self.r_pol_km - other.r_pol_km).abs() < 1e-4
    }
}

impl Projection for GeosProjection {
    #[inline]
    fn inverse(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        self.scan_rad_to_lonlat(x / self.h_m, y / self.h_m)
    }

    #[inline]
    fn forward(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        let (x_rad, y_rad) = self.lonlat_to_scan_rad(lon_deg, lat_deg)?;
        Some((x_rad * self.h_m, y_rad * self.h_m))
    }

    fn crs_descriptor(&self) -> CrsDescriptor {
        CrsDescriptor::Geostationary {
            lon_0: self.sub_lon_deg,
            h: self.h_m,
            a: self.r_eq_km * 1000.0,
            b: self.r_pol_km * 1000.0,
            sweep: 'y',
        }
    }

    fn proj4_string(&self) -> String {
        format!(
            "+proj=geos +lon_0={} +h={:.3} +a={:.3} +b={:.4} +sweep=y +units=m +no_defs",
            self.sub_lon_deg,
            self.h_m,
            self.r_eq_km * 1000.0,
            self.r_pol_km * 1000.0
        )
    }

    #[inline]
    fn as_geos(&self) -> Option<&GeosProjection> {
        Some(self)
    }
}
