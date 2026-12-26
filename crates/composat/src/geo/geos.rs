use crate::error::{Result, ComposatError};
use crate::geo::projection::{wrap_lon_180, CrsDescriptor, Projection};

/// Scanning geometry sweep axis for normalized geostationary projections (`+sweep=x|y`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum SweepAxis {
    /// GOES-R ABI fixed grid (`+sweep=x`: scanning angle `x` outer, elevation `y` inner).
    X,
    /// CGMS/JMA/EUMETSAT/CMA nominal grid (`+sweep=y`).
    #[default]
    Y,
}

impl SweepAxis {
    #[inline]
    pub const fn as_char(self) -> char {
        match self {
            Self::X => 'x',
            Self::Y => 'y',
        }
    }

    #[inline]
    pub fn from_char(c: char) -> Option<Self> {
        match c.to_ascii_lowercase() {
            'x' => Some(Self::X),
            'y' => Some(Self::Y),
            _ => None,
        }
    }
}

/// Hand-written normalized geostationary projection (`+proj=geos +sweep=x|y`).
///
/// Internally stores canonical North-up scan-angle affine parameters `(x0_rad, y0_rad, dx_rad, dy_rad)`.
/// Pixel coordinates `(col, line)` used by public methods are **0-based** pixel centers,
/// with `line = 0` at the northernmost row and `y_m` positive North.
#[derive(Clone, Debug)]
pub struct GeosProjection {
    sub_lon_deg: f64,
    r_s_km: f64,
    r_eq_km: f64,
    r_pol_km: f64,
    h_m: f64,
    alpha: f64,
    beta: f64,
    e2: f64,
    coeff_sd: f64,
    x0_rad: f64,
    y0_rad: f64,
    dx_rad: f64,
    dy_rad: f64,
    sweep: SweepAxis,
}

impl GeosProjection {
    /// Construct a `GeosProjection` from canonical North-up fixed-grid scan-angle affine parameters.
    ///
    /// `(x0_rad, y0_rad)` is the scan angle of 0-based pixel center `(0, 0)`,
    /// with `x_rad = x0_rad + col * dx_rad` and `y_rad = y0_rad - line * dy_rad`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_fixed_grid(
        sub_lon_deg: f64,
        r_s_km: f64,
        r_eq_km: f64,
        r_pol_km: f64,
        x0_rad: f64,
        y0_rad: f64,
        dx_rad: f64,
        dy_rad: f64,
        sweep: SweepAxis,
    ) -> Result<Self> {
        if !sub_lon_deg.is_finite()
            || !r_s_km.is_finite()
            || !r_eq_km.is_finite()
            || !r_pol_km.is_finite()
            || !x0_rad.is_finite()
            || !y0_rad.is_finite()
            || !dx_rad.is_finite()
            || !dy_rad.is_finite()
        {
            return Err(ComposatError::Projection(
                "GEOS projection parameters must be finite".to_string(),
            ));
        }
        if dx_rad <= 0.0 || dy_rad <= 0.0 {
            return Err(ComposatError::Projection(format!(
                "GEOS scan-angle increments must be > 0, got dx_rad={dx_rad}, dy_rad={dy_rad}"
            )));
        }
        if !(r_s_km > r_eq_km && r_eq_km > r_pol_km && r_pol_km > 0.0) {
            return Err(ComposatError::Projection(format!(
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

        Ok(Self {
            sub_lon_deg,
            r_s_km,
            r_eq_km,
            r_pol_km,
            h_m,
            alpha,
            beta,
            e2,
            coeff_sd,
            x0_rad,
            y0_rad,
            dx_rad,
            dy_rad,
            sweep,
        })
    }

    /// Construct a `GeosProjection` from CGMS/LRIT/HRIT parameters (`cfac`, `lfac`, `coff`, `loff`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_cgms(
        sub_lon_deg: f64,
        r_s_km: f64,
        r_eq_km: f64,
        r_pol_km: f64,
        cfac: u32,
        lfac: u32,
        coff: f64,
        loff: f64,
        sweep: SweepAxis,
    ) -> Result<Self> {
        if cfac == 0 || lfac == 0 {
            return Err(ComposatError::Projection(
                "GEOS cfac/lfac must be > 0".to_string(),
            ));
        }
        if !coff.is_finite() || !loff.is_finite() {
            return Err(ComposatError::Projection(
                "GEOS coff/loff must be finite".to_string(),
            ));
        }
        let dx_rad = (65_536.0 / (cfac as f64)).to_radians();
        let dy_rad = (65_536.0 / (lfac as f64)).to_radians();
        let x0_rad = (1.0 - coff) * dx_rad;
        let y0_rad = (loff - 1.0) * dy_rad;
        Self::from_fixed_grid(
            sub_lon_deg,
            r_s_km,
            r_eq_km,
            r_pol_km,
            x0_rad,
            y0_rad,
            dx_rad,
            dy_rad,
            sweep,
        )
    }

    #[inline]
    pub fn sub_lon_deg(&self) -> f64 {
        self.sub_lon_deg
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

    #[inline]
    pub fn x0_rad(&self) -> f64 {
        self.x0_rad
    }

    #[inline]
    pub fn y0_rad(&self) -> f64 {
        self.y0_rad
    }

    #[inline]
    pub fn dx_rad(&self) -> f64 {
        self.dx_rad
    }

    #[inline]
    pub fn dy_rad(&self) -> f64 {
        self.dy_rad
    }

    #[inline]
    pub fn sweep(&self) -> SweepAxis {
        self.sweep
    }

    /// Convert 0-based pixel center `(col, line)` to North-up scan angles `(x_rad, y_rad)`.
    #[inline]
    pub fn pixel_to_scan_rad(&self, col: f64, line: f64) -> (f64, f64) {
        let x_rad = self.x0_rad + col * self.dx_rad;
        let y_rad = self.y0_rad - line * self.dy_rad;
        (x_rad, y_rad)
    }

    /// Convert North-up scan angles `(x_rad, y_rad)` to 0-based pixel center `(col, line)`.
    #[inline]
    pub fn scan_rad_to_pixel(&self, x_rad: f64, y_rad: f64) -> (f64, f64) {
        let col = (x_rad - self.x0_rad) / self.dx_rad;
        let line = (self.y0_rad - y_rad) / self.dy_rad;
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

    /// Inverse normalized geostationary projection: North-up scan angles `(x_rad, y_rad)` -> WGS84 `(lon_deg, lat_deg)`.
    /// Returns `None` when the ray misses the Earth ellipsoid (space mask).
    #[inline]
    pub fn scan_rad_to_lonlat(&self, x_rad: f64, y_rad: f64) -> Option<(f64, f64)> {
        let (sx, cx) = x_rad.sin_cos();
        let (sy, cy) = y_rad.sin_cos();
        let rs_cx_cy = self.r_s_km * cx * cy;

        let (s1, s2, s3) = match self.sweep {
            SweepAxis::Y => {
                let a_term = cy * cy + self.alpha * sy * sy;
                let disc = rs_cx_cy * rs_cx_cy - a_term * self.coeff_sd;
                if !disc.is_finite() || disc < 0.0 {
                    return None;
                }
                let sn = (rs_cx_cy - disc.sqrt()) / a_term;
                (self.r_s_km - sn * cx * cy, sn * sx * cy, sn * sy)
            }
            SweepAxis::X => {
                let a_term = sx * sx + cx * cx * (cy * cy + self.alpha * sy * sy);
                let disc = rs_cx_cy * rs_cx_cy - a_term * self.coeff_sd;
                if !disc.is_finite() || disc < 0.0 {
                    return None;
                }
                let sn = (rs_cx_cy - disc.sqrt()) / a_term;
                (self.r_s_km - sn * cx * cy, sn * sx, sn * cx * sy)
            }
        };

        let sxy = (s1 * s1 + s2 * s2).sqrt();
        let lon_deg = wrap_lon_180(self.sub_lon_deg + s2.atan2(s1).to_degrees());
        let lat_deg = (self.alpha * s3).atan2(sxy).to_degrees();
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return None;
        }
        Some((lon_deg, lat_deg))
    }

    /// Forward normalized geostationary projection: WGS84 `(lon_deg, lat_deg)` -> North-up scan angles `(x_rad, y_rad)`.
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
        let (x_rad, y_rad) = match self.sweep {
            SweepAxis::Y => (s2.atan2(r1), s3.atan2((r1 * r1 + s2 * s2).sqrt())),
            SweepAxis::X => (s2.atan2((r1 * r1 + s3 * s3).sqrt()), s3.atan2(r1)),
        };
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
        let min_x = (self.x0_rad - 0.5 * self.dx_rad) * self.h_m;
        let max_x = (self.x0_rad + (width as f64 - 0.5) * self.dx_rad) * self.h_m;
        let max_y = (self.y0_rad - (first_line_0 as f64 - 0.5) * self.dy_rad) * self.h_m;
        let min_y =
            (self.y0_rad - ((first_line_0 + height) as f64 - 0.5) * self.dy_rad) * self.h_m;
        [min_x, min_y, max_x, max_y]
    }

    /// Check whether two `GeosProjection` instances share the same nominal satellite geometry.
    pub fn is_compatible_nominal(&self, other: &Self) -> bool {
        self.sweep == other.sweep
            && (self.sub_lon_deg - other.sub_lon_deg).abs() < 1e-4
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
            sweep: self.sweep.as_char(),
        }
    }

    fn proj4_string(&self) -> String {
        format!(
            "+proj=geos +lon_0={} +h={:.3} +a={:.3} +b={:.4} +sweep={} +units=m +no_defs",
            self.sub_lon_deg,
            self.h_m,
            self.r_eq_km * 1000.0,
            self.r_pol_km * 1000.0,
            self.sweep.as_char()
        )
    }

    #[inline]
    fn as_geos(&self) -> Option<&GeosProjection> {
        Some(self)
    }
}
