use std::borrow::Borrow;
use std::fmt;
use std::str::FromStr;
use std::sync::Arc;

/// Supported geostationary satellite sensor families.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SensorKind {
    Ahi,
    Abi,
    Fci,
    Agri,
}

impl SensorKind {
    /// Lowercase prefix used for Rayleigh LUT filenames (e.g. `ahi_B01_us-standard.rlut`).
    #[inline]
    pub const fn lut_prefix(self) -> &'static str {
        match self {
            Self::Ahi => "ahi",
            Self::Abi => "abi",
            Self::Fci => "fci",
            Self::Agri => "agri",
        }
    }

    /// Short uppercase sensor name.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Ahi => "AHI",
            Self::Abi => "ABI",
            Self::Fci => "FCI",
            Self::Agri => "AGRI",
        }
    }
}

impl fmt::Display for SensorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for SensorKind {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ahi" => Ok(Self::Ahi),
            "abi" => Ok(Self::Abi),
            "fci" => Ok(Self::Fci),
            "agri" => Ok(Self::Agri),
            other => Err(format!(
                "unsupported sensor '{other}' (expected ahi, abi, fci, or agri)"
            )),
        }
    }
}

/// Lightweight, immutable, sensor-agnostic band identifier (e.g. `"B01"`, `"C02"`, `"vis_06"`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BandKey(Arc<str>);

impl BandKey {
    /// Construct a `BandKey` from any string slice without syntax validation.
    #[inline]
    pub fn new(s: impl AsRef<str>) -> Self {
        Self(Arc::from(s.as_ref()))
    }

    /// Parse and validate a band identifier usable in recipe expressions:
    /// non-empty, starts with ASCII alphabetic, and contains only ASCII alphanumeric or `'_'`.
    pub fn parse_ident(s: &str) -> std::result::Result<Self, String> {
        let trimmed = s.trim();
        let mut chars = trimmed.chars();
        let Some(first) = chars.next() else {
            return Err("empty band identifier".to_string());
        };
        if !first.is_ascii_alphabetic() {
            return Err(format!(
                "invalid band identifier '{trimmed}' (must start with an ASCII letter)"
            ));
        }
        if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(format!(
                "invalid band identifier '{trimmed}' (allowed characters: ASCII letters, digits, '_')"
            ));
        }
        Ok(Self::new(trimmed))
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for BandKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl AsRef<str> for BandKey {
    #[inline]
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl Borrow<str> for BandKey {
    #[inline]
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl From<&str> for BandKey {
    #[inline]
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for BandKey {
    #[inline]
    fn from(s: String) -> Self {
        Self(Arc::from(s.into_boxed_str()))
    }
}

impl From<BandId> for BandKey {
    #[inline]
    fn from(id: BandId) -> Self {
        Self::new(id.code())
    }
}

impl FromStr for BandKey {
    type Err = String;

    #[inline]
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Self::parse_ident(s)
    }
}

impl PartialEq<&str> for BandKey {
    #[inline]
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

impl PartialEq<str> for BandKey {
    #[inline]
    fn eq(&self, other: &str) -> bool {
        self.as_str() == other
    }
}

/// Sensor-agnostic metadata describing a discovered satellite band.
#[derive(Clone, Debug)]
pub struct BandMeta {
    pub key: BandKey,
    pub area: crate::geo::AreaDefinition,
    pub central_wavelength_um: f64,
    pub nominal_resolution_m: u32,
    pub quantity: PhysicalQuantity,
}

/// Radiometric calibration coefficient mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum CalibMode {
    /// Use nominal calibration coefficients (default).
    #[default]
    Nominal,
    /// Use updated calibration coefficients when provided by the sensor metadata.
    Update,
}

/// Radiometric calibration output quantity selector.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CalibrationTarget {
    /// Default physical unit (`%` reflectance for VNIR, `K` brightness temperature for IR).
    #[default]
    Physical,
    /// Spectral radiance (`W m^-2 sr^-1 um^-1`).
    Radiance,
}

/// Exact 65536-entry calibration lookup table (256 KB, L2-cache friendly)
/// mapping raw 16-bit digital numbers (`u16`) to calibrated `f32` values.
#[derive(Clone)]
pub struct CalibrationLut {
    band: BandKey,
    quantity: PhysicalQuantity,
    table: Box<[f32; 65_536]>,
}

impl CalibrationLut {
    #[inline]
    pub fn new(band: BandKey, quantity: PhysicalQuantity, table: Box<[f32; 65_536]>) -> Self {
        Self {
            band,
            quantity,
            table,
        }
    }

    pub fn from_fn(
        band: BandKey,
        quantity: PhysicalQuantity,
        mut f: impl FnMut(u16) -> f32,
    ) -> Self {
        let mut table = Box::new([0.0f32; 65_536]);
        for (count, slot) in table.iter_mut().enumerate() {
            *slot = f(count as u16);
        }
        Self {
            band,
            quantity,
            table,
        }
    }

    #[inline]
    pub fn band(&self) -> &BandKey {
        &self.band
    }

    #[inline]
    pub fn quantity(&self) -> PhysicalQuantity {
        self.quantity
    }

    #[inline]
    pub fn calibrate_pixel(&self, count: u16) -> f32 {
        self.table[count as usize]
    }

    #[inline]
    pub fn calibrate_slice(&self, counts: &[u16], out: &mut [f32]) {
        debug_assert_eq!(counts.len(), out.len());
        let table = &self.table;
        for (&c, dst) in counts.iter().zip(out.iter_mut()) {
            *dst = table[c as usize];
        }
    }
}

/// Himawari-8/9 AHI spectral band identifier (`B01`..=`B16`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BandId {
    B01 = 1,
    B02 = 2,
    B03 = 3,
    B04 = 4,
    B05 = 5,
    B06 = 6,
    B07 = 7,
    B08 = 8,
    B09 = 9,
    B10 = 10,
    B11 = 11,
    B12 = 12,
    B13 = 13,
    B14 = 14,
    B15 = 15,
    B16 = 16,
}

impl BandId {
    pub const ALL: [BandId; 16] = [
        Self::B01,
        Self::B02,
        Self::B03,
        Self::B04,
        Self::B05,
        Self::B06,
        Self::B07,
        Self::B08,
        Self::B09,
        Self::B10,
        Self::B11,
        Self::B12,
        Self::B13,
        Self::B14,
        Self::B15,
        Self::B16,
    ];

    #[inline]
    pub fn from_number(num: u16) -> Option<Self> {
        match num {
            1 => Some(Self::B01),
            2 => Some(Self::B02),
            3 => Some(Self::B03),
            4 => Some(Self::B04),
            5 => Some(Self::B05),
            6 => Some(Self::B06),
            7 => Some(Self::B07),
            8 => Some(Self::B08),
            9 => Some(Self::B09),
            10 => Some(Self::B10),
            11 => Some(Self::B11),
            12 => Some(Self::B12),
            13 => Some(Self::B13),
            14 => Some(Self::B14),
            15 => Some(Self::B15),
            16 => Some(Self::B16),
            _ => None,
        }
    }

    #[inline]
    pub const fn number(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn code(self) -> &'static str {
        match self {
            Self::B01 => "B01",
            Self::B02 => "B02",
            Self::B03 => "B03",
            Self::B04 => "B04",
            Self::B05 => "B05",
            Self::B06 => "B06",
            Self::B07 => "B07",
            Self::B08 => "B08",
            Self::B09 => "B09",
            Self::B10 => "B10",
            Self::B11 => "B11",
            Self::B12 => "B12",
            Self::B13 => "B13",
            Self::B14 => "B14",
            Self::B15 => "B15",
            Self::B16 => "B16",
        }
    }

    #[inline]
    pub const fn is_vnir(self) -> bool {
        (self as u8) <= 6
    }

    #[inline]
    pub const fn is_ir(self) -> bool {
        (self as u8) >= 7
    }

    #[inline]
    pub const fn nominal_resolution_m(self) -> u32 {
        match self {
            Self::B03 => 500,
            Self::B01 | Self::B02 | Self::B04 => 1000,
            Self::B05
            | Self::B06
            | Self::B07
            | Self::B08
            | Self::B09
            | Self::B10
            | Self::B11
            | Self::B12
            | Self::B13
            | Self::B14
            | Self::B15
            | Self::B16 => 2000,
        }
    }

    #[inline]
    pub const fn quantity(self) -> PhysicalQuantity {
        if self.is_vnir() {
            PhysicalQuantity::ReflectancePercent
        } else {
            PhysicalQuantity::BrightnessTemperatureK
        }
    }
}

impl fmt::Display for BandId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl FromStr for BandId {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let trimmed = s.trim().to_ascii_uppercase();
        let num_str = trimmed.strip_prefix('B').unwrap_or(&trimmed);
        let num: u16 = num_str
            .parse()
            .map_err(|_| format!("invalid band identifier '{s}' (expected B01..B16 or 1..16)"))?;
        Self::from_number(num)
            .ok_or_else(|| format!("band number {num} out of range (expected 1..=16)"))
    }
}

/// Physical unit produced by band calibration.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PhysicalQuantity {
    /// Albedo / reflectance expressed in percent (`[0, 100]%`).
    ReflectancePercent,
    /// Equivalent blackbody brightness temperature in Kelvin.
    BrightnessTemperatureK,
    /// Spectral radiance in `W m-2 sr-1 um-1`.
    Radiance,
}

impl PhysicalQuantity {
    #[inline]
    pub const fn unit(self) -> &'static str {
        match self {
            Self::ReflectancePercent => "%",
            Self::BrightnessTemperatureK => "K",
            Self::Radiance => "W m-2 sr-1 um-1",
        }
    }
}

impl fmt::Display for PhysicalQuantity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReflectancePercent => f.write_str("reflectance (%)"),
            Self::BrightnessTemperatureK => f.write_str("brightness temperature (K)"),
            Self::Radiance => f.write_str("radiance (W m-2 sr-1 um-1)"),
        }
    }
}

/// Binary byte order declared in HSD Block #1.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ByteOrder {
    LittleEndian,
    BigEndian,
}

impl ByteOrder {
    #[inline]
    pub fn from_hsd_flag(flag: u8) -> Option<Self> {
        match flag {
            0 => Some(Self::LittleEndian),
            1 => Some(Self::BigEndian),
            _ => None,
        }
    }

    #[inline]
    pub fn read_u16(self, bytes: &[u8]) -> u16 {
        let arr: [u8; 2] = bytes[..2].try_into().expect("slice length >= 2");
        match self {
            Self::LittleEndian => u16::from_le_bytes(arr),
            Self::BigEndian => u16::from_be_bytes(arr),
        }
    }

    #[inline]
    pub fn read_u32(self, bytes: &[u8]) -> u32 {
        let arr: [u8; 4] = bytes[..4].try_into().expect("slice length >= 4");
        match self {
            Self::LittleEndian => u32::from_le_bytes(arr),
            Self::BigEndian => u32::from_be_bytes(arr),
        }
    }

    #[inline]
    pub fn read_f32(self, bytes: &[u8]) -> f32 {
        let arr: [u8; 4] = bytes[..4].try_into().expect("slice length >= 4");
        match self {
            Self::LittleEndian => f32::from_le_bytes(arr),
            Self::BigEndian => f32::from_be_bytes(arr),
        }
    }

    #[inline]
    pub fn read_f64(self, bytes: &[u8]) -> f64 {
        let arr: [u8; 8] = bytes[..8].try_into().expect("slice length >= 8");
        match self {
            Self::LittleEndian => f64::from_le_bytes(arr),
            Self::BigEndian => f64::from_be_bytes(arr),
        }
    }

    /// Decode packed raw `u16` pixel bytes into native-endian `u16` values.
    #[inline]
    pub fn decode_u16_slice(self, src: &[u8], dst: &mut [u16]) {
        debug_assert_eq!(src.len(), dst.len() * 2);
        match self {
            Self::LittleEndian => {
                for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                    *out = u16::from_le_bytes([chunk[0], chunk[1]]);
                }
            }
            Self::BigEndian => {
                for (chunk, out) in src.chunks_exact(2).zip(dst.iter_mut()) {
                    *out = u16::from_be_bytes([chunk[0], chunk[1]]);
                }
            }
        }
    }
}
