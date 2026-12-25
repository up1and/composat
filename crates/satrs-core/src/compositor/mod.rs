use crate::band::BandId;
use crate::enhancer::{encode_rgb_tile, PixelFormat};
use crate::error::{Result, SatrsError};
use crate::recipe::{ChannelExpr, CompositeKind, CompositeRecipe};

/// Lightweight borrowed lookup of calibrated `f32` tile planes indexed by `BandId`.
#[derive(Clone, Debug, Default)]
pub struct BandTileMap<'a> {
    slots: [Option<&'a [f32]>; 16],
}

impl<'a> BandTileMap<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn insert(&mut self, band: BandId, data: &'a [f32]) {
        self.slots[(band.number() as usize) - 1] = Some(data);
    }

    #[inline]
    pub fn get(&self, band: BandId) -> Result<&'a [f32]> {
        self.slots[(band.number() as usize) - 1].ok_or(SatrsError::BandNotFound(band))
    }
}

/// Evaluate a parsed `ChannelExpr` across one tile into `out`.
/// `NaN` values propagate naturally through IEEE-754 arithmetic.
pub fn eval_channel_expr(
    expr: &ChannelExpr,
    bands: &BandTileMap<'_>,
    out: &mut [f32],
) -> Result<()> {
    let n = out.len();
    match expr {
        ChannelExpr::Band(b) => {
            let src = bands.get(*b)?;
            if src.len() != n {
                return Err(SatrsError::Resample(format!(
                    "band {b} tile length {} != output length {n}",
                    src.len()
                )));
            }
            out.copy_from_slice(src);
        }
        ChannelExpr::Difference(a, b) => {
            let sa = bands.get(*a)?;
            let sb = bands.get(*b)?;
            if sa.len() != n || sb.len() != n {
                return Err(SatrsError::Resample(format!(
                    "difference {a}-{b} tile length mismatch (expected {n})"
                )));
            }
            for i in 0..n {
                out[i] = sa[i] - sb[i];
            }
        }
        ChannelExpr::Linear(terms) => {
            out.fill(0.0);
            for &(w, b) in terms {
                let src = bands.get(b)?;
                if src.len() != n {
                    return Err(SatrsError::Resample(format!(
                        "band {b} tile length {} != output length {n}",
                        src.len()
                    )));
                }
                for i in 0..n {
                    out[i] += w * src[i];
                }
            }
        }
    }
    Ok(())
}

/// Reusable per-worker scratch buffers for composite evaluation.
#[derive(Clone, Debug, Default)]
pub struct CompositeScratch {
    pub r: Vec<f32>,
    pub g: Vec<f32>,
    pub b: Vec<f32>,
}

impl CompositeScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn resize(&mut self, pixel_count: usize) {
        self.r.resize(pixel_count, 0.0);
        self.g.resize(pixel_count, 0.0);
        self.b.resize(pixel_count, 0.0);
    }
}

/// Evaluate a validated `CompositeRecipe` over one tile and pack into RGBA8 or RGB8 bytes.
pub fn evaluate_composite_tile(
    recipe: &CompositeRecipe,
    bands: &BandTileMap<'_>,
    format: PixelFormat,
    scratch: &mut CompositeScratch,
    out_bytes: &mut [u8],
) -> Result<()> {
    let spp = format.samples_per_pixel();
    if out_bytes.len() % spp != 0 {
        return Err(SatrsError::Resample(format!(
            "output byte slice length {} not divisible by samples_per_pixel {spp}",
            out_bytes.len()
        )));
    }
    let pixel_count = out_bytes.len() / spp;
    scratch.resize(pixel_count);

    match &recipe.kind {
        CompositeKind::RgbDiff { red, green, blue } => {
            eval_channel_expr(&red.expr, bands, &mut scratch.r[..pixel_count])?;
            eval_channel_expr(&green.expr, bands, &mut scratch.g[..pixel_count])?;
            eval_channel_expr(&blue.expr, bands, &mut scratch.b[..pixel_count])?;
            encode_rgb_tile(
                &scratch.r[..pixel_count],
                &scratch.g[..pixel_count],
                &scratch.b[..pixel_count],
                red.stretch,
                green.stretch,
                blue.stretch,
                format,
                out_bytes,
            );
        }
        CompositeKind::SingleBand { channel } => {
            eval_channel_expr(&channel.expr, bands, &mut scratch.r[..pixel_count])?;
            encode_rgb_tile(
                &scratch.r[..pixel_count],
                &scratch.r[..pixel_count],
                &scratch.r[..pixel_count],
                channel.stretch,
                channel.stretch,
                channel.stretch,
                format,
                out_bytes,
            );
        }
    }
    Ok(())
}
