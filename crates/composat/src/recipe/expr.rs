use std::collections::BTreeSet;

use crate::band::BandKey;
use crate::error::{ComposatError, Result};
use crate::modifier::NirReflectanceConfig;

/// Parsed arithmetic channel expression over calibrated satellite bands.
#[derive(Clone, Debug, PartialEq)]
pub enum ChannelExpr {
    /// Single band value.
    Band(BandKey),
    /// Difference `a - b`.
    Difference(BandKey, BandKey),
    /// General weighted linear combination `sum(weight * band)`.
    Linear(Vec<(f32, BandKey)>),
    /// Daytime solar reflective component (%) of a 3.7–3.9 um NIR band.
    NirReflectance {
        nir_band: BandKey,
        thermal_band: BandKey,
        co2_band: Option<BandKey>,
        config: NirReflectanceConfig,
    },
}

impl ChannelExpr {
    /// Parse expressions such as `"B13"`, `"B15 - B13"`, `"B02 + B04"`,
    /// or `"0.85 * B02 + 0.15 * B04"`.
    pub fn parse(input: &str) -> Result<Self> {
        let s = input.trim();
        if s.is_empty() {
            return Err(ComposatError::Recipe("empty channel expression".to_string()));
        }

        // Tokenize signed additive terms split by '+' or '-'.
        let bytes = s.as_bytes();
        let mut terms: Vec<(f32, BandKey)> = Vec::new();
        let mut pos = 0usize;
        let mut next_sign = 1.0f32;
        let mut expect_term = true;

        while pos < bytes.len() {
            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos >= bytes.len() {
                break;
            }

            if !expect_term {
                match bytes[pos] {
                    b'+' => {
                        next_sign = 1.0;
                        pos += 1;
                        expect_term = true;
                        continue;
                    }
                    b'-' => {
                        next_sign = -1.0;
                        pos += 1;
                        expect_term = true;
                        continue;
                    }
                    other => {
                        return Err(ComposatError::Recipe(format!(
                            "unexpected character '{}' in expression '{input}'",
                            other as char
                        )));
                    }
                }
            }

            // Optional leading unary sign on a term.
            if bytes[pos] == b'+' {
                pos += 1;
                while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
            } else if bytes[pos] == b'-' {
                next_sign = -next_sign;
                pos += 1;
                while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
            }

            // Read until next top-level '+' or '-' (preserving scientific-notation exponents before '*').
            let start = pos;
            let mut seen_mul = false;
            while pos < bytes.len() {
                let b = bytes[pos];
                if b == b'*' {
                    seen_mul = true;
                } else if (b == b'+' || b == b'-')
                    && !(!seen_mul
                        && pos >= start + 2
                        && matches!(bytes[pos - 1], b'e' | b'E')
                        && (bytes[pos - 2].is_ascii_digit() || bytes[pos - 2] == b'.')
                        && bytes.get(pos + 1).is_some_and(u8::is_ascii_digit))
                {
                    break;
                }
                pos += 1;
            }
            let raw_term = s[start..pos].trim();
            if raw_term.is_empty() {
                return Err(ComposatError::Recipe(format!(
                    "empty term in expression '{input}'"
                )));
            }

            let (weight, band) = if let Some((lhs, rhs)) = raw_term.split_once('*') {
                let w: f32 = lhs.trim().parse().map_err(|_| {
                    ComposatError::Recipe(format!(
                        "invalid numeric weight '{}' in expression '{input}'",
                        lhs.trim()
                    ))
                })?;
                if !w.is_finite() {
                    return Err(ComposatError::Recipe(format!(
                        "non-finite weight in expression '{input}'"
                    )));
                }
                let b = BandKey::parse_ident(rhs.trim()).map_err(|e| {
                    ComposatError::Recipe(format!("invalid band in expression '{input}': {e}"))
                })?;
                (next_sign * w, b)
            } else {
                let b = BandKey::parse_ident(raw_term).map_err(|e| {
                    ComposatError::Recipe(format!("invalid band in expression '{input}': {e}"))
                })?;
                (next_sign, b)
            };

            terms.push((weight, band));
            expect_term = false;
        }

        if expect_term || terms.is_empty() {
            return Err(ComposatError::Recipe(format!(
                "incomplete channel expression '{input}'"
            )));
        }

        match terms.as_slice() {
            [(w, b)] if (*w - 1.0).abs() <= f32::EPSILON => Ok(Self::Band(b.clone())),
            [(w1, b1), (w2, b2)]
                if (*w1 - 1.0).abs() <= f32::EPSILON && (*w2 + 1.0).abs() <= f32::EPSILON =>
            {
                Ok(Self::Difference(b1.clone(), b2.clone()))
            }
            _ => Ok(Self::Linear(terms)),
        }
    }

    /// Return deduplicated list of bands referenced by this expression.
    pub fn required_bands(&self) -> Vec<BandKey> {
        let mut set = BTreeSet::new();
        match self {
            Self::Band(b) => {
                set.insert(b.clone());
            }
            Self::Difference(a, b) => {
                set.insert(a.clone());
                set.insert(b.clone());
            }
            Self::Linear(terms) => {
                for (_, b) in terms {
                    set.insert(b.clone());
                }
            }
            Self::NirReflectance {
                nir_band,
                thermal_band,
                co2_band,
                ..
            } => {
                set.insert(nir_band.clone());
                set.insert(thermal_band.clone());
                if let Some(co2) = co2_band {
                    set.insert(co2.clone());
                }
            }
        }
        set.into_iter().collect()
    }

    /// True if evaluating this expression requires observation angles.
    pub fn requires_angles(&self) -> bool {
        matches!(self, Self::NirReflectance { .. })
    }

    /// Rewrite every band key referenced by this expression using `f`.
    pub fn map_bands<E>(
        &self,
        mut f: impl FnMut(&BandKey) -> std::result::Result<BandKey, E>,
    ) -> std::result::Result<Self, E> {
        match self {
            Self::Band(b) => Ok(Self::Band(f(b)?)),
            Self::Difference(a, b) => Ok(Self::Difference(f(a)?, f(b)?)),
            Self::Linear(terms) => {
                let mut out = Vec::with_capacity(terms.len());
                for (w, b) in terms {
                    out.push((*w, f(b)?));
                }
                Ok(Self::Linear(out))
            }
            Self::NirReflectance {
                nir_band,
                thermal_band,
                co2_band,
                config,
            } => {
                let nir_band = f(nir_band)?;
                let thermal_band = f(thermal_band)?;
                let co2_band = match co2_band {
                    Some(b) => Some(f(b)?),
                    None => None,
                };
                Ok(Self::NirReflectance {
                    nir_band,
                    thermal_band,
                    co2_band,
                    config: config.clone(),
                })
            }
        }
    }
}
