use crate::recipe::SharpenSpec;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum GuideChannel {
    Red,
    Green,
    Blue,
    External,
}

fn compute_box_mean(
    guide: &[f32],
    tw: usize,
    th: usize,
    box_ratio: usize,
    lw: usize,
    lh: usize,
    out: &mut [f32],
) {
    for ly_lo in 0..lh {
        let y0 = ly_lo * box_ratio;
        let y1 = (y0 + box_ratio).min(th);
        for lx_lo in 0..lw {
            let x0 = lx_lo * box_ratio;
            let x1 = (x0 + box_ratio).min(tw);
            let mut sum = 0.0f32;
            let mut count = 0u32;
            for y in y0..y1 {
                let row = y * tw;
                for x in x0..x1 {
                    let v = guide[row + x];
                    if v.is_finite() {
                        sum += v;
                        count += 1;
                    }
                }
            }
            out[ly_lo * lw + lx_lo] = if count > 0 {
                sum / (count as f32)
            } else {
                f32::NAN
            };
        }
    }
}

pub(super) fn apply_ratio_sharpen<const N: usize>(
    guide: &[f32],
    guide_low: &mut [f32],
    mut targets: [&mut [f32]; N],
    tw: usize,
    th: usize,
    box_ratio: usize,
    sharpen: &SharpenSpec,
) {
    if box_ratio <= 1 {
        return;
    }
    let lw = tw.div_ceil(box_ratio);
    let lh = th.div_ceil(box_ratio);
    compute_box_mean(guide, tw, th, box_ratio, lw, lh, guide_low);
    let min_low = sharpen.min_low_res_refl;
    let min_ratio = sharpen.min_ratio;
    let max_ratio = sharpen.max_ratio;
    if !min_ratio.is_finite() || !max_ratio.is_finite() || min_ratio > max_ratio {
        return;
    }
    for ly in 0..th {
        let row = ly * tw;
        let lo_row = (ly / box_ratio) * lw;
        for lx in 0..tw {
            let idx = row + lx;
            let r_hi = guide[idx];
            let r_lo = guide_low[lo_row + (lx / box_ratio)];
            if r_hi.is_finite() && r_lo.is_finite() && r_lo > min_low && r_hi > 0.0 {
                let ratio = (r_hi / r_lo).clamp(min_ratio, max_ratio);
                for target in &mut targets {
                    target[idx] *= ratio;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::band::BandKey;

    fn spec() -> SharpenSpec {
        SharpenSpec {
            enabled: true,
            high_res_band: BandKey::new("C02"),
            min_ratio: 0.0,
            max_ratio: 4.0,
            min_low_res_refl: 1e-3,
        }
    }

    #[test]
    fn ratio_sharpen_supports_ratio_2_and_4_including_partial_edges() {
        let s = spec();
        // Ratio 2 on 4x4: top-left 2x2 has mean 20 (spike 50 at (0,0)); top-right 2x2 is flat 10.
        let mut guide = vec![10.0f32; 16];
        guide[0] = 50.0;
        let mut target = vec![10.0f32; 16];
        let mut lo = vec![0.0f32; 4];
        apply_ratio_sharpen(&guide, &mut lo, [&mut target], 4, 4, 2, &s);
        assert!((target[0] - 25.0).abs() < 1e-5);
        assert!((target[1] - 5.0).abs() < 1e-5);
        assert!((target[2] - 10.0).abs() < 1e-5); // separate 2x2 block unaffected

        // Ratio 4 on odd 5x5 grid: block (0,0) covers 4x4 (15x10 + 50 => mean 12.5); edge col/row separate.
        let mut g5 = vec![10.0f32; 25];
        g5[0] = 50.0;
        g5[4] = 30.0; // partial right edge block (1x4) -> col 4 rows 0..4 => mean (30+30)/4 = 15
        let mut t5 = vec![10.0f32; 25];
        let mut lo5 = vec![0.0f32; 4]; // ceil(5/4) * ceil(5/4) = 2 * 2
        apply_ratio_sharpen(&g5, &mut lo5, [&mut t5], 5, 5, 4, &s);
        assert!((t5[0] - 10.0 * (50.0 / 12.5)).abs() < 1e-4);
        assert!((t5[2] - 10.0 * (10.0 / 12.5)).abs() < 1e-4); // same 4x4 block dimmed by spike
        assert!((t5[4] - 10.0 * (30.0 / 15.0)).abs() < 1e-4);
        assert!((t5[24] - 10.0).abs() < 1e-5); // 1x1 bottom-right corner block
    }

    #[test]
    fn ratio_sharpen_noops_for_ratio_zero_or_one() {
        let s = spec();
        let guide = vec![50.0f32, 10.0, 10.0, 10.0];
        let mut lo = vec![0.0f32; 4];
        for r in [0, 1] {
            let mut target = vec![7.0f32; 4];
            apply_ratio_sharpen(&guide, &mut lo, [&mut target], 2, 2, r, &s);
            assert_eq!(target, vec![7.0; 4]);
        }
    }
}
