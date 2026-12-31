use crate::recipe::SharpenSpec;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum GuideChannel {
    Red,
    Green,
    Blue,
    External,
}

fn compute_box_mean(guide: &[f32], tw: usize, th: usize, lw: usize, lh: usize, out: &mut [f32]) {
    for ly_lo in 0..lh {
        let y0 = ly_lo * 2;
        let y1 = (y0 + 2).min(th);
        for lx_lo in 0..lw {
            let x0 = lx_lo * 2;
            let x1 = (x0 + 2).min(tw);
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
    sharpen: &SharpenSpec,
) {
    let lw = tw.div_ceil(2);
    let lh = th.div_ceil(2);
    compute_box_mean(guide, tw, th, lw, lh, guide_low);
    let min_low = sharpen.min_low_res_refl;
    let min_ratio = sharpen.min_ratio;
    let max_ratio = sharpen.max_ratio;
    if !min_ratio.is_finite() || !max_ratio.is_finite() || min_ratio > max_ratio {
        return;
    }
    for ly in 0..th {
        let row = ly * tw;
        let lo_row = (ly / 2) * lw;
        for lx in 0..tw {
            let idx = row + lx;
            let r_hi = guide[idx];
            let r_lo = guide_low[lo_row + (lx / 2)];
            if r_hi.is_finite() && r_lo.is_finite() && r_lo > min_low && r_hi > 0.0 {
                let ratio = (r_hi / r_lo).clamp(min_ratio, max_ratio);
                for target in &mut targets {
                    target[idx] *= ratio;
                }
            }
        }
    }
}
