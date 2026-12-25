use super::{Calibration, SHORT_HALF_MS, SPACE_LEVEL};
use crate::error::{Result, UfscError};
use crate::signal::{dot, median};

// On N25_CT13's scale the first complete pulse is 'b'. Only the rising
// letter sequence sets the scale. The smaller digit pulses come later.
pub fn calibrate(
    samples: &[f64],
    offset_ms: usize,
    period_ms: usize,
    step_ms: usize,
    ramp_len: usize,
) -> Result<Calibration> {
    let half = period_ms / 2;
    if period_ms < 4 * SHORT_HALF_MS || step_ms == 0 || step_ms >= half {
        return Err(UfscError::Calibration(format!(
            "invalid ruler period {period_ms} ms or step {step_ms} ms"
        )));
    }
    let required = offset_ms + ramp_len * period_ms + half + SHORT_HALF_MS;
    if samples.len() < required {
        return Err(UfscError::InsufficientSamples {
            required,
            actual: samples.len(),
        });
    }

    let centers = (1..=ramp_len).map(|j| offset_ms + j * period_ms - step_ms);
    let offsets: Vec<_> = centers
        .clone()
        .map(|center| {
            let start = center - SHORT_HALF_MS;
            let window = &samples[start..center + SHORT_HALF_MS];
            let peak = window
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i);
            peak as f64 - SHORT_HALF_MS as f64
        })
        .collect();
    let phase_ms = median(&offsets).round() as isize;

    let mut long_kernel = vec![0.0; 2 * half];
    let mut baselines = Vec::with_capacity(ramp_len);
    let mut norm = 0.0;
    for (i, center) in centers.enumerate() {
        let k = center
            .checked_add_signed(phase_ms)
            .filter(|&k| k >= half && k + half <= samples.len())
            .ok_or_else(|| UfscError::Calibration("incomplete ruler pulse".into()))?;
        let quarter = period_ms / 4;
        let shoulders = [
            &samples[k - quarter..k - SHORT_HALF_MS],
            &samples[k + SHORT_HALF_MS..k + quarter],
        ];
        let dc = median(&shoulders.concat());
        baselines.push(dc);
        let weight = f64::from(b'b') + i as f64 - SPACE_LEVEL;
        for (acc, &z) in long_kernel.iter_mut().zip(&samples[k - half..k + half]) {
            *acc += weight * (z - dc);
        }
        norm += weight * weight;
    }
    for h in &mut long_kernel {
        *h /= norm;
    }
    let short_kernel = long_kernel[half - SHORT_HALF_MS..half + SHORT_HALF_MS].to_vec();
    let short_energy = dot(&short_kernel, &short_kernel);
    if !short_energy.is_finite() || short_energy <= 1e-18 {
        return Err(UfscError::Calibration("ruler has no pulse energy".into()));
    }

    Ok(Calibration {
        step_ms,
        phase_ms,
        baseline: median(&baselines),
        short_kernel,
        long_kernel,
        short_energy,
    })
}
