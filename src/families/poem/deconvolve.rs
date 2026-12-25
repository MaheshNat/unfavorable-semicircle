use super::layout::{build_line_spans, build_target_mask, segment_cells};
use super::{
    matched_pick, BiasCorrection, Calibration, PulseTrain, ACTIVE_CUTOFF, EXTRA_PULSE_CUTOFF,
    SHORT_HALF_MS, SPACE_LEVEL,
};
use crate::error::{Result, UfscError};
use crate::signal::{self, dot};
use rayon::prelude::*;
use std::f64::consts::TAU;

fn jacobi_deblend(
    kernel: &[f64],
    energy: f64,
    data: &[f64],
    threshold: f64,
    step_ms: usize,
) -> Vec<f64> {
    let side: Vec<f64> = (1..kernel.len() / step_ms)
        .map(|lag| dot(&kernel[lag * step_ms..], kernel) / energy)
        .collect();
    let mut state = data.to_vec();
    let mut dest = state.clone();
    for _ in 0..usize::BITS {
        dest.copy_from_slice(data);
        for (i, &v) in state.iter().enumerate() {
            if v.abs() < threshold {
                continue;
            }
            for (j, &c) in side.iter().enumerate() {
                if i > j {
                    dest[i - j - 1] -= v * c;
                }
                if i + 1 + j < data.len() {
                    dest[i + j + 1] -= v * c;
                }
            }
        }
        let change = dest
            .iter()
            .zip(&state)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        std::mem::swap(&mut state, &mut dest);
        if change < 1e-4 {
            break;
        }
    }
    state
}

// Taylor expansion around the nearest millisecond.
fn shift_kernel(h: &[f64], delta: f64) -> Vec<f64> {
    let mut y = vec![0.0; h.len()];
    for j in 1..h.len().saturating_sub(1) {
        let d1 = 0.5 * (h[j + 1] - h[j - 1]);
        let d2 = h[j + 1] - 2.0 * h[j] + h[j - 1];
        y[j] = h[j] + delta * d1 + 0.5 * delta * delta * d2;
    }
    y
}

fn subtract_pulses(y: &mut [f64], h: &[f64], sites: &[usize], coef: &[f64], step_ms: usize) {
    for (&i, &amp) in sites.iter().zip(coef) {
        for (w, &a) in y[i * step_ms..].iter_mut().zip(h) {
            *w -= amp * a;
        }
    }
}

fn solve_gram_cg(
    kernel: &[f64],
    signal: &[f64],
    sites: &[usize],
    step_ms: usize,
) -> Result<Vec<f64>> {
    if sites.is_empty() {
        return Ok(Vec::new());
    }
    let energy = dot(kernel, kernel);
    if !energy.is_finite() || energy <= 1e-18 {
        return Err(UfscError::Calibration(
            "zero kernel energy in pulse solve".to_owned(),
        ));
    }
    let gram: Vec<f64> = (0..kernel.len() / step_ms)
        .map(|lag| dot(&kernel[lag * step_ms..], kernel) / energy)
        .collect();
    let mut pairs = Vec::new();
    for (j, &site_j) in sites.iter().enumerate() {
        for i in (0..j).rev() {
            let lag = site_j - sites[i];
            if lag >= gram.len() {
                break;
            }
            pairs.push((i, j, gram[lag]));
        }
    }

    let mut residual: Vec<f64> = sites
        .iter()
        .map(|&idx| dot(kernel, &signal[idx * step_ms..]) / energy)
        .collect();
    let mut dir = residual.clone();
    let mut sol = vec![0.0; residual.len()];
    let mut mat_dir = vec![0.0; residual.len()];
    let mut rr = dot(&residual, &residual);
    let rr0 = rr;
    let eps = (f64::EPSILON * rr0).max(1e-28);
    let max_iters = residual.len().max(1);

    for _ in 0..max_iters {
        if rr <= eps {
            break;
        }
        mat_dir.copy_from_slice(&dir);
        for &(row, col, weight) in &pairs {
            mat_dir[row] += dir[col] * weight;
            mat_dir[col] += dir[row] * weight;
        }
        let denom = dot(&dir, &mat_dir);
        if !denom.is_finite() || denom <= 1e-30 {
            break;
        }
        let alpha = rr / denom;
        for idx in 0..sol.len() {
            sol[idx] += alpha * dir[idx];
            residual[idx] -= alpha * mat_dir[idx];
        }
        let rr_next = dot(&residual, &residual);
        let beta = rr_next / rr;
        for (dir_v, &res_v) in dir.iter_mut().zip(&residual) {
            *dir_v = res_v + *dir_v * beta;
        }
        rr = rr_next;
    }

    if !rr.is_finite() || (rr0 > 0.0 && rr > 1e-10 * rr0) {
        return Err(UfscError::Calibration(format!(
            "conjugate gradient failed to converge (residual ratio {:.3e})",
            if rr0 > 0.0 { rr / rr0 } else { rr }
        )));
    }
    Ok(sol)
}

fn restore_signal(
    sig: &[f64],
    kernel: &[f64],
    sites: &[usize],
    step_ms: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let coef = solve_gram_cg(kernel, sig, sites, step_ms)?;
    let mut residual = sig.to_vec();
    subtract_pulses(&mut residual, kernel, sites, &coef, step_ms);
    Ok((coef, residual))
}

fn adapt_phase_and_dc(
    work_sig: &[f64],
    kernel: &[f64],
    sites: &[usize],
    deconv_ticks: usize,
    period_ms: usize,
    step_ms: usize,
) -> Result<(f64, f64)> {
    let fit_ticks = deconv_ticks / 2;
    let span_ms = fit_ticks * step_ms;
    let idx = sites.partition_point(|&k| k < fit_ticks);
    let keep = &sites[..idx];
    if keep.is_empty() || span_ms <= period_ms || span_ms + period_ms > work_sig.len() {
        return Ok((0.0, 0.0));
    }

    let mut delta = 0.0;
    let mut offset = 0.0;
    let mut dkernel = vec![0.0; kernel.len()];

    for _ in 0..10 {
        let shifted_k = shift_kernel(kernel, delta);
        let mut signal = work_sig[..span_ms + period_ms].to_vec();
        for v in &mut signal {
            *v -= offset;
        }
        for j in 1..kernel.len().saturating_sub(1) {
            dkernel[j] = 0.5 * (kernel[j + 1] - kernel[j - 1])
                + delta * (kernel[j + 1] - 2.0 * kernel[j] + kernel[j - 1]);
        }
        let (coef, residual) = restore_signal(&signal, &shifted_k, keep, step_ms)?;
        let mut deriv_resp = vec![0.0; residual.len()];
        subtract_pulses(&mut deriv_resp, &dkernel, keep, &coef, step_ms);
        let res_win = &residual[period_ms..span_ms];
        let drv_win = &deriv_resp[period_ms..span_ms];
        let denom = dot(drv_win, drv_win);
        if denom <= 1e-24 {
            break;
        }
        let step = -dot(res_win, drv_win) / denom;
        let mu = res_win.iter().sum::<f64>() / res_win.len() as f64;
        delta += step;
        offset += mu;
        if step.abs() < 1e-5 && mu.abs() < 1e-8 {
            break;
        }
    }
    Ok((delta, offset))
}

// A pulse can cross the midpoint too. Find a quiet ruler period first,
// then interpolate the last crossing on the way down to silence.
fn end_of_signal(samples: &[f64], baseline: f64, period: usize) -> Result<f64> {
    let half = baseline * 0.5;
    let quiet = samples
        .chunks_exact(period)
        .position(|chunk| signal::mean(chunk).abs() < half.abs())
        .ok_or_else(|| UfscError::Calibration("no silence after the pulse train".into()))?;
    let stop = (quiet + 1) * period;
    let i = samples[..stop]
        .windows(2)
        .rposition(|w| w[0] / half >= 1.0 && w[1] / half < 1.0)
        .ok_or_else(|| UfscError::Calibration("no falling edge after the pulse train".into()))?;
    Ok(i as f64 + (half - samples[i]) / (samples[i + 1] - samples[i]))
}

fn peak_offset(kernel: &[f64]) -> f64 {
    let mid = kernel.len() / 2;
    let (a, b, c) = (kernel[mid - 1], kernel[mid], kernel[mid + 1]);
    let curvature = 2.0 * (a + c - 2.0 * b);
    if curvature.abs() > 1e-15 {
        (a - c) / curvature
    } else {
        0.0
    }
}

fn window_sum(prefix: &[f64], i: usize, radius: usize) -> f64 {
    prefix[(i + radius + 1).min(prefix.len() - 1)] - prefix[i.saturating_sub(radius)]
}

// The cosine peaks at integer byte levels, without deciding which byte a pulse represents.
fn integer_coherence(
    indices: &[usize],
    prefix: &[f64],
    values: &[f64],
    radius: usize,
    b: f64,
) -> f64 {
    if indices.is_empty() {
        return 0.0;
    }
    indices
        .iter()
        .map(|&i| ((values[i] - b * window_sum(prefix, i, radius)) * TAU).cos())
        .sum::<f64>()
        / indices.len() as f64
}

fn fit_bias_coeff(indices: &[usize], prefix: &[f64], values: &[f64], radius: usize) -> f64 {
    if indices.is_empty() {
        return 0.0;
    }
    let data: Vec<(f64, f64)> = indices
        .iter()
        .map(|&i| (window_sum(prefix, i, radius), values[i]))
        .collect();
    let ss: f64 = data.iter().map(|(s, _)| s * s).sum();
    if ss <= 1e-18 {
        return 0.0;
    }
    let scale = data.iter().map(|(s, _)| s.abs()).fold(0.0, f64::max);
    let mut b = 0.0;
    // Denominator bounds each step by the global curvature of the cosine objective.
    for _ in 0..indices.len() {
        let step = data
            .iter()
            .map(|(s, y)| s * ((y - b * s) * TAU).sin())
            .sum::<f64>()
            / (TAU * ss);
        b += step;
        if step.abs() * scale < f64::EPSILON.sqrt() {
            break;
        }
    }
    b
}

fn fit_filler_bias(raw_values: &[f64], mask: &[bool], max_radius: usize) -> BiasCorrection {
    let n = raw_values.len();
    let clean: Vec<f64> = raw_values
        .iter()
        .map(|&v| if v.is_finite() { v } else { SPACE_LEVEL })
        .collect();
    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(0.0);
    let mut train = Vec::new();
    let mut valid = Vec::new();
    let mut last = Vec::new();

    let fit_split = n / 2;
    let half_fit = fit_split / 2;

    for (i, &q) in clean.iter().enumerate() {
        let active = (q - SPACE_LEVEL).abs() >= ACTIVE_CUTOFF;
        prefix.push(prefix[i] + if active { q - SPACE_LEVEL } else { 0.0 });
        if mask[i] || !active {
            continue;
        }
        // Keep every neighborhood window strictly inside its temporal split.
        if i + max_radius < half_fit {
            train.push(i);
        } else if i >= half_fit + max_radius && i + max_radius < fit_split {
            valid.push(i);
        } else if i >= fit_split + max_radius {
            last.push(i);
        }
    }

    if train.len() < 4 || valid.len() < 4 {
        return BiasCorrection::default();
    }

    let val_before = integer_coherence(&valid, &prefix, &clean, 0, 0.0);
    let (best_r, best_k, best_val) = (0..=max_radius)
        .into_par_iter()
        .map(|r| {
            let k = fit_bias_coeff(&train, &prefix, &clean, r);
            let ev = integer_coherence(&valid, &prefix, &clean, r, k);
            (r, k, ev)
        })
        .reduce(
            || (0usize, 0.0f64, val_before),
            |best, cand| {
                if cand
                    .2
                    .total_cmp(&best.2)
                    .then_with(|| best.0.cmp(&cand.0))
                    .is_gt()
                {
                    cand
                } else {
                    best
                }
            },
        );

    BiasCorrection {
        radius_ticks: best_r,
        coefficient: best_k,
        train_count: train.len(),
        validation_count: valid.len(),
        final_count: last.len(),
        validation_before: val_before,
        validation_after: best_val,
        final_before: integer_coherence(&last, &prefix, &clean, 0, 0.0),
        final_after: integer_coherence(&last, &prefix, &clean, best_r, best_k),
    }
}

fn apply_bias_correction(
    mut out: Vec<f64>,
    extended_active: &[bool],
    bias: BiasCorrection,
) -> Vec<f64> {
    if bias.coefficient == 0.0 {
        return out;
    }
    let n = out.len();
    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(0.0);
    for (i, &v) in out.iter().enumerate() {
        let excess = if v.is_finite() { v - SPACE_LEVEL } else { 0.0 };
        prefix.push(prefix[i] + excess);
    }

    for i in 0..n {
        if extended_active[i] && out[i].is_finite() {
            out[i] -= bias.coefficient * window_sum(&prefix, i, bias.radius_ticks);
        }
    }
    out
}

fn refit_with_small_pulses(
    work_sig: &[f64],
    adapted_kernel: &[f64],
    residual_pass1: &[f64],
    sites: &[usize],
    active_range: std::ops::Range<usize>,
    total_ticks: usize,
    step_ms: usize,
) -> Result<(Vec<f64>, Vec<bool>)> {
    let adapted_energy = dot(adapted_kernel, adapted_kernel);
    let mut extended_sites = Vec::with_capacity(sites.len());
    let mut site_cursor = 0;
    for i in active_range.clone() {
        if site_cursor < sites.len() && sites[site_cursor] == i {
            extended_sites.push(i);
            site_cursor += 1;
        } else {
            let proj = dot(adapted_kernel, &residual_pass1[i * step_ms..]) / adapted_energy;
            if proj.abs() >= EXTRA_PULSE_CUTOFF {
                extended_sites.push(i);
            }
        }
    }
    let coef_pass2 = solve_gram_cg(adapted_kernel, work_sig, &extended_sites, step_ms)?;
    let mut extended_values = vec![f64::NAN; total_ticks];
    let mut extended_active = vec![false; total_ticks];
    extended_values[active_range].fill(SPACE_LEVEL);
    for (&site, &amp) in extended_sites.iter().zip(&coef_pass2) {
        extended_values[site] = SPACE_LEVEL + amp;
        extended_active[site] = true;
    }
    Ok((extended_values, extended_active))
}

fn initial_sparse_sites(
    target_1khz: &[f64],
    calibration: &Calibration,
    target_offset_ms: usize,
    base_c: f64,
    active_range: std::ops::Range<usize>,
    step_ms: usize,
) -> (Vec<f64>, Vec<usize>) {
    let phase = calibration.phase_ms;
    let direct: Vec<f64> = active_range
        .clone()
        .map(|i| {
            let center = ((target_offset_ms + i * step_ms) as isize + phase) as usize;
            matched_pick(
                target_1khz,
                &calibration.short_kernel,
                calibration.short_energy,
                center,
                base_c,
            )
        })
        .collect();
    let sparse = jacobi_deblend(
        &calibration.short_kernel,
        calibration.short_energy,
        &direct,
        ACTIVE_CUTOFF,
        step_ms,
    );
    let sites = sparse
        .iter()
        .enumerate()
        .filter(|(_, v)| v.abs() >= ACTIVE_CUTOFF)
        .map(|(at, _)| active_range.start + at)
        .collect();
    (sparse, sites)
}

fn assemble_pass1_values(
    sparse: &[f64],
    sites: &[usize],
    coef_pass1: &[f64],
    residual_pass1: &[f64],
    adapted_kernel: &[f64],
    tick_bounds: (usize, usize),
    step_ms: usize,
) -> Vec<f64> {
    let (start_tick, total_ticks) = tick_bounds;
    let adapted_energy = dot(adapted_kernel, adapted_kernel);
    let mut raw_values = vec![f64::NAN; total_ticks];
    raw_values[start_tick..start_tick + sparse.len()].fill(SPACE_LEVEL);
    for (&i, &coef) in sites.iter().zip(coef_pass1) {
        raw_values[i] += coef;
    }
    for (at, &v) in sparse.iter().enumerate() {
        let i = start_tick + at;
        let res = if v.abs() >= 1.0 {
            dot(adapted_kernel, &residual_pass1[i * step_ms..]) / adapted_energy
        } else {
            0.0
        };
        raw_values[i] += res;
    }
    raw_values
}

fn prepare_working_signal(
    target_1khz: &[f64],
    origin_ms: isize,
    base_c: f64,
    deconv_ticks: usize,
    period_ms: usize,
    step_ms: usize,
) -> Vec<f64> {
    let long_half_ms = period_ms / 2;
    let mut work_sig = vec![0.0; deconv_ticks * step_ms + period_ms];
    let a0 = origin_ms.max(0) as usize;
    let p0 = long_half_ms + (-origin_ms).max(0) as usize;
    let max_copy = deconv_ticks * step_ms - (-origin_ms).max(0) as usize;
    let count = max_copy.min(target_1khz.len().saturating_sub(a0));
    for (dst, &v) in work_sig[p0..p0 + count]
        .iter_mut()
        .zip(&target_1khz[a0..a0 + count])
    {
        *dst = v - base_c;
    }
    work_sig
}

pub struct PulseFit {
    pub sub_ms_shift: f64,
    pub baseline: f64,
    pub raw_values: Vec<f64>,
    origin_ms: isize,
    active: std::ops::Range<usize>,
    step_ms: usize,
    sites: Vec<usize>,
    signal: Vec<f64>,
    kernel: Vec<f64>,
    residual: Vec<f64>,
}

pub fn deconvolve(
    target_1khz: &[f64],
    calibration: &Calibration,
    target_offset_ms: usize,
) -> Result<PulseFit> {
    let step_ms = calibration.step_ms;
    let period_ms = calibration.long_kernel.len();
    let long_half_ms = period_ms / 2;
    let phase = calibration.phase_ms;
    let start_tick = ((SHORT_HALF_MS as isize - phase + (step_ms as isize - 1)) / step_ms as isize)
        .max(0) as usize;

    let required = target_offset_ms + period_ms;
    if target_1khz.len() < required {
        return Err(UfscError::InsufficientSamples {
            required,
            actual: target_1khz.len(),
        });
    }
    let samples = &target_1khz[target_offset_ms..];
    let base_c = signal::median(&samples[SHORT_HALF_MS..period_ms - SHORT_HALF_MS]);
    let end_ms = end_of_signal(samples, base_c, period_ms)? - phase as f64;
    let deconv_ticks = (end_ms / step_ms as f64).floor() as usize;
    let stop_tick = deconv_ticks.saturating_sub(SHORT_HALF_MS.div_ceil(step_ms));
    if stop_tick <= start_tick {
        return Err(UfscError::Calibration(
            "pulse train is shorter than the filter".into(),
        ));
    }

    let (sparse, sites) = initial_sparse_sites(
        target_1khz,
        calibration,
        target_offset_ms,
        base_c,
        start_tick..stop_tick,
        step_ms,
    );

    let origin_ms = target_offset_ms as isize + phase;
    let mut work_sig = prepare_working_signal(
        target_1khz,
        origin_ms,
        base_c,
        deconv_ticks,
        period_ms,
        step_ms,
    );

    let (sub_ms_shift, dc_offset) = adapt_phase_and_dc(
        &work_sig,
        &calibration.long_kernel,
        &sites,
        deconv_ticks,
        period_ms,
        step_ms,
    )?;
    let adapted_kernel = shift_kernel(&calibration.long_kernel, sub_ms_shift);
    let adapted_baseline = base_c + dc_offset;
    for v in &mut work_sig[long_half_ms..long_half_ms + deconv_ticks * step_ms] {
        *v -= dc_offset;
    }

    let (coef_pass1, residual_pass1) = restore_signal(&work_sig, &adapted_kernel, &sites, step_ms)?;
    let total_ticks =
        ((end_ms - peak_offset(&adapted_kernel)) / step_ms as f64 + 0.5).round() as usize;

    let raw_values = assemble_pass1_values(
        &sparse,
        &sites,
        &coef_pass1,
        &residual_pass1,
        &adapted_kernel,
        (start_tick, total_ticks),
        step_ms,
    );

    Ok(PulseFit {
        origin_ms,
        sub_ms_shift,
        baseline: adapted_baseline,
        active: start_tick..stop_tick,
        step_ms,
        sites,
        raw_values,
        signal: work_sig,
        kernel: adapted_kernel,
        residual: residual_pass1,
    })
}

pub fn restore(fit: PulseFit, first_char: usize, stride: usize) -> Result<PulseTrain> {
    let n = fit.raw_values.len();
    let (cells, boundaries) = segment_cells(&fit.raw_values);
    let spans = build_line_spans(&cells, &boundaries, n, first_char, stride);
    let mask = build_target_mask(&cells, &spans, n, stride);
    let bias = fit_filler_bias(&fit.raw_values, &mask, fit.kernel.len() / fit.step_ms / 2);

    // Refitting the weaker pulses changes the heights of their neighbors.
    // Keep the bias fit frozen so these new sites can't influence it.
    let (values, active) = refit_with_small_pulses(
        &fit.signal,
        &fit.kernel,
        &fit.residual,
        &fit.sites,
        fit.active,
        n,
        fit.step_ms,
    )?;
    Ok(PulseTrain {
        origin_ms: fit.origin_ms,
        step_ms: fit.step_ms,
        values: apply_bias_correction(values, &active, bias),
        bias,
    })
}
