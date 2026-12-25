use super::HALF;
use crate::error::{Result, UfscError};
use crate::signal::{dot, fft_radix2, mean, pearson_r, sample_linear};
use rayon::prelude::*;
use serde::Serialize;
use std::f64::consts::TAU;
use std::ops::{Range, RangeInclusive};

pub const PREVIEW_RATE: u32 = 22_050;
/// Holds 8 kHz of the preview at 9 times slower without aliasing at 15 times.
pub const RECORDING_RATE: u32 = 1_764;
pub const SPEEDS: RangeInclusive<f64> = 9.0..=15.0;

const FRAME: usize = 2_048;
const BANDS: usize = 96;
const COARSE_HOP: usize = 1_102;
const HOP: usize = 441;
const FINE_HOP: usize = 88;
// Over the fitted 12 s, half a step moves either edge by 8 ms, well inside a frame.
const SPEED_STEP: f64 = 0.0025;
const FIT: Range<f64> = 0.0..12.0;
// The gap after the fit keeps notes that ring on from leaking into the score.
const JUDGE: Range<f64> = 18.0..30.0;
const WINDOWS: usize = 10;
const LAG_S: f64 = 0.6;
const SHIFTS_S: [f64; 6] = [-60.0, -15.0, -5.0, 5.0, 15.0, 60.0];

fn seconds(samples: usize) -> f64 {
    samples as f64 / f64::from(PREVIEW_RATE)
}

fn samples(seconds: f64) -> usize {
    (seconds * f64::from(PREVIEW_RATE)).round().max(0.0) as usize
}

#[derive(Clone, Copy)]
enum View {
    /// Log power in narrow bands, which follows one performance.
    Spectrum,
    /// Balance of the twelve pitch classes, which follows the tune.
    Chroma,
}

struct Listener {
    view: View,
    window: Vec<f64>,
    bands: Vec<Vec<(usize, f64)>>,
}

/// Band levels, one row of `bands` values per frame.
struct Grid {
    bands: usize,
    cells: Vec<f64>,
}

impl Listener {
    fn new(view: View) -> Self {
        let hz = |bin: usize| bin as f64 * f64::from(PREVIEW_RATE) / FRAME as f64;
        let weigh = |weight: &dyn Fn(f64) -> f64| {
            let row: Vec<_> = (1..FRAME / 2)
                .map(|bin| (bin, weight(hz(bin))))
                .filter(|&(_, w)| w > 0.0)
                .collect();
            let total: f64 = row.iter().map(|(_, w)| w).sum();
            row.into_iter().map(|(bin, w)| (bin, w / total)).collect()
        };
        let edge = |i: usize| 200.0 * 40.0_f64.powf(i as f64 / (BANDS + 1) as f64);
        let bands = match view {
            View::Spectrum => (0..BANDS)
                .map(|band| {
                    let (low, mid, high) = (edge(band), edge(band + 1), edge(band + 2));
                    let row: Vec<_> =
                        weigh(&|f| ((f - low) / (mid - low)).min((high - f) / (high - mid)));
                    // The lowest bands are narrower than the spacing between bins.
                    if row.is_empty() {
                        vec![((mid / hz(1)).round() as usize, 1.0)]
                    } else {
                        row
                    }
                })
                .collect(),
            View::Chroma => (0..12)
                .map(|class| {
                    weigh(&|f| {
                        if !(150.0..=4_000.0).contains(&f) {
                            return 0.0;
                        }
                        let away = (12.0 * (f / 440.0).log2() - f64::from(class)).rem_euclid(12.0);
                        (-0.5 * (away.min(12.0 - away) / 0.35).powi(2)).exp()
                    })
                })
                .collect(),
        };
        Self {
            view,
            window: (0..FRAME)
                .map(|i| 0.5 - 0.5 * (TAU * i as f64 / FRAME as f64).cos())
                .collect(),
            bands,
        }
    }

    fn fill_frame(
        &self,
        dst: &mut [f64],
        frame: usize,
        frames: usize,
        hop: usize,
        sound: &(impl Fn(usize) -> f64 + Sync),
    ) {
        if frame >= frames {
            dst.fill(0.0);
            return;
        }
        let base = frame * hop;
        let mut sum = 0.0;
        for (i, slot) in dst.iter_mut().enumerate() {
            let v = sound(base + i);
            *slot = v;
            sum += v;
        }
        let level = sum / FRAME as f64;
        for (x, &w) in dst.iter_mut().zip(&self.window) {
            *x = (*x - level) * w;
        }
    }

    fn write_row(&self, re: &[f64], im: &[f64], sign: f64, power: &mut [f64], out: &mut [f64]) {
        for (k, slot) in (1..FRAME / 2).zip(power.iter_mut()) {
            let (x, y) = (re[k] + sign * re[FRAME - k], im[k] - sign * im[FRAME - k]);
            *slot = 0.25 * (x * x + y * y);
        }
        match self.view {
            View::Spectrum => {
                for (band, slot) in self.bands.iter().zip(out.iter_mut()) {
                    let level: f64 = band.iter().map(|&(bin, w)| w * power[bin - 1]).sum();
                    *slot = (1e4 * level).ln_1p();
                }
            }
            View::Chroma => {
                for (band, slot) in self.bands.iter().zip(out.iter_mut()) {
                    *slot = band.iter().map(|&(bin, w)| w * power[bin - 1].sqrt()).sum();
                }
                let norm = dot(out, out).sqrt() + 1e-9;
                for x in out.iter_mut() {
                    *x /= norm;
                }
            }
        }
    }

    fn grid(&self, len: usize, hop: usize, sound: impl Fn(usize) -> f64 + Sync) -> Grid {
        let frames = (len + hop).saturating_sub(FRAME) / hop;
        let n_bands = self.bands.len();
        let mut cells = vec![0.0; frames * n_bands];
        // Sound is real, so one complex transform carries two frames.
        cells.par_chunks_mut(2 * n_bands).enumerate().for_each_init(
            || (vec![0.0; FRAME], vec![0.0; FRAME], vec![0.0; FRAME / 2 - 1]),
            |(re, im, power), (pair, out)| {
                let frame = pair * 2;
                self.fill_frame(re, frame, frames, hop, &sound);
                self.fill_frame(im, frame + 1, frames, hop, &sound);
                fft_radix2(re, im, false);
                self.write_row(re, im, 1.0, power, &mut out[..n_bands]);
                if out.len() >= 2 * n_bands {
                    self.write_row(re, im, -1.0, power, &mut out[n_bands..2 * n_bands]);
                }
            },
        );
        Grid {
            bands: n_bands,
            cells,
        }
    }

    fn preview(&self, preview: &[f32], span: Range<f64>, hop: usize) -> Grid {
        let from = samples(span.start).min(preview.len());
        let part = &preview[from..samples(span.end).clamp(from, preview.len())];
        self.grid(part.len(), hop, |i| f64::from(part[i]))
    }

    /// Hears `span` of the preview's own time, played back at its first speed.
    fn recording(&self, recording: &[f32], at: Placement, span: Range<f64>, hop: usize) -> Grid {
        let rate = f64::from(RECORDING_RATE);
        let from = (at.start_s + span.start * at.speed) * rate;
        let step = at.speed * rate / f64::from(PREVIEW_RATE);
        self.grid(samples(span.end - span.start), hop, |i| {
            sample_linear(recording, from + i as f64 * step)
        })
    }

    fn whole(&self, recording: &[f32], speed: f64) -> Grid {
        let length = recording.len() as f64 / f64::from(RECORDING_RATE) / speed;
        let origin = Placement {
            speed,
            start_s: 0.0,
        };
        self.recording(recording, origin, 0.0..length, HOP)
    }
}

impl Grid {
    fn frames(&self) -> usize {
        self.cells.len() / self.bands
    }

    fn rows(&self, rows: Range<usize>) -> Self {
        Self {
            bands: self.bands,
            cells: self.cells[rows.start * self.bands..rows.end * self.bands].to_vec(),
        }
    }
}

/// Correlates `template` with every run of frames, each band about its own mean.
fn slide(template: &Grid, cells: &[f64]) -> Vec<f64> {
    let (bands, width) = (template.bands, template.cells.len());
    let frames = width / bands;
    if frames < 2 || cells.len() < width {
        return Vec::new();
    }
    let level = |cells: &[f64], band: usize| {
        cells.iter().skip(band).step_by(bands).sum::<f64>() / frames as f64
    };
    let means: Vec<f64> = (0..bands).map(|b| level(&template.cells, b)).collect();
    let centred: Vec<f64> = template
        .cells
        .iter()
        .zip(means.iter().cycle())
        .map(|(x, m)| x - m)
        .collect();
    let energy = dot(&centred, &centred);
    let mut sums: Vec<f64> = (0..bands)
        .map(|b| level(&cells[..width], b) * frames as f64)
        .collect();
    let mut squares = dot(&cells[..width], &cells[..width]);
    let starts = (cells.len() - width) / bands + 1;
    (0..starts)
        .map(|start| {
            let at = start * bands;
            let spread = squares - dot(&sums, &sums) / frames as f64;
            // Silence leaves only rounding here.
            let r = if spread > 1e-9 * squares {
                dot(&centred, &cells[at..at + width]) / (spread * energy).sqrt()
            } else {
                0.0
            };
            if let Some(next) = cells.get(at + width..at + width + bands) {
                for ((sum, new), old) in sums.iter_mut().zip(next).zip(&cells[at..]) {
                    *sum += new - old;
                    squares += new * new - old * old;
                }
            }
            r
        })
        .collect()
}

/// Compares two equal excerpts the way each view is meant to be read.
fn compare(view: View, a: &Grid, b: &[f64]) -> f64 {
    match view {
        View::Spectrum => {
            let (bands, width) = (a.bands, a.cells.len());
            let frames = width / bands;
            if frames < 2 || b.len() < width {
                return 0.0;
            }
            let inv_frames = 1.0 / frames as f64;
            let (mut cov, mut va, mut vb, mut b_squares) = (0.0, 0.0, 0.0, 0.0);
            for band in 0..bands {
                let (mut sa, mut sb) = (0.0, 0.0);
                for f in 0..frames {
                    let idx = f * bands + band;
                    sa += a.cells[idx];
                    sb += b[idx];
                }
                let (ma, mb) = (sa * inv_frames, sb * inv_frames);
                for f in 0..frames {
                    let idx = f * bands + band;
                    let bv = b[idx];
                    let da = a.cells[idx] - ma;
                    let db = bv - mb;
                    cov += da * db;
                    va += da * da;
                    vb += db * db;
                    b_squares += bv * bv;
                }
            }
            if vb > 1e-9 * b_squares && va > 0.0 {
                cov / (va * vb).sqrt()
            } else {
                0.0
            }
        }
        View::Chroma => pearson_r(&a.cells, b),
    }
}

/// Where the preview starts in the recording, and how much slower it plays.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Placement {
    pub speed: f64,
    pub start_s: f64,
}

impl Placement {
    /// Changes the speed while leaving one preview moment where it was.
    fn at_speed(self, speed: f64, pivot_s: f64) -> Self {
        Self {
            speed,
            start_s: self.start_s + pivot_s * (self.speed - speed),
        }
    }

    fn later(self, seconds: f64) -> Self {
        Self {
            start_s: self.start_s + seconds,
            ..self
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Fit {
    pub at: Placement,
    pub r: f64,
}

/// Tries every speed and start on the first 12 s only.
fn search(
    listener: &Listener,
    recording: &[f32],
    preview: &[f32],
    speeds: &RangeInclusive<f64>,
) -> Option<Fit> {
    let template = listener.preview(preview, FIT, COARSE_HOP);
    let length = recording.len() as f64 / f64::from(RECORDING_RATE);
    let steps = ((speeds.end() / speeds.start()).ln() / SPEED_STEP).ceil() as i32;
    let coarse = (0..=steps)
        .into_par_iter()
        .filter_map(|i| {
            let speed = speeds.start() * (f64::from(i) * SPEED_STEP).exp();
            // The whole preview has to fit, not just the part being searched.
            let room = length / speed - seconds(preview.len());
            if room < 0.0 {
                return None;
            }
            let at = Placement {
                speed,
                start_s: 0.0,
            };
            let grid = listener.recording(recording, at, 0.0..room + FIT.end, COARSE_HOP);
            slide(&template, &grid.cells)
                .into_iter()
                .enumerate()
                .map(|(k, r)| Fit {
                    at: at.later(seconds(k * COARSE_HOP) * speed),
                    r,
                })
                .max_by(|a, b| a.r.total_cmp(&b.r))
        })
        .max_by(|a, b| a.r.total_cmp(&b.r))?;

    let score = |at: Placement| {
        let heard = listener.recording(recording, at, FIT, COARSE_HOP);
        let r = compare(listener.view, &template, &heard.cells);
        Fit { at, r }
    };
    let mut best = coarse;
    // Five halvings end below 0.01% in speed and 2 ms in the preview's time.
    for level in 0..5 {
        let scale = HALF.powi(level + 1);
        let centre = best.at;
        best = (0..9)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (f64::from(i % 3 - 1), f64::from(i / 3 - 1));
                let speed = centre.speed * (1.0 + x * scale * SPEED_STEP);
                let shift = y * scale * seconds(COARSE_HOP) * speed;
                score(centre.at_speed(speed, FIT.end / 2.0).later(shift))
            })
            .chain([best])
            .max_by(|a, b| a.r.total_cmp(&b.r))?;
    }
    Some(best)
}

/// Scores of the reversed excerpt at every start in the recording.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Null {
    pub placements: usize,
    pub mean: f64,
    pub sd: f64,
    pub max: f64,
}

impl Null {
    fn new(scores: &[f64]) -> Self {
        Self {
            placements: scores.len(),
            mean: mean(scores),
            sd: deviation(scores),
            max: scores.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Judged {
    pub r: f64,
    pub shifted: [(f64, f64); 6],
    /// The same notes one semitone lower and higher, at the matching tempo.
    pub wrong_speed: [f64; 2],
    pub reversed: Null,
}

impl Judged {
    fn new(
        listener: &Listener,
        recording: &[f32],
        preview: &[f32],
        backward: &[f32],
        at: Placement,
        whole: &Grid,
    ) -> Self {
        let view = listener.view;
        let end = JUDGE.end.min(seconds(preview.len()));
        let span = JUDGE.start..end;
        let excerpt = listener.preview(preview, span.clone(), HOP);
        let score = |at: Placement| {
            let heard = listener.recording(recording, at, span.clone(), HOP);
            compare(view, &excerpt, &heard.cells)
        };
        let centre = (span.start + span.end) / 2.0;
        let semitone = |n: f64| score(at.at_speed(at.speed * (n / 12.0).exp2(), centre));

        let from = seconds(preview.len()) - end;
        let decoy = listener.preview(backward, from..from + end - span.start, HOP);
        let scores = match view {
            View::Spectrum => slide(&decoy, &whole.cells),
            View::Chroma => whole
                .cells
                .par_windows(decoy.cells.len())
                .step_by(whole.bands)
                .map(|heard| compare(view, &decoy, heard))
                .collect(),
        };
        Self {
            r: score(at),
            shifted: SHIFTS_S.map(|shift| (shift, score(at.later(shift)))),
            wrong_speed: [-1.0, 1.0].map(semitone),
            reversed: Null::new(&scores),
        }
    }
}

/// A tenth of the preview, scored where the fit put it and nowhere else.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Window {
    pub from_s: f64,
    pub to_s: f64,
    pub r: f64,
    pub reversed: Null,
    pub passed: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Windows {
    pub scores: Vec<Window>,
    /// Wrong sound this long covers a whole window wherever it starts. Anything
    /// shorter can hide beside enough of the right sound.
    pub always_covers_s: f64,
}

impl Windows {
    fn new(
        listener: &Listener,
        recording: &[f32],
        preview: &[f32],
        backward: &[f32],
        at: Placement,
        whole: &Grid,
    ) -> Self {
        let length = seconds(preview.len());
        let ours = listener.preview(preview, 0.0..length, HOP);
        let mirrored = listener.preview(backward, 0.0..length, HOP);
        let theirs = listener.recording(recording, at, 0.0..length, HOP);
        let frames = ours.frames().min(theirs.frames());
        let part = |i: usize| i * frames / WINDOWS..(i + 1) * frames / WINDOWS;
        let scores: Vec<Window> = (0..WINDOWS)
            .into_par_iter()
            .map(|i| {
                let rows = part(i);
                let decoy = mirrored.rows(frames - rows.end..frames - rows.start);
                let reversed = Null::new(&slide(&decoy, &whole.cells));
                let excerpt = ours.rows(rows.clone());
                let r = compare(listener.view, &excerpt, &theirs.rows(rows.clone()).cells);
                Window {
                    from_s: seconds(rows.start * HOP),
                    to_s: seconds(rows.end * HOP),
                    r,
                    reversed,
                    passed: r > reversed.max,
                }
            })
            .collect();

        let longest = scores.iter().map(|w| w.to_s - w.from_s).fold(0.0, f64::max);
        Self {
            scores,
            always_covers_s: 2.0 * longest,
        }
    }

    fn passed_s(&self) -> f64 {
        let passed = self.scores.iter().filter(|w| w.passed);
        passed.map(|w| w.to_s - w.from_s).sum()
    }
}

fn deviation(xs: &[f64]) -> f64 {
    let centre = mean(xs);
    let squares: Vec<f64> = xs.iter().map(|x| (x - centre).powi(2)).collect();
    mean(&squares).sqrt()
}

/// How far each tenth of the preview sits from one constant speed.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Drift {
    pub lags_ms: [f64; WINDOWS],
    /// Speed over the whole preview, from the slope of the lags.
    pub speed: f64,
    /// Widest gap and scatter once that slope is taken out.
    pub span_ms: f64,
    pub jitter_ms: f64,
    /// Furthest any one tenth sits from the line. Clipping noise can move a peak
    /// by an amount the step size does not bound, so this is not a pass rule.
    pub largest_ms: f64,
}

impl Drift {
    fn new(listener: &Listener, recording: &[f32], preview: &[f32], at: Placement) -> Self {
        let length = seconds(preview.len());
        let ours = listener.preview(preview, 0.0..length, FINE_HOP);
        let reach = samples(LAG_S) / FINE_HOP;
        let pad = seconds(reach * FINE_HOP);
        let theirs = listener.recording(recording, at, -pad..length + pad, FINE_HOP);
        let bands = ours.bands;
        let frames = ours.cells.len() / bands / WINDOWS;
        let hop_ms = 1e3 * seconds(FINE_HOP);
        let lags_ms = std::array::from_fn(|i| {
            let from = i * frames * bands;
            let part = Grid {
                bands,
                cells: ours.cells[from..from + frames * bands].to_vec(),
            };
            let end = (from + (frames + 2 * reach) * bands).min(theirs.cells.len());
            let best = slide(&part, &theirs.cells[from..end])
                .into_iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .map_or(0, |(k, _)| k);
            (best as f64 - reach as f64) * hop_ms
        });
        let times: [f64; WINDOWS] =
            std::array::from_fn(|i| (i as f64 + HALF) * seconds(frames * FINE_HOP));
        let (centre, level) = (mean(&times), mean(&lags_ms));
        let run = times.map(|t| t - centre);
        let slope = dot(&run, &lags_ms) / dot(&run, &run);
        let left: Vec<f64> = run
            .iter()
            .zip(&lags_ms)
            .map(|(t, lag)| lag - level - slope * t)
            .collect();
        let (low, high) = left
            .iter()
            .fold((f64::MAX, f64::MIN), |(l, h), &x| (l.min(x), h.max(x)));
        Self {
            lags_ms,
            span_ms: high - low,
            jitter_ms: deviation(&left),
            largest_ms: high.max(-low),
            speed: at.speed * (1.0 + slope / 1e3),
        }
    }
}

/// What a pass leaves open, repeated in every receipt.
const LIMITS: &str = "a cover with the same notes and timing would also pass, \
    as can wrong sound that does not fill a whole window";

/// Agreement in notes, timing and rough tone. It cannot tell the published
/// recording from another instrument playing the same notes in exact time.
#[derive(Clone, Debug, Serialize)]
pub struct Match {
    pub limits: &'static str,
    pub fit: Fit,
    pub reversed_fit: Fit,
    pub end_s: f64,
    /// Share of the recording under windows that passed.
    pub coverage: f64,
    pub windows: Windows,
    pub spectrum: Judged,
    pub chroma: Judged,
    pub drift: Drift,
    pub reversed_drift: Drift,
    pub drift_step_ms: f64,
}

impl Match {
    pub fn passed(&self) -> bool {
        let real = &self.spectrum;
        // A decoy that keeps half the true score has not collapsed.
        let collapsed = |r: f64| r < HALF * real.r;
        // A search over the same speeds and starts sets the bar for the fit, and
        // the best of all reversed placements sets it for the unseen part.
        self.fit.r > self.reversed_fit.r
            && real.r > real.reversed.max
            && self.windows.scores.iter().all(|w| w.passed)
            && self.chroma.r > self.chroma.reversed.max
            && real.shifted.iter().all(|&(_, r)| collapsed(r))
            && real.wrong_speed.iter().all(|&r| collapsed(r))
            // One tape speed leaves less scatter than one analysis step.
            && self.drift.jitter_ms < self.drift_step_ms
            && self.reversed_drift.jitter_ms > self.drift_step_ms
    }
}

/// Finds the preview from its first 12 s without hints, then judges its last 12 s there.
pub fn verify(recording: &[f32], preview: &[f32], speeds: RangeInclusive<f64>) -> Result<Match> {
    // The judged part has to outlast the fitted gap by at least one window.
    let least = samples(JUDGE.start + JUDGE.end / WINDOWS as f64);
    if preview.len() < least {
        return Err(UfscError::InsufficientSamples {
            required: least,
            actual: preview.len(),
        });
    }
    let backward: Vec<f32> = preview.iter().rev().copied().collect();
    let listener = Listener::new(View::Spectrum);
    let find = |preview: &[f32]| {
        search(&listener, recording, preview, &speeds).ok_or_else(|| {
            let slowed = seconds(preview.len()) * speeds.start() * f64::from(RECORDING_RATE);
            UfscError::InsufficientSamples {
                required: slowed.ceil() as usize,
                actual: recording.len(),
            }
        })
    };
    let (fit, reversed_fit) = (find(preview)?, find(&backward)?);
    let whole_spectrum = listener.whole(recording, fit.at.speed);
    let length = seconds(preview.len());
    let windows = Windows::new(
        &listener,
        recording,
        preview,
        &backward,
        fit.at,
        &whole_spectrum,
    );
    let spectrum = Judged::new(
        &listener,
        recording,
        preview,
        &backward,
        fit.at,
        &whole_spectrum,
    );
    let chroma_listener = Listener::new(View::Chroma);
    let whole_chroma = chroma_listener.whole(recording, fit.at.speed);
    let chroma = Judged::new(
        &chroma_listener,
        recording,
        preview,
        &backward,
        fit.at,
        &whole_chroma,
    );
    Ok(Match {
        limits: LIMITS,
        fit,
        reversed_fit,
        end_s: fit.at.start_s + length * fit.at.speed,
        coverage: windows.passed_s() * fit.at.speed * f64::from(RECORDING_RATE)
            / recording.len() as f64,
        windows,
        spectrum,
        chroma,
        drift: Drift::new(&listener, recording, preview, fit.at),
        reversed_drift: Drift::new(&listener, recording, &backward, reversed_fit.at),
        drift_step_ms: 1e3 * seconds(FINE_HOP),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::correlate::testing::noise;

    const LENGTH_S: usize = 30;

    /// A plucked melody with a new random note every quarter second.
    fn melody(seed: u64) -> Vec<f32> {
        played_with(seed, [1.0, 0.5, 1.0 / 3.0], 0.0)
    }

    /// Notes run up to `sway_s` early and late, three times over the melody.
    fn played_with(seed: u64, harmonics: [f64; 3], sway_s: f64) -> Vec<f32> {
        let onset =
            move |i: usize| samples(i as f64 / 4.0 + sway_s * (TAU * i as f64 / 40.0).sin());
        noise(4 * LENGTH_S, seed)
            .into_iter()
            .enumerate()
            .flat_map(|(i, key)| {
                let note = onset(i + 1) - onset(i);
                let hz = 220.0 * (f64::from(key % 36) / 12.0).exp2();
                (0..note).map(move |i| {
                    let t = seconds(i);
                    let tone = |(k, weight): (f64, f64)| weight * (TAU * k * hz * t).sin();
                    let chord: f64 = [1.0, 2.0, 3.0].into_iter().zip(harmonics).map(tone).sum();
                    ((-8.0 * t).exp() * chord) as f32
                })
            })
            .collect()
    }

    /// Slows the preview, clips it as the recording does and surrounds it with hiss.
    fn slowed(preview: &[f32], at: Placement, seed: u64) -> Vec<f32> {
        let rate = f64::from(RECORDING_RATE);
        let end_s = at.start_s + LENGTH_S as f64 * at.speed + 70.0;
        noise((end_s * rate) as usize, seed)
            .into_iter()
            .enumerate()
            .map(|(i, hiss)| {
                let t = (i as f64 / rate - at.start_s) / at.speed * f64::from(PREVIEW_RATE);
                let inside = t >= 0.0 && t < preview.len() as f64;
                let tone = if inside {
                    sample_linear(preview, t)
                } else {
                    0.0
                };
                let mixed = tone + (f64::from(hiss) - 128.0) / 1_280.0;
                if mixed > 0.1 {
                    0.7
                } else {
                    -0.7
                }
            })
            .collect()
    }

    const PLANTED: Placement = Placement {
        speed: 12.137,
        start_s: 7.3,
    };

    const NEAR: RangeInclusive<f64> = 12.11..=12.14;

    #[test]
    fn finds_a_planted_preview_and_rejects_its_decoys() {
        let preview = melody(7);
        let recording = slowed(&preview, PLANTED, 11);
        let found = verify(&recording, &preview, NEAR).unwrap();
        assert!(found.passed(), "{found:?}");
        assert!((found.drift.speed / PLANTED.speed - 1.0).abs() < 1e-3);
        // Half a second of the recording is 40 ms of the preview.
        assert!((found.fit.at.start_s - PLANTED.start_s).abs() < 0.5);
    }

    #[test]
    fn an_unrelated_preview_does_not_pass() {
        let recording = slowed(&melody(7), PLANTED, 11);
        let found = verify(&recording, &melody(99), NEAR).unwrap();
        assert!(!found.passed(), "{found:?}");
    }

    /// The planted recording with one stretch of the preview swapped for another tune.
    fn patched(from_s: f64, to_s: f64) -> Match {
        let preview = melody(7);
        let mut played = preview.clone();
        let gap = samples(from_s)..samples(to_s);
        played[gap.clone()].copy_from_slice(&melody(99)[gap]);
        verify(&slowed(&played, PLANTED, 11), &preview, NEAR).unwrap()
    }

    #[test]
    fn wrong_sound_fails_once_it_must_fill_a_window() {
        // One second of three is not enough to sink a window.
        let brief = patched(13.0, 14.0);
        assert!(brief.passed());
        // Starting mid-window leaves the most of it beside the right sound.
        let long = patched(13.5, 13.5 + brief.windows.always_covers_s);
        assert!(!long.passed(), "{long:?}");
        assert!(long.coverage < brief.coverage);
    }

    /// A known gap, kept here so that nobody claims more than this shows.
    #[test]
    fn a_cover_in_exact_time_also_passes() {
        let recording = slowed(&melody(7), PLANTED, 11);
        let cover = played_with(7, [0.3, 1.0, 0.6], 0.0);
        assert!(verify(&recording, &cover, NEAR).unwrap().passed());
    }

    #[test]
    fn the_same_notes_in_uneven_time_do_not_pass() {
        let recording = slowed(&melody(7), PLANTED, 11);
        let rubato = played_with(7, [1.0, 0.5, 1.0 / 3.0], 0.02);
        let found = verify(&recording, &rubato, NEAR).unwrap();
        assert!(!found.passed(), "{found:?}");
        assert!(found.drift.jitter_ms > found.drift_step_ms);
    }

    #[test]
    fn short_inputs_are_errors() {
        let preview = melody(7);
        assert!(verify(&[0.0; 1_000], &preview, SPEEDS).is_err());
        assert!(verify(&[0.0; 1_000], &preview[..1_000], SPEEDS).is_err());
    }
}
