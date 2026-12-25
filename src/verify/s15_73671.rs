//! Signed-byte name and export tables in clip 73671. Slot detection has
//! no vocabulary. Verification uses only the published engine symbols.

use super::sampling::Sampler;
use crate::error::{Result, UfscError};
use crate::signal::{mean, median, pearson_r};
use serde::Serialize;
use std::ops::Range;

const NAMES: Range<usize> = 1596..3459;
const EXPORT: usize = 4259;
const WINDOW: usize = 560;
const STRIDES: [usize; 3] = [64, 68, 72];
const MAX_NAME: usize = 64;
const S8_NOISE: f64 = 0.1;
const PUBLIC: &[&str] = &[
    "bAllowDeletion",
    "bCommentBubbleVisible",
    "bLegacyGeneratedClassIsAuthoritative",
    "bLegacyNeedToPurgeSkelRefs",
    "Blueprint",
    "BlueprintGeneratedClass",
    "BlueprintGuid",
    "BlueprintInternalUseOnly",
    "BlueprintSystemVersion",
    "BlueprintType",
    "BodyInstance",
    "BoolProperty",
    "bOverrideFunction",
    "bVisualizeComponent",
    "ByteProperty",
    "Category",
    "ComponentTemplate",
    "Default",
    "Default__Actor",
    "DefaultGraphNode",
    "DefaultSceneRoot",
    "DefaultSceneRootNode",
    "DefaultValue",
    "Direction",
    "EdGraph",
    "EdGraphPin",
    "EdGraphPinType",
    "EdGraphSchema_K2",
    "EditedObject",
    "EEdGraphPinDirection",
    "EGPD_Output",
    "Engine",
    "EventGraph",
    "EventSignatureClass",
    "EventSignatureName",
    "FloatProperty",
    "FriendlyName",
    "Function",
    "FunctionGraphs",
    "GeneratedClass",
    "Guid",
    "IntProperty",
    "K2Node_FunctionEntry",
    "LastEditedDocuments",
    "MetaData",
    "ModuleRelativePath",
    "NameProperty",
    "NodeComment",
    "NodeGuid",
    "Nodes",
    "None",
    "Object",
    "ObjectProperty",
    "OverrideMaterials",
    "Package",
    "PackageMetaData",
    "ParentClass",
    "PinType",
    "ReceiveActorBeginOverlap",
    "ReceiveBeginPlay",
    "RootNodes",
    "SavedViewOffset",
    "SavedZoomAmount",
    "SceneComponent",
    "SceneThumbnailInfo",
    "Schema",
    "SCS_Node",
    "SignatureClass",
    "SignatureName",
    "SimpleConstructionScript",
    "StaticMeshComponent",
    "StrProperty",
    "StructProperty",
    "ThumbnailInfo",
    "UbergraphPages",
    "UserConstructionScript",
    "Vector2D",
];

/// Viterbi path over complete FName entries. In signed PCM, ASCII letters
/// are positive, while the three high length bytes and terminator are near
/// zero. The approximate ASCII prior is uniform over A–Z and a–z.
fn segment(x: &[f64]) -> Vec<Range<usize>> {
    let sigma2 = S8_NOISE.powi(2);
    let letters = (b'A'..=b'Z')
        .chain(b'a'..=b'z')
        .map(|c| f64::from(c) / 128.)
        .collect::<Vec<_>>();
    let mu = mean(&letters);
    let var =
        sigma2 + letters.iter().map(|&v| (v - mu).powi(2)).sum::<f64>() / letters.len() as f64;
    // Twice the negative log likelihood relative to an exact zero.
    let mut prefix = vec![0.; x.len() + 1];
    for (i, &v) in x.iter().enumerate() {
        prefix[i + 1] = prefix[i] + (v - mu).powi(2) / var + (var / sigma2).ln();
    }
    let mut costs = vec![f64::INFINITY; x.len() + 1];
    let mut prev = vec![0; x.len() + 1];
    costs[0] = 0.;
    for i in 0..x.len().saturating_sub(5) {
        if !costs[i].is_finite() {
            continue;
        }
        let zeros = x[i + 1..i + 4].iter().map(|v| v * v).sum::<f64>();
        for n in 1..=MAX_NAME.min(x.len() - i - 5) {
            let end = i + n + 5;
            let length = (n + 1) as f64 / 128.;
            let markers = (x[i] - length).powi(2) + zeros + x[end - 1].powi(2);
            let score = costs[i] + markers / sigma2 + prefix[end - 1] - prefix[i + 4]
                + 2. * (MAX_NAME as f64).ln();
            if score < costs[end] {
                costs[end] = score;
                prev[end] = i;
            }
        }
    }
    let mut end = x.len();
    let mut slots = Vec::new();
    while end > 0 && costs[end].is_finite() {
        let i = prev[end];
        slots.push(i + 4..end - 1);
        end = i;
    }
    slots.reverse();
    slots
}

fn word_values() -> Vec<Vec<f64>> {
    PUBLIC
        .iter()
        .map(|w| w.bytes().map(f64::from).collect())
        .collect()
}

// Maximize the number of ordered, length-exact matches, then the sum
// of correlations at that count. Unknown names may occur anywhere.
fn align(x: &[f64], slots: &[Range<usize>], words: &[Vec<f64>]) -> Vec<(usize, usize)> {
    let mut scores = vec![(0, 0.); words.len() + 1];
    let mut links = vec![vec![0u8; words.len()]; slots.len()];
    for (i, r) in slots.iter().enumerate() {
        let mut diagonal = scores[0];
        for (j, w) in words.iter().enumerate() {
            let above = scores[j + 1];
            let mut best = above;
            if scores[j] > best {
                best = scores[j];
                links[i][j] = 1;
            }
            if r.len() == w.len() {
                let choice = (diagonal.0 + 1, diagonal.1 + pearson_r(&x[r.clone()], w));
                if choice > best {
                    best = choice;
                    links[i][j] = 2;
                }
            }
            diagonal = above;
            scores[j + 1] = best;
        }
    }
    let (mut i, mut j) = (slots.len(), words.len());
    let mut pairs = Vec::new();
    while i > 0 && j > 0 {
        match links[i - 1][j - 1] {
            2 => {
                i -= 1;
                j -= 1;
                pairs.push((i, j));
            }
            1 => j -= 1,
            _ => i -= 1,
        }
    }
    pairs.reverse();
    pairs
}

#[derive(Serialize)]
pub struct NameEvidence {
    pub slots: usize,
    pub covered: usize,
    pub aligned: usize,
    pub mean_r: f64,
    pub median_r: f64,
    pub min_r: f64,
    pub over_half: usize,
    pub reversed_r: f64,
    pub shuffled_mean: f64,
    pub shuffled_max: f64,
    pub triple_correlations: [f64; 3],
    pub other_windows: usize,
    pub background_max: f64,
}

/// Compare waveforms only. None of the unlisted letters leave the verifier.
fn triple(x: &[f64], slots: &[Range<usize>]) -> ([f64; 3], usize, f64) {
    let [Some(a), Some(b), Some(d)] = [16, 17, 27].map(|i| slots.get(i).map(|r| &x[r.clone()]))
    else {
        return ([0.; 3], 0, 0.);
    };
    if (a.len(), b.len(), d.len()) != (20, 22, 31) {
        return ([0.; 3], 0, 0.);
    }
    let r = [
        pearson_r(a, &b[..20]),
        pearson_r(a, &d[9..29]),
        pearson_r(b, &d[9..]),
    ];
    let mut max = -1_f64;
    let mut n = 0;
    for (i, range) in slots.iter().enumerate() {
        if [16, 17, 27].contains(&i) {
            continue;
        }
        for u in x[range.clone()].windows(20) {
            max = max.max(pearson_r(a, u));
            n += 1;
        }
    }
    (r, n, max)
}

fn names(x: &[f64]) -> NameEvidence {
    let slots = segment(x);
    let mut words = word_values();
    let pairs = align(x, &slots, &words);
    let r: Vec<_> = pairs
        .iter()
        .map(|&(i, j)| pearson_r(&x[slots[i].clone()], &words[j]))
        .collect();
    let reversed: Vec<_> = x.iter().copied().rev().collect();
    let score = |y: &[f64], w: &[Vec<f64>]| {
        pairs
            .iter()
            .map(|&(i, j)| pearson_r(&y[slots[i].clone()], &w[j]))
            .sum::<f64>()
            / pairs.len().max(1) as f64
    };
    let reversed_r = score(&reversed, &words);
    let mut rng = Sampler(73671);
    let mut shuffled = Vec::new();
    for _ in 0..200 {
        for w in &mut words {
            rng.shuffle(w);
        }
        shuffled.push(score(x, &words));
    }
    let (triple_correlations, other_windows, background_max) = triple(x, &slots);
    NameEvidence {
        slots: slots.len(),
        covered: slots.iter().map(|s| s.len() + 5).sum(),
        aligned: pairs.len(),
        mean_r: mean(&r),
        median_r: median(&r),
        min_r: r.iter().copied().fold(1., f64::min),
        over_half: r.iter().filter(|&&v| v > 0.5).count(),
        reversed_r,
        shuffled_mean: mean(&shuffled),
        shuffled_max: shuffled.into_iter().fold(-1., f64::max),
        triple_correlations,
        other_windows,
        background_max,
    }
}

#[derive(Serialize)]
pub struct Report {
    pub names: NameEvidence,
    pub lags_64_68_72: [f64; 3],
    pub import_28_r: f64,
    pub consecutive_import_then_export: usize,
}

impl Report {
    pub fn passed(&self) -> bool {
        let n = &self.names;
        n.slots == 100
            && n.covered == NAMES.len()
            && n.aligned == PUBLIC.len()
            && n.min_r > 0.
            && n.mean_r > n.reversed_r.max(n.shuffled_max)
            && n.other_windows > 0
            && n.triple_correlations.iter().all(|&r| r > n.background_max)
            && self.lags_64_68_72[1] > self.lags_64_68_72[0].max(self.lags_64_68_72[2])
            && self.consecutive_import_then_export >= 4
    }
}

fn at(x: &[f64], lag: usize) -> f64 {
    pearson_r(&x[..WINDOW], &x[lag..lag + WINDOW])
}

fn runs(x: &[f64]) -> usize {
    // The earlier record experiment scans 560-byte windows, 75% overlap.
    // Track only the two consecutive runs needed for the structural claim.
    let (mut imports, mut longest, mut exports, mut score) = (0, 0, 0, 0);
    for window in x.windows(WINDOW + 120).step_by(WINDOW / 4) {
        let mut best = (0, 0.35);
        for lag in 8..=120 {
            let r = at(window, lag);
            if r > best.1 {
                best = (lag, r);
            }
        }
        imports = if best.0 == 28 { imports + 1 } else { 0 };
        longest = longest.max(imports);
        exports = if best.0 == 68 { exports + 1 } else { 0 };
        score = score.max(longest.min(exports));
    }
    score
}

pub fn verify(pcm: &[f32]) -> Result<Report> {
    const START: usize = 1500;
    const SPAN: usize = 40000;
    let clip = pcm
        .get(..START + SPAN)
        .ok_or(UfscError::InsufficientSamples {
            required: START + SPAN,
            actual: pcm.len(),
        })?;
    if clip.iter().any(|v| !v.is_finite()) {
        return Err(UfscError::InvalidFormat("non-finite PCM".into()));
    }
    let x: Vec<_> = clip.iter().copied().map(f64::from).collect();
    Ok(Report {
        names: names(&x[NAMES]),
        lags_64_68_72: STRIDES.map(|lag| at(&x[EXPORT..], lag)),
        import_28_r: at(&x[NAMES.end..], 28),
        consecutive_import_then_export: runs(&x[START..]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::sampling::calibrate;

    fn append(x: &mut Vec<f64>, word: &[u8]) {
        x.extend(
            ((word.len() + 1) as u32)
                .to_le_bytes()
                .into_iter()
                .chain(word.iter().copied())
                .chain([0])
                .map(|b| f64::from(b) / 128.),
        );
    }

    #[test]
    fn blind_slots_survive_noise_without_forcing_a_count() {
        let words = word_values();
        calibrate(|rng| {
            let mut x = Vec::new();
            let mut unknowns = 23;
            for word in PUBLIC {
                if unknowns > 0 && rng.index(3) == 0 {
                    let other: Vec<_> = (0..(4 + rng.index(20)))
                        .map(|_| b'a' + rng.index(26) as u8)
                        .collect();
                    append(&mut x, &other);
                    unknowns -= 1;
                }
                append(&mut x, word.as_bytes());
            }
            let count = PUBLIC.len() + 23 - unknowns;
            // Sum of 12 centered unit-width uniforms has unit variance.
            for v in &mut x {
                let noise: f64 = (0..12)
                    .map(|_| rng.index(256) as f64 / 256. - 127.5 / 256.)
                    .sum();
                *v += S8_NOISE * noise;
            }
            let test = |y: &[f64]| {
                let slots = segment(y);
                slots.len() == count && align(y, &slots, &words).len() == words.len()
            };
            let hit = test(&x);
            rng.shuffle(&mut x);
            (hit, test(&x))
        });
    }

    #[test]
    fn competing_export_strides() {
        for w in STRIDES {
            let mut rng = Sampler(w as u64);
            let table = |n: usize, r: &mut Sampler| {
                let record: Vec<_> = (0..n).map(|_| r.index(256) as f64).collect();
                record.repeat(40)
            };
            let mut x = table(28, &mut rng);
            x.extend(table(w, &mut rng));
            assert_eq!(runs(&x) >= 4, w == 68);
        }
    }

    #[test]
    fn unrelated_or_short_data_cannot_pass() -> Result<()> {
        assert!(verify(&[0.; 500]).is_err());
        assert!(!verify(&[0.; 41500])?.passed());
        assert!(PUBLIC
            .windows(2)
            .all(|w| w[0].to_ascii_lowercase() < w[1].to_ascii_lowercase()));
        Ok(())
    }
}
