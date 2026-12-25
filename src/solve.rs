use crate::cache::{self, Entry, Manifest};
use crate::cmd::{clear, write};
use crate::media::{self, Channel};
use crate::ui;
use indicatif::{HumanBytes, MultiProgress};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;
use ufsc::error::Result;
use ufsc::families::{clean, crimp, lock, poem};
use ufsc::{signal, AUDIO_RATE, LOCK_RATE};

const RECORDINGS: &[&str] = &["fend_10", "fend_5", "max_tend", "clean_0", "crimp", "lock"];

#[derive(Serialize)]
pub struct Step {
    pub module: &'static str,
    pub status: &'static str,
    pub metric: String,
    pub elapsed_ms: u128,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<PathBuf>,
    /// The pinned hash of each recording that was read.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub recordings: BTreeMap<String, String>,
    pub receipt: Value,
}

pub fn step(
    module: &'static str,
    start: Instant,
    passed: bool,
    metric: String,
    output: Option<PathBuf>,
    metrics: impl Serialize,
) -> Step {
    Step {
        module,
        status: if passed { "ok" } else { "failed" },
        elapsed_ms: start.elapsed().as_millis(),
        receipt: json!({"summary": metric, "metrics": metrics}),
        metric,
        output,
        recordings: BTreeMap::new(),
    }
}

pub fn hashes(entries: &[&Entry]) -> BTreeMap<String, String> {
    entries
        .iter()
        .map(|e| (e.id.clone(), e.sha256.clone()))
        .collect()
}

pub fn run(manifest: &Path, cache_dir: &Path, out: &Path, json: bool) -> Result<bool> {
    let start = Instant::now();
    let progress = ui::progress(json);
    let path = out.join("summary.json");
    let manifest = Manifest::load(manifest)?;
    let entries = RECORDINGS
        .iter()
        .map(|id| manifest.entry(id))
        .collect::<Result<Vec<_>>>()?;
    for old in ["summary.json", "poem.txt", "poem_max_tend.txt"] {
        clear(&out.join(old))?;
    }
    let files = cache::fetch_all(&entries, cache_dir, progress.as_ref())?;
    let bytes = files.iter().map(|f| f.bytes).sum();
    let cached = files.iter().filter(|f| f.cached).count();
    let fetch = step(
        "fetch",
        start,
        true,
        format!(
            "{} files verified | {} | {cached} cached",
            files.len(),
            HumanBytes(bytes)
        ),
        None,
        json!({"files": files.len(), "cached": cached, "total_bytes": bytes}),
    );

    let inputs = Inputs {
        paths: files
            .iter()
            .map(|f| (f.id.as_str(), f.path.as_path()))
            .collect(),
        out,
        progress: progress.as_ref(),
    };
    let jobs: &[fn(&Inputs) -> Result<Step>] = &[clean, crimp, lock];
    let (poems, others) = rayon::join(
        || read_poems(&inputs),
        || {
            jobs.par_iter()
                .map(|job| job(&inputs))
                .collect::<Result<Vec<_>>>()
        },
    );
    let (poem, fend, max) = poems?;
    let mut steps = vec![fetch, poem];
    steps.extend(others?);
    let elapsed_ms = start.elapsed().as_millis();
    let all_passed = steps.iter().all(|s| s.status == "ok");
    let sha256 = signal::sha256_hex(&fend.bytes);
    let summary = json!({
        "elapsed_ms": elapsed_ms,
        "all_passed": all_passed,
        "recordings": hashes(&entries),
        "poem_text": fend.text,
        "poem_sha256": sha256,
        "poem_fend5_matches_max_tend": fend.bytes == max.bytes,
        "steps": steps,
    });
    let text = serde_json::to_string_pretty(&summary)?;
    write(&path, &text)?;
    if json {
        println!("{text}");
    } else {
        ui::summary(&steps, elapsed_ms, &path);
        ui::poem(&fend.text);
    }
    Ok(all_passed)
}

pub struct Inputs<'a> {
    pub paths: HashMap<&'a str, &'a Path>,
    pub out: &'a Path,
    pub progress: Option<&'a MultiProgress>,
}

pub fn read_poem(
    target: &Path,
    ruler: Option<&Path>,
    channel: Channel,
    embedded: bool,
) -> Result<poem::Reading> {
    let (samples, reference) = rayon::join(
        || media::channel(target, channel, poem::WORK_RATE),
        || {
            ruler
                .map(|p| media::channel(p, Channel::Mono, poem::WORK_RATE))
                .transpose()
        },
    );
    poem::discover(&samples?, reference?.as_deref(), embedded)
}

fn read_poems(inputs: &Inputs) -> Result<(Step, poem::PoemDecode, poem::PoemDecode)> {
    let start = Instant::now();
    let _bar = ui::spinner(inputs.progress, "poem", "reading FEND 5 and MAX_TEND");
    let (a, b) = rayon::join(
        || {
            read_poem(
                inputs.paths["fend_5"],
                Some(inputs.paths["fend_10"]),
                Channel::Mono,
                false,
            )
        },
        || read_poem(inputs.paths["max_tend"], None, Channel::Mono, true),
    );
    let (fend, max) = (a?, b?);
    let path = inputs.out.join("poem.txt");
    write(&path, &fend.poem.bytes)?;
    write(&inputs.out.join("poem_max_tend.txt"), &max.poem.bytes)?;
    let matched = fend.poem.bytes == max.poem.bytes;
    let comparison = if matched {
        "FEND5==MAX_TEND"
    } else {
        "FEND5!=MAX_TEND"
    };
    let sha256 = signal::sha256_hex(&fend.poem.bytes);
    let metric = format!(
        "{}ms/{}Hz | stride {} | offset {} | shift {:+} | {} lines | {} B | {comparison}",
        fend.ruler.period_ms,
        fend.ruler.tick_rate_hz,
        fend.stride.filler_stride,
        fend.first_char_index,
        fend.poem.utf8_offset,
        fend.poem.line_count,
        fend.poem.bytes.len()
    );
    let passed = poem::passed(&fend.poem, &max.poem);
    let result = step(
        "poem",
        start,
        passed,
        metric,
        Some(path),
        json!({
            "ruler": fend.ruler,
            "max_tend_ruler": max.ruler,
            "fend5_stride": fend.stride,
            "max_tend_stride": max.stride,
            "first_char_index_fend5": fend.first_char_index,
            "first_char_index_max_tend": max.first_char_index,
            "dc_shift_bytes": fend.dc_shift_bytes,
            "utf8_offset": fend.poem.utf8_offset,
            "utf8_valid_packets": fend.poem.utf8_packets_valid,
            "utf8_total_packets": fend.poem.utf8_packets_total,
            "lines": fend.poem.line_count,
            "bytes": fend.poem.bytes.len(),
            "letters": fend.poem.letter_count,
            "sha256": sha256,
            "max_tend_sha256": signal::sha256_hex(&max.poem.bytes),
            "fend5_matches_max_tend": matched,
            "held_z_score": fend.poem.rotation_stats.held_z_score,
            "layout_note": "The stride comes from the first half of the lines. held_z_score covers only the lines after them.",
            "reading_note": "Where a position has several candidates, the reader prefers letters. Matching copies can't rule out an error made on both. Odd characters are left as read.",
        }),
    );
    Ok((result, fend.poem, max.poem))
}

fn clean(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(inputs.progress, "clean", "finding byte clocks");
    let pcm = media::stereo(inputs.paths["clean_0"], AUDIO_RATE)?;
    let data = clean::discover(&pcm.left, &pcm.right, AUDIO_RATE)?;
    let (l, r) = (&data.left, &data.right);
    let metric = format!(
        "R {}Hz | {} B / {} B | {} | L {}Hz | {} B | {}",
        r.clock_hz, r.unit_len, r.cycle_len, r.unit_text, l.clock_hz, l.loop_len, l.winner.name
    );
    Ok(step("clean", start, data.passed(), metric, None, data))
}

fn crimp(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(inputs.progress, "crimp", "measuring pulse spacing");
    let pcm = media::channel(inputs.paths["crimp"], Channel::Right, AUDIO_RATE)?;
    let data = crimp::discover(&pcm, AUDIO_RATE)?;
    let metric = format!(
        "{:.1}ms every {:.1}ms | period {} | {} levels | {} | r={:.3}, best rotation {:.3}",
        data.median_pulse_ms,
        data.median_spacing_ms,
        data.period,
        data.num_levels,
        data.period_text,
        data.held_out_r,
        data.best_rotation_r
    );
    Ok(step("crimp", start, data.passed(), metric, None, data))
}

fn lock(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(inputs.progress, "lock", "comparing channel periodicity");
    let pcm = media::lock_audio(inputs.paths["lock"])?;
    let data = lock::discover(&pcm.left, &pcm.right, LOCK_RATE, &lock::TABLES)?;
    let passed =
        data.spacings.len() == lock::TABLES.len() && data.spacings.iter().all(|s| s.matches);
    let spacings: Vec<_> = data
        .spacings
        .iter()
        .map(|s| format!("{} {}/{}", s.name, s.found_samples, s.reference_samples))
        .collect();
    let metric = format!(
        "{} regions | {} windows | {}",
        data.regions.len(),
        data.windows_scanned,
        spacings.join(" | ")
    );
    Ok(step("lock", start, passed, metric, None, data))
}
