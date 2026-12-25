use super::{clear, write};
use crate::cache::{self, Entry, Manifest};
use crate::media::{self, Channel};
use crate::solve::{hashes, step, Inputs, Step};
use crate::ui;
use clap::ValueEnum;
use rayon::prelude::*;
use serde_json::json;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;
use ufsc::error::{Result, UfscError};
use ufsc::{
    families::{
        azo_neo, clean, crimp, diff, dual,
        grid_messages::{self, Picture},
        harvest_art, harvest_layout, lock, malform_freebird, node_layout, s15_fire, upright,
    },
    AUDIO_RATE, LOCK_RATE,
};

#[derive(Clone, Copy, PartialEq, ValueEnum)]
pub enum Family {
    /// Find the strip of tiny shapes in HARVEST and compare drawing styles. Doesn't read it.
    HarvestArt,
    /// Verify HARVEST's held duplicate columns (x % 15 == 8) and inverted-mirror last row (row 699).
    HarvestLayout,
    /// Confirm NODE's 699x299 raster width across both halves and all three RGB channels.
    NodeLayout,
    /// Fit DELOCK's picture into UPRIGHT as a repeating tile.
    Upright,
    /// Find an Unreal package in a 2015 clip, without saying which one.
    S15Fire,
    /// Read the sentence held as steady levels and looped fast in DUAL.
    Dual,
    /// Read the words hidden in the PORT, RUN and NODE pictures.
    GridMessages,
    /// Read the books stored as one color per byte in AZO and NEO.
    AzoNeo,
    /// Read the Gettysburg Address stored as BT.601 frame colors in YT3/DIFF.
    Diff,
    /// Read CLEAN 0's right-channel status loop and left-channel CP437 character table.
    Clean,
    /// Read the repeating word LIST in CRIMP's right-channel pulses.
    Crimp,
    /// Verify the repeating binary table spacings in LOCK's left channel against the right.
    LockTables,
    /// Verify three-way carrier closure across MAX_TEND MALFORM, FOND 0 R and FEND 5 plus the 9 unmasked opening bursts.
    MalformFreebird,
    /// Run every family above.
    AllPublic,
}

type Solver = fn(&Inputs) -> Result<Step>;

impl Family {
    /// Receipt name, and the `used_by` tag after its `verify:` prefix.
    fn name(self) -> &'static str {
        match self {
            Self::HarvestArt => "harvest-art",
            Self::HarvestLayout => "harvest-layout",
            Self::NodeLayout => "node-layout",
            Self::Dual => "dual",
            Self::GridMessages => "grid-messages",
            Self::AzoNeo => "azo-neo",
            Self::Diff => "diff",
            Self::Clean => "clean",
            Self::Crimp => "crimp",
            Self::LockTables => "lock-tables",
            Self::MalformFreebird => "malform-freebird",
            Self::AllPublic => "all-public",
            Self::Upright => "upright",
            Self::S15Fire => "s15-fire",
        }
    }

    fn solver(self) -> Option<Solver> {
        match self {
            Self::HarvestArt => Some(harvest),
            Self::HarvestLayout => Some(read_harvest_layout),
            Self::NodeLayout => Some(read_node_layout),
            Self::Dual => Some(read_dual),
            Self::GridMessages => Some(grid_messages),
            Self::AzoNeo => Some(azo_neo),
            Self::Diff => Some(read_diff),
            Self::Clean => Some(read_clean),
            Self::Crimp => Some(read_crimp),
            Self::LockTables => Some(read_lock_tables),
            Self::MalformFreebird => Some(read_malform_freebird),
            Self::AllPublic => None,
            Self::Upright => Some(upright),
            Self::S15Fire => Some(s15_fire),
        }
    }
}

#[derive(clap::Args)]
pub struct Options {
    #[arg(value_enum)]
    pub family: Family,
    #[arg(long, default_value = "out/verify")]
    pub out_dir: PathBuf,
    /// Print JSON instead of the text view.
    #[arg(long)]
    pub json: bool,
}

pub fn run(options: &Options, manifest: &Path, cache_dir: &Path) -> Result<bool> {
    let start = Instant::now();
    let manifest = Manifest::load(manifest)?;
    let families: Vec<Family> = if options.family == Family::AllPublic {
        Family::value_variants().to_vec()
    } else {
        vec![options.family]
    };
    let receipt = |family: Family| options.out_dir.join(format!("{}.json", family.name()));
    for &family in &families {
        clear(&receipt(family))?;
        clear(&receipt(family).with_extension("txt"))?;
    }
    let jobs: Vec<(Family, Solver)> = families
        .into_iter()
        .filter_map(|family| Some((family, family.solver()?)))
        .collect();
    let progress = ui::progress(options.json);
    // One broken recording shouldn't hide the results of the others.
    let steps: Vec<Step> = jobs
        .par_iter()
        .map(|&(family, solver)| {
            let began = Instant::now();
            let result = solve(
                family.name(),
                solver,
                &manifest,
                cache_dir,
                options,
                progress.as_ref(),
            )
            .unwrap_or_else(|err| step(family.name(), began, false, safe_error(&err), None, ()));
            write(&receipt(family), serde_json::to_string_pretty(&result)?)?;
            Ok(result)
        })
        .collect::<Result<Vec<_>>>()?;
    if options.json {
        println!("{}", serde_json::to_string_pretty(&steps)?);
    } else {
        ui::summary(&steps, start.elapsed().as_millis(), &options.out_dir);
    }
    Ok(!steps.is_empty() && steps.iter().all(|s| s.status == "ok"))
}

/// Drops directory prefixes from error text before saving a shared receipt.
fn safe_error(err: &UfscError) -> String {
    match err {
        UfscError::Io { path, source } => format!("{}: {source}", file_label(path)),
        UfscError::MediaDecode { path, detail } => format!("{}: {detail}", file_label(path)),
        other => other.to_string(),
    }
}

fn file_label(path: &Path) -> String {
    path.file_name()
        .map_or_else(|| "file".to_owned(), |n| n.to_string_lossy().into_owned())
}

fn solve(
    name: &str,
    solver: Solver,
    manifest: &Manifest,
    cache_dir: &Path,
    options: &Options,
    progress: Option<&indicatif::MultiProgress>,
) -> Result<Step> {
    let tag = format!("verify:{name}");
    let entries: Vec<&Entry> = manifest
        .entries
        .iter()
        .filter(|e| e.used_by.contains(&tag))
        .collect();
    if entries.is_empty() {
        return Err(UfscError::InvalidFormat(format!(
            "no recordings for {name}"
        )));
    }
    let files = cache::fetch_all(&entries, cache_dir, progress)?;
    let inputs = Inputs {
        paths: files
            .iter()
            .map(|f| (f.id.as_str(), f.path.as_path()))
            .collect(),
        out: &options.out_dir,
        progress,
    };
    let mut result = solver(&inputs)?;
    result.recordings = hashes(&entries);
    Ok(result)
}

fn read_harvest_layout(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(
        inputs.progress,
        "harvest-layout",
        "checking held columns and mirrored last row",
    );
    let placed = media::placed_colors(inputs.paths["harvest"], 15.0)?;
    let data = harvest_layout::decode(&placed)?;
    let metric = format!(
        "{}x{} (leftover {}) | held phase {} step {:.2} vs {:.2}..{:.2} | mirror {}/{} (shift {}, row {}, unswapped {}, unreversed {})",
        data.width,
        data.rows,
        data.cells_left_over,
        data.held.phase,
        data.held.step,
        data.held.other_steps.0,
        data.held.other_steps.1,
        data.mirrored.matching,
        data.mirrored.compared,
        data.mirrored.best_wrong_shift,
        data.mirrored.best_other_row,
        data.mirrored.not_swapped,
        data.mirrored.not_reversed,
    );
    let passed = data.passed();
    Ok(step("harvest-layout", start, passed, metric, None, data))
}

fn read_node_layout(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(
        inputs.progress,
        "node-layout",
        "checking 699x299 raster width across halves and channels",
    );
    let frames = media::colors(inputs.paths["node"])?;
    let data = node_layout::decode(&frames)?;
    let agreeing = data.votes.iter().filter(|v| v.width == data.width).count();
    let metric = format!(
        "{}x{} (leftover {}, raw repeats width {}) | votes {}/{} | turned controls {}/{}",
        data.width,
        data.rows,
        data.cells_left_over,
        data.width_with_repeats,
        agreeing,
        data.votes.len(),
        data.turned_on_same_width,
        data.turned,
    );
    let passed = data.passed();
    Ok(step("node-layout", start, passed, metric, None, data))
}

fn harvest(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(inputs.progress, "harvest", "folding frames into a picture");
    let data = harvest_art::decode(&media::steady_colors(inputs.paths["harvest"])?)?;
    let path = inputs.out.join("harvest-art.txt");
    write(&path, &data.drawing)?;
    let (band, fits) = (&data.band, data.fits);
    let gap = data.gap.map_or("no gap".to_owned(), |g| {
        format!("blank x {}..{}", g.left, g.right)
    });
    let metric = format!(
        "{}x{} | strip x {}..{} y {}..{} | {gap} | outline {:.3}, 8-way {:.3}, solid {:.3} | shuffled {:.3}, wrong width {:.3} | drawing style only, not read",
        data.width,
        data.height,
        band.left,
        band.right,
        band.top,
        band.bottom,
        fits.outline_4,
        fits.outline_8,
        fits.solid,
        data.best_shuffled_fit,
        data.wrong_width_fit
    );
    Ok(step(
        "harvest-art",
        start,
        data.passed(),
        metric,
        Some(path),
        data,
    ))
}

fn upright(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(inputs.progress, "upright", "lining up frames");
    // CRIMP and MAX_TEND are the only other recordings here that draw a
    // picture on screen.
    let names = ["upright", "delock", "crimp", "max_tend"];
    let frames = names
        .par_iter()
        .map(|id| media::gray_frames(inputs.paths[id]))
        .collect::<Result<Vec<_>>>()?;
    let videos: Vec<_> = names
        .iter()
        .zip(&frames)
        .map(|(name, f)| upright::Video {
            name,
            pixels: &f.pixels,
            size: f.size,
        })
        .collect();
    let data = upright::solve(&videos[0], &videos[1], &videos[2..])?;
    let metric = format!(
        "repeat {}x{} px | scale {:.2} | r={:.3} | turned {:.3} | moved bars {:.3} | rivals {:.3}",
        data.repeat_x.lag,
        data.repeat_y.lag,
        data.scale,
        data.fit.r,
        data.best_turned_r,
        data.best_moved_bars_r,
        data.best_rival_r()
    );
    Ok(step("upright", start, data.passed(), metric, None, data))
}

fn s15_fire(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(inputs.progress, "s15-fire", "looking for a name table");
    let pcm = media::stereo(inputs.paths["s15_140775"], AUDIO_RATE)?;
    let data = s15_fire::solve(&pcm.left, &pcm.right, AUDIO_RATE)?;
    let path = inputs.out.join("s15-fire.txt");
    let names: String = data
        .names
        .iter()
        .map(|n| format!("{:3} {}\n", n.length, n.nearest_text))
        .collect();
    write(&path, names)?;
    let passed = data.passed();
    let metric = format!(
        "{} | {:.1} Hz {} {} | {} B | {} names | length r={:.3}",
        if passed {
            "an Unreal package"
        } else {
            "no clear package"
        },
        data.table.clock_hz,
        data.table.format,
        data.table.layout,
        data.bytes_heard,
        data.table.names,
        data.table.prefix_r
    );
    Ok(step("s15-fire", start, passed, metric, Some(path), data))
}

fn read_dual(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(inputs.progress, "dual", "reading held levels and the loop");
    let pcm = media::channel(inputs.paths["dual_5"], Channel::Mono, dual::RATE)?;
    let data = dual::decode(&pcm, dual::RANDOM_LISTS)?;
    // The checks can't tell the letters from a reading that needs another silence.
    let equal = data.equal_fits.first().map_or(String::new(), |e| {
        format!(
            " | {} fits equally if silence is {}",
            e.text, e.silence_needed
        )
    });
    let (rival, rival_r_squared) = data.best_rival();
    let metric = format!(
        "{} | {} held letters, {} different | assumes silence is 128 and gaps ({:.1}) are spaces{equal} | {:.2} loops of {} | loop r2={:.4}, best rival ({rival}) {rival_r_squared:.4}",
        data.decoded_text,
        data.held_letters,
        data.different_letters,
        data.gap_code,
        data.loops_measured,
        data.characters_per_loop,
        data.r_squared
    );
    Ok(step("dual", start, data.holds(), metric, None, data))
}

// The rule comes from RUN alone. PORT and NODE are read with it unchanged.
fn grid_messages(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(
        inputs.progress,
        "grid-messages",
        "reading one cell per frame",
    );
    let frames = ["run", "port", "node"]
        .par_iter()
        .map(|id| media::colors(inputs.paths[id]))
        .collect::<Result<Vec<_>>>()?;
    let learned = grid_messages::learn(&frames[0])?;
    let pictures = frames
        .par_iter()
        .map(|f| grid_messages::read(f, &learned.rule))
        .collect::<Result<Vec<_>>>()?;
    let passed = learned.printable_share > learned.rival_printable_share
        && pictures.iter().all(Picture::passed);
    let describe = |name: &str, picture: &Picture| {
        let texts: Vec<_> = picture
            .messages
            .iter()
            .map(|m| format!("{:?}@{}", m.text, m.start_cell))
            .collect();
        format!(
            "{name} {}x{} {}",
            picture.width,
            picture.rows,
            texts.join(" ")
        )
    };
    let metric = format!(
        "{} | {} | {}",
        describe("RUN", &pictures[0]),
        describe("PORT", &pictures[1]),
        describe("NODE", &pictures[2])
    );
    Ok(step(
        "grid-messages",
        start,
        passed,
        metric,
        None,
        json!({
            "rule_from": "RUN",
            "rule_note": "RUN trains the rule, so only PORT and NODE test it. They are read with it unchanged. One repeated frame in six is assumed. NODE's two four-letter words would be weak evidence without RUN's rule.",
            "learned": learned,
            "run": pictures[0],
            "port": pictures[1],
            "node": pictures[2],
        }),
    ))
}

fn azo_neo(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(inputs.progress, "azo-neo", "reading colors as bytes");
    let entries: Vec<(&str, &Path)> = inputs.paths.iter().map(|(&id, &p)| (id, p)).collect();
    let decoded: Vec<(&str, azo_neo::Book)> = entries
        .par_iter()
        .map(|&(id, path)| Ok((id, azo_neo::decode(&media::colors(path)?)?)))
        .collect::<Result<_>>()?;
    let books: BTreeMap<&str, azo_neo::Book> = decoded.into_iter().collect();
    let passed = books.values().all(azo_neo::Book::passed);
    let metric = books
        .iter()
        .map(|(id, b)| {
            let title = b.title.as_deref().unwrap_or("no title");
            format!("{id} {title} {} B", b.bytes)
        })
        .collect::<Vec<_>>()
        .join(" | ");
    let metrics = json!({
        "books": books,
        "text_note": "The text isn't kept, because one of the books is under copyright.",
        "limits": "Titles and authors come from each stream's own header. The video alone can't show agreement with a published edition. The check expects CR LF line ends and a header and closing line that name the title, so a wrong printable letter in the body would pass. NEO has no padded frames, so it has no wrong-frame control. Its header says UTF-8 but its bytes aren't valid UTF-8, and they fit Windows-1252.",
    });
    Ok(step("azo-neo", start, passed, metric, None, metrics))
}

fn read_diff(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(inputs.progress, "diff", "decoding BT.601 frame colors");
    let frames = media::colors_bt601(inputs.paths["diff"])?;
    let data = diff::decode(&frames)?;
    let metric = format!(
        "{}/{} frames | printable {:.1}% (swapped {:.1}%, shuffled {:.1}%) | anchors {}/{}",
        data.kept_frames,
        data.total_frames,
        100.0 * data.printable_share,
        100.0 * data.swapped_order_printable_share,
        100.0 * data.shuffled_printable_share,
        data.anchor_hits,
        data.anchor_total,
    );
    let passed = data.passed();
    Ok(step("diff", start, passed, metric, None, data))
}

fn read_clean(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(
        inputs.progress,
        "clean",
        "reading status loop and CP437 table",
    );
    let pcm = media::stereo(inputs.paths["clean_0"], AUDIO_RATE)?;
    let data = clean::discover(&pcm.left, &pcm.right, AUDIO_RATE)?;
    let (l, r) = (&data.left, &data.right);
    let metric = format!(
        "R {}Hz | {} B / {} B | {} | L {}Hz | {} B | {}",
        r.clock_hz, r.unit_len, r.cycle_len, r.unit_text, l.clock_hz, l.loop_len, l.winner.name
    );
    Ok(step("clean", start, data.passed(), metric, None, data))
}

fn read_crimp(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(inputs.progress, "crimp", "measuring right-channel pulses");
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

fn read_lock_tables(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(
        inputs.progress,
        "lock-tables",
        "measuring binary table spacings",
    );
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
    Ok(step("lock-tables", start, passed, metric, None, data))
}

fn read_malform_freebird(inputs: &Inputs) -> Result<Step> {
    let start = Instant::now();
    let _bar = ui::spinner(
        inputs.progress,
        "malform-freebird",
        "checking three-way cancellation and opening bursts",
    );
    let rate = malform_freebird::RATE;
    let (malform, (fond, fend5)) = rayon::join(
        || media::mono(inputs.paths["max_tend"], rate),
        || {
            rayon::join(
                || media::stereo(inputs.paths["fond_0"], rate),
                || media::mono(inputs.paths["fend_5"], rate),
            )
        },
    );
    let (malform, fond, fend5) = (malform?, fond?, fend5?);
    let data = malform_freebird::analyze(&malform, &fond.left, &fond.right, &fend5, rate)?;
    let min_snr = data
        .bursts_0_to_22s
        .iter()
        .map(|b| b.peak_snr_db)
        .fold(f64::INFINITY, f64::min);
    let metric = format!(
        "r={:.4} ({:.1} dB vs FOND L {:.3}) | closure {} smp | {} bursts 0..22s (min {:.1} dB, late {})",
        data.malform_vs_fond_r.pearson_r,
        data.malform_vs_fond_r.cancellation_db,
        data.malform_vs_fond_l_control.pearson_r,
        data.three_way_closure_samples,
        data.bursts_0_to_22s.len(),
        if min_snr.is_finite() { min_snr } else { 0.0 },
        data.late_window_bursts_25_to_85s,
    );
    let passed = data.passed();
    Ok(step("malform-freebird", start, passed, metric, None, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_family_but_the_group_has_a_solver_and_recordings() -> Result<()> {
        let manifest = Manifest::load(Path::new("manifests/archive.json"))?;
        for family in Family::value_variants() {
            let tag = format!("verify:{}", family.name());
            let tagged = manifest.entries.iter().any(|e| e.used_by.contains(&tag));
            let single = *family != Family::AllPublic;
            assert_eq!(family.solver().is_some(), single, "{tag}");
            assert_eq!(tagged, single, "{tag}");
        }
        Ok(())
    }
}
