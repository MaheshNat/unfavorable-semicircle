mod cache;
mod cmd;
mod media;
mod solve;
mod ui;

use cache::Manifest;
use clap::{Parser, Subcommand, ValueEnum};
use cmd::{
    families::{self, Family},
    findings, render, verify,
};
use media::Channel;
use serde::Serialize;
use serde_json::json;
use std::path::PathBuf;
use std::process::ExitCode;
use ufsc::{
    error::{Result, UfscError},
    families::{clean, crimp, lock},
    signal, AUDIO_RATE,
};

#[derive(Parser)]
#[command(about, version)]
struct Cli {
    /// Store recordings here instead of the user cache.
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    #[arg(long, default_value = "manifests/archive.json")]
    manifest: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum PoemSource {
    Fend5,
    MaxTend,
    FondRight,
}

#[derive(Clone, Copy, ValueEnum)]
enum VerifyTarget {
    /// Check how the tiny lettering in HARVEST is drawn. Doesn't read it.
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
    /// Run every self-contained public family above.
    AllPublic,
    /// Compare BRINE with a user-supplied Qt5WebKit.dll (Qt 5.5.0 x64).
    BrineQtwebkit,
    /// Compare BRINE with a user-supplied CEF 3.2272.2029 libcef.dll.
    BrineCef,
    /// Compare LOCUS 2, 14 and 6 with user-supplied CNC3.exe and cnc3game.dat.
    LocusCnc3,
    /// Compare LOCUS with a user-supplied Epic June 2016 libcef.dll.
    LocusLibcef,
    /// Check GOLDEN's audio against the public Windows EVTX allowlist (zero PII printed).
    GoldenEvtx,
    /// Verify GOLDEN's Windows 10 build 10.0.10586.0 digits, ETW provider GUID ranks, and EVTX record-length adjacency (zero PII).
    #[value(name = "golden-10586")]
    Golden10586,
    /// Compare LOYAL with a user-supplied preview of Fairy Tail Theme.
    LoyalDuet,
    /// Compare LOCK's left channel with user-supplied Unity 4.6.5f1 and Doom 3 1.3.1 binaries.
    LockLeft,
    /// Compare BROAD with a user-supplied Microsoft Silverlight 5.1.20513.0 agcore.dll.
    BroadSilverlight,
    /// Compare BRILL LONG's right channel with a user-supplied Oracle x64 jfxwebkit.dll.
    BrillJavafx,
    /// Verify RAPID's +55-byte left-bar row step and 444 B mod-3 RGB channel phase lock.
    #[value(name = "rapid-step55")]
    RapidStep55,
    /// Verify BRING's BT.601 studio-range gamut (vs BT.709) and 73.502-frame fine harmonic period.
    BringPeriod,
    /// Verify YT1/S15 clip 73671's zero-vocabulary 100-slot UE4 FName table, 77 public symbols, anonymous triple, and 28/68-byte import/export strides (zero PII).
    #[value(name = "s15-73671")]
    S1573671,
    /// Verify SLIM's offset-2 R-cut triangle stream (327:1), lag-5,850 51.77-deg proper rotation, and large triangle sides.
    SlimStream,
    /// Verify YT1/S15 clip 56849's headerless 4-bit VOX/Yamaha ADPCM spectral match against matched AAC-96k controls.
    #[value(name = "s15-56849-vox")]
    S1556849Vox,
    /// Verify HULL's 1,829.733 Hz clock and zero-vocabulary convex FISTA recovery of 41 UE4 FStrings (offsets & lengths only, zero PII).
    #[value(name = "hull-ue4")]
    HullUe4,
    /// Verify SN/BROTHER's 1,981 white-bar green labels (z=9.93) and cube+silver vs Win-16 palette feasibility across 56 WebMs.
    SnBrotherGreen,
    /// Verify FOND's 6-frame face grouping and depth-6 Blender DualCon octree order (0.9300 vs Morton 0.6536, winding z=24.84) across all 8 raw IA MP4s.
    FondDualcon,
    /// Verify LOCUS 0-15's 12,578,400-frame depth-7 Blender DualCon order (99.989%) and 8-block Mirror (X,Y,Z) sign/2<->5 corner parity.
    LocusMirror,
    /// Verify BREADTH's 17/15 clock, 3 nested 22.5-deg Screw blocks, and BREADTH 0's 37,189-frame hue-layer excess across 4 MP4s.
    BreadthScrew,
    /// Verify MOTH 0-14's 42.56-deg BT.601 tilt and closed-form O(1) Blender 2.78c Grid->Subdivide->Split->Subdivide x3 face order (14/14 unseen wins).
    MothGrid,
    /// Verify HOLDOUT's 5,495 1-second noise clips cluster blindly into 34 symbols and decode the extended poem ("bureaucracy belated", "at a cost").
    Holdout,
}

#[derive(Subcommand)]
enum Command {
    /// Decode the core recordings and compare the two copies of the poem, or read one recording with --source.
    Poem {
        /// Decode a single poem recording instead of the full core suite.
        #[arg(long, value_enum)]
        source: Option<PoemSource>,
        /// Use a separate calibration recording (with --source).
        #[arg(long)]
        ruler: Option<PathBuf>,
        /// Read a local file instead of the archived copy (with --source).
        #[arg(long)]
        target: Option<PathBuf>,
        /// Output directory for poem.txt, poem_max_tend.txt and summary.json.
        #[arg(long, default_value = "out")]
        out_dir: PathBuf,
        /// Print JSON instead of the text view.
        #[arg(long)]
        json: bool,
    },
    /// Render visual (PNG, 3D PLY + orthographic projection) and audio (WAV) proofs into out/render/.
    Render(render::Options),
    /// Inspect cached recordings, estimate download sizes, or pre-fetch families.
    Cache {
        #[command(subcommand)]
        command: Option<CacheCommand>,
        /// Filter to one family or tag (e.g. poem, dual, verify:dual).
        #[arg(long, global = true)]
        family: Option<String>,
        /// Print JSON instead of the text view.
        #[arg(long, global = true)]
        json: bool,
    },
    /// Read the status loop and character table.
    Clean {
        #[arg(long)]
        input: Option<PathBuf>,
    },
    /// Read the message in the right channel.
    Crimp {
        #[arg(long)]
        input: Option<PathBuf>,
    },
    /// Run a family decoder or external-reference verifier and write its receipt.
    Verify {
        #[arg(value_enum)]
        target: VerifyTarget,
        /// Publisher file to compare against (for external-reference targets).
        #[arg(long = "ref")]
        references: Vec<PathBuf>,
        /// Another build to score as a decoy.
        #[arg(long = "rival")]
        rivals: Vec<PathBuf>,
        /// Local recording to use for the id before the equals sign.
        #[arg(long, value_name = "ID=PATH")]
        input: Vec<String>,
        #[arg(long, default_value = "manifests/references.json")]
        reference_manifest: PathBuf,
        #[arg(long, default_value = "out/verify")]
        out_dir: PathBuf,
        /// Print JSON instead of the text view.
        #[arg(long)]
        json: bool,
    },
    /// Check the known table intervals in the left channel, with the right as a control.
    Lock {
        #[arg(long)]
        input: Option<PathBuf>,
    },
    /// Check the findings schema, cross-references and privacy rules.
    Findings {
        #[arg(long, default_value = "findings")]
        findings_dir: PathBuf,
        /// Print JSON instead of the text view.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum CacheCommand {
    /// Report cached vs missing file sizes and estimated download time before downloading.
    Status,
    /// Download missing recordings in parallel (4-way resumable .part + SHA-256 verified).
    Fetch,
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

fn print_json(value: &impl Serialize) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

fn run(cli: Cli) -> Result<ExitCode> {
    let dir = cli.cache_dir.unwrap_or_else(cache::default_dir);
    let input = |path: Option<PathBuf>, id: &str| -> Result<PathBuf> {
        if let Some(path) = path {
            return Ok(path);
        }
        let manifest = Manifest::load(&cli.manifest)?;
        Ok(cache::fetch(manifest.entry(id)?, &dir, None)?.path)
    };
    match cli.command {
        Command::Poem {
            source,
            ruler,
            target,
            out_dir,
            json,
        } => {
            if source.is_none() && target.is_none() && ruler.is_none() {
                if !solve::run(&cli.manifest, &dir, &out_dir, json)? {
                    return Ok(ExitCode::FAILURE);
                }
            } else {
                let source = source.unwrap_or(PoemSource::Fend5);
                let (id, channel, embedded) = match source {
                    PoemSource::Fend5 => ("fend_5", Channel::Mono, false),
                    PoemSource::MaxTend => ("max_tend", Channel::Mono, true),
                    PoemSource::FondRight => ("fond_0", Channel::Right, true),
                };
                let need_ruler = !embedded && ruler.is_none();
                let (target, ruler) = if target.is_none() || need_ruler {
                    let manifest = Manifest::load(&cli.manifest)?;
                    let mut entries = Vec::new();
                    if target.is_none() {
                        entries.push(manifest.entry(id)?);
                    }
                    if need_ruler {
                        entries.push(manifest.entry("fend_10")?);
                    }
                    let mut fetched = cache::fetch_all(&entries, &dir, None)?.into_iter();
                    let target = match target {
                        Some(path) => path,
                        None => {
                            fetched
                                .next()
                                .ok_or_else(|| UfscError::InvalidFormat(format!("missing {id}")))?
                                .path
                        }
                    };
                    let ruler = if need_ruler {
                        Some(
                            fetched
                                .next()
                                .ok_or_else(|| UfscError::InvalidFormat("missing fend_10".into()))?
                                .path,
                        )
                    } else {
                        ruler
                    };
                    (target, ruler)
                } else {
                    let target =
                        target.ok_or_else(|| UfscError::InvalidFormat("missing target".into()))?;
                    (target, ruler)
                };
                let data = solve::read_poem(&target, ruler.as_deref(), channel, embedded)?;
                if json {
                    let mut result = serde_json::to_value(&data)?;
                    result["sha256"] = signal::sha256_hex(&data.poem.bytes).into();
                    print_json(&result)?;
                } else {
                    println!("{}", data.poem.text);
                }
            }
        }
        Command::Render(options) => {
            render::run(&options, &cli.manifest, &dir)?;
        }
        Command::Cache {
            command,
            family,
            json,
        } => {
            let manifest = Manifest::load(&cli.manifest)?;
            match command {
                None | Some(CacheCommand::Status) => {
                    let report = cache::status(&manifest, &dir, family.as_deref())?;
                    if json {
                        print_json(&report)?;
                    } else {
                        cache::print_status(&report);
                    }
                }
                Some(CacheCommand::Fetch) => {
                    let entries = cache::filter_entries(&manifest, family.as_deref());
                    if entries.is_empty() {
                        return Err(UfscError::InvalidFormat("no recordings matched".into()));
                    }
                    for file in cache::fetch_all(&entries, &dir, ui::progress(false).as_ref())? {
                        println!("{} | {}", file.id, file.path.display());
                    }
                }
            }
        }
        Command::Clean { input: path } => {
            let pcm = media::stereo(&input(path, "clean_0")?, AUDIO_RATE)?;
            let (left, right) = rayon::join(
                || clean::decode_left(&pcm.left),
                || clean::decode_right(&pcm.right),
            );
            print_json(&json!({"left_cp437": left?, "right_status": right?}))?;
        }
        Command::Crimp { input: path } => {
            let pcm = media::channel(&input(path, "crimp")?, Channel::Right, AUDIO_RATE)?;
            print_json(&crimp::discover(&pcm, AUDIO_RATE)?)?;
        }
        Command::Verify {
            target,
            references,
            rivals,
            input,
            reference_manifest,
            out_dir,
            json,
        } => {
            let dispatch = match target {
                VerifyTarget::HarvestArt => Ok(Family::HarvestArt),
                VerifyTarget::HarvestLayout => Ok(Family::HarvestLayout),
                VerifyTarget::NodeLayout => Ok(Family::NodeLayout),
                VerifyTarget::Upright => Ok(Family::Upright),
                VerifyTarget::S15Fire => Ok(Family::S15Fire),
                VerifyTarget::Dual => Ok(Family::Dual),
                VerifyTarget::GridMessages => Ok(Family::GridMessages),
                VerifyTarget::AzoNeo => Ok(Family::AzoNeo),
                VerifyTarget::Diff => Ok(Family::Diff),
                VerifyTarget::Clean => Ok(Family::Clean),
                VerifyTarget::Crimp => Ok(Family::Crimp),
                VerifyTarget::LockTables => Ok(Family::LockTables),
                VerifyTarget::MalformFreebird => Ok(Family::MalformFreebird),
                VerifyTarget::AllPublic => Ok(Family::AllPublic),
                VerifyTarget::BrineQtwebkit => Err(verify::Target::BrineQtwebkit),
                VerifyTarget::BrineCef => Err(verify::Target::BrineCef),
                VerifyTarget::LocusCnc3 => Err(verify::Target::LocusCnc3),
                VerifyTarget::LocusLibcef => Err(verify::Target::LocusLibcef),
                VerifyTarget::GoldenEvtx => Err(verify::Target::GoldenEvtx),
                VerifyTarget::Golden10586 => Err(verify::Target::Golden10586),
                VerifyTarget::LoyalDuet => Err(verify::Target::LoyalDuet),
                VerifyTarget::LockLeft => Err(verify::Target::LockLeft),
                VerifyTarget::BroadSilverlight => Err(verify::Target::BroadSilverlight),
                VerifyTarget::BrillJavafx => Err(verify::Target::BrillJavafx),
                VerifyTarget::RapidStep55 => Err(verify::Target::RapidStep55),
                VerifyTarget::BringPeriod => Err(verify::Target::BringPeriod),
                VerifyTarget::S1573671 => Err(verify::Target::S1573671),
                VerifyTarget::SlimStream => Err(verify::Target::SlimStream),
                VerifyTarget::S1556849Vox => Err(verify::Target::S1556849Vox),
                VerifyTarget::HullUe4 => Err(verify::Target::HullUe4),
                VerifyTarget::SnBrotherGreen => Err(verify::Target::SnBrotherGreen),
                VerifyTarget::FondDualcon => Err(verify::Target::FondDualcon),
                VerifyTarget::LocusMirror => Err(verify::Target::LocusMirror),
                VerifyTarget::BreadthScrew => Err(verify::Target::BreadthScrew),
                VerifyTarget::MothGrid => Err(verify::Target::MothGrid),
                VerifyTarget::Holdout => Err(verify::Target::Holdout),
            };
            let passed = match dispatch {
                Ok(family) => {
                    if !references.is_empty() || !rivals.is_empty() || !input.is_empty() {
                        return Err(UfscError::InvalidFormat(
                            "public family targets do not accept --ref, --rival, or --input".into(),
                        ));
                    }
                    families::run(
                        &families::Options {
                            family,
                            out_dir,
                            json,
                        },
                        &cli.manifest,
                        &dir,
                    )?
                }
                Err(verify_target) => verify::run(
                    &verify::Options {
                        target: verify_target,
                        references,
                        rivals,
                        input,
                        reference_manifest,
                        out_dir,
                        json,
                    },
                    &cli.manifest,
                    &dir,
                )?,
            };
            if !passed {
                return Ok(ExitCode::FAILURE);
            }
        }
        Command::Lock { input: path } => {
            let pcm = media::lock_audio(&input(path, "lock")?)?;
            let bands = lock::check_lock(&pcm.left, &pcm.right)?;
            let passed = bands.iter().all(|b| b.passed);
            print_json(&json!({"bands": bands, "passed": passed}))?;
            if !passed {
                return Ok(ExitCode::FAILURE);
            }
        }
        Command::Findings { findings_dir, json } => {
            let report = findings::check(&findings_dir, &cli.manifest)?;
            if json {
                print_json(&json!({
                    "passed": report.errors.is_empty(),
                    "coverage": report.coverage,
                    "errors": report.errors,
                }))?;
            } else {
                for error in &report.errors {
                    eprintln!("{error}");
                }
                if report.errors.is_empty() {
                    println!("findings: ok ({})", report.coverage.summary_line());
                } else {
                    println!("findings: failed");
                }
            }
            if !report.errors.is_empty() {
                return Ok(ExitCode::FAILURE);
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_targets_match_cli_variants() {
        let cli_names: Vec<String> = VerifyTarget::value_variants()
            .iter()
            .filter_map(|v| v.to_possible_value().map(|p| p.get_name().to_owned()))
            .collect();
        let expected: Vec<&str> = cli_names.iter().map(String::as_str).collect();
        assert_eq!(expected, ufsc::findings::VERIFY_TARGETS);
    }
}
