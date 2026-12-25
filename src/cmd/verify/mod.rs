mod binary_scan;
mod breadth_screw;
mod brine;
mod bring_period;
mod fond_dualcon;
mod golden;
mod holdout;
mod hull_ue4;
mod lock;
mod locus;
mod locus_mirror;
mod loyal;
mod moth_grid;
mod rapid_step55;
mod s15_56849_vox;
mod s15_73671;
mod slim_stream;
mod sn_brother_green;

use super::{clear, write};
use crate::cache::{self, Manifest};
use crate::solve::{self, Step};
use crate::ui;
use clap::ValueEnum;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;
use ufsc::error::{io_error, Result, UfscError};
use ufsc::signal::sha256_hex;
use ufsc::verify::pe;

#[derive(Clone, Copy, ValueEnum)]
pub enum Target {
    BrineQtwebkit,
    BrineCef,
    LocusCnc3,
    LocusLibcef,
    GoldenEvtx,
    #[value(name = "golden-10586")]
    Golden10586,
    LoyalDuet,
    LockLeft,
    BroadSilverlight,
    BrillJavafx,
    #[value(name = "rapid-step55")]
    RapidStep55,
    BringPeriod,
    #[value(name = "s15-73671")]
    S1573671,
    SlimStream,
    #[value(name = "s15-56849-vox")]
    S1556849Vox,
    #[value(name = "hull-ue4")]
    HullUe4,
    SnBrotherGreen,
    FondDualcon,
    LocusMirror,
    BreadthScrew,
    MothGrid,
    Holdout,
}

impl Target {
    fn name(self) -> &'static str {
        match self {
            Self::BrineQtwebkit => "brine-qtwebkit",
            Self::BrineCef => "brine-cef",
            Self::LocusCnc3 => "locus-cnc3",
            Self::LocusLibcef => "locus-libcef",
            Self::GoldenEvtx => "golden-evtx",
            Self::Golden10586 => "golden-10586",
            Self::LoyalDuet => "loyal-duet",
            Self::LockLeft => "lock-left",
            Self::BroadSilverlight => "broad-silverlight",
            Self::BrillJavafx => "brill-javafx",
            Self::RapidStep55 => "rapid-step55",
            Self::BringPeriod => "bring-period",
            Self::S1573671 => "s15-73671",
            Self::SlimStream => "slim-stream",
            Self::S1556849Vox => "s15-56849-vox",
            Self::HullUe4 => "hull-ue4",
            Self::SnBrotherGreen => "sn-brother-green",
            Self::FondDualcon => "fond-dualcon",
            Self::LocusMirror => "locus-mirror",
            Self::BreadthScrew => "breadth-screw",
            Self::MothGrid => "moth-grid",
            Self::Holdout => "holdout",
        }
    }
}

pub struct Options {
    pub target: Target,
    pub references: Vec<PathBuf>,
    pub rivals: Vec<PathBuf>,
    pub input: Vec<String>,
    pub reference_manifest: PathBuf,
    pub out_dir: PathBuf,
    pub json: bool,
}

/// A publisher's file. The user supplies it, and it is only ever read as bytes.
#[derive(Deserialize)]
struct Published {
    id: String,
    /// Hash of the bytes covered by `hashed`.
    sha256: String,
    #[serde(default)]
    hashed: Hashed,
    hint: String,
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Hashed {
    #[default]
    File,
    /// Everything but the checksum and signature, which differ between signers.
    UnsignedImage,
}

impl Published {
    /// Returns exactly the bytes the hash covers, or nothing if it differs.
    fn accept(&self, bytes: &[u8], raw_sha256: &str) -> Option<Vec<u8>> {
        match self.hashed {
            Hashed::File => (raw_sha256 == self.sha256).then(|| bytes.to_vec()),
            Hashed::UnsignedImage => {
                let covered = pe::unsigned_image(bytes)?;
                (sha256_hex(&covered) == self.sha256).then_some(covered)
            }
        }
    }

    fn missing(&self) -> UfscError {
        UfscError::MissingReference {
            target: self.id.clone(),
            hint: self.hint.clone(),
        }
    }
}

struct Context<'a> {
    options: &'a Options,
    manifest: Manifest,
    published: Vec<Published>,
    cache_dir: &'a Path,
    /// Hash of every file the result rests on, by id or path.
    used: Mutex<BTreeMap<String, String>>,
    /// Cached `(sha256, bytes)` for `--ref` and `--rival` files so multi-MB inputs
    /// are read and hashed from disk at most once.
    files: Mutex<BTreeMap<PathBuf, (String, Vec<u8>)>>,
}

struct Outcome {
    passed: bool,
    metric: String,
    metrics: Value,
}

impl Context<'_> {
    fn note(&self, name: String, sha256: String) {
        if let Ok(mut used) = self.used.lock() {
            used.insert(name, sha256);
        }
    }

    fn load_cached(&self, path: &Path) -> Result<(String, Vec<u8>)> {
        if let Ok(cache) = self.files.lock() {
            if let Some(entry) = cache.get(path) {
                return Ok(entry.clone());
            }
        }
        let bytes = read(path)?;
        let sha256 = sha256_hex(&bytes);
        if let Ok(mut cache) = self.files.lock() {
            cache.insert(path.to_path_buf(), (sha256.clone(), bytes.clone()));
        }
        Ok((sha256, bytes))
    }

    /// Refuses a mistyped id or a wrong file before anything is downloaded.
    fn check_options(&self) -> Result<()> {
        for arg in &self.options.input {
            let (id, _) = arg.split_once('=').ok_or_else(|| {
                UfscError::InvalidFormat(format!("--input {arg} is not of the form ID=PATH"))
            })?;
            self.manifest.entry(id)?;
        }
        for path in &self.options.references {
            let (raw_sha256, bytes) = self.load_cached(path)?;
            let matched_raw = self
                .published
                .iter()
                .any(|p| matches!(p.hashed, Hashed::File) && p.sha256 == raw_sha256);
            let matched = matched_raw || {
                let unsigned_sha = self
                    .published
                    .iter()
                    .any(|p| matches!(p.hashed, Hashed::UnsignedImage))
                    .then(|| pe::unsigned_image(&bytes).map(|img| sha256_hex(&img)))
                    .flatten();
                unsigned_sha.is_some_and(|sha| {
                    self.published
                        .iter()
                        .any(|p| matches!(p.hashed, Hashed::UnsignedImage) && p.sha256 == sha)
                })
            };
            if !matched {
                return Err(UfscError::InvalidFormat(format!(
                    "--ref {} is not one of the published files: its hash is {raw_sha256}",
                    path.display(),
                )));
            }
        }
        Ok(())
    }

    /// What the result rests on. Receipts are shared, so folders stay out.
    fn files(&self) -> Vec<Value> {
        let used = self
            .used
            .lock()
            .map(|used| used.clone())
            .unwrap_or_default();
        let known = |sha256: &String| {
            let mut recordings = self.manifest.entries.iter().map(|e| &e.sha256);
            let mut references = self.published.iter().map(|p| &p.sha256);
            recordings.any(|s| s == sha256) || references.any(|s| s == sha256)
        };
        used.iter()
            .map(|(name, sha256)| {
                json!({
                    "file": base_name(name),
                    "sha256": sha256,
                    "published": known(sha256),
                })
            })
            .collect()
    }

    /// Finds options that the target never looked at.
    fn unused_options(&self) -> Vec<String> {
        let options = self.options;
        let used = self
            .used
            .lock()
            .map(|used| used.clone())
            .unwrap_or_default();
        options
            .references
            .iter()
            .chain(&options.rivals)
            .map(|path| path.display().to_string())
            .chain(options.input.iter().cloned())
            .filter(|name| !used.contains_key(name))
            .collect()
    }

    fn recording(&self, id: &str) -> Result<PathBuf> {
        for arg in &self.options.input {
            if let Some((_, path)) = arg.split_once('=').filter(|(key, _)| *key == id) {
                let path = PathBuf::from(path);
                self.note(arg.clone(), sha256_hex(&read(&path)?));
                return Ok(path);
            }
        }
        let entry = self.manifest.entry(id)?;
        self.note(id.into(), entry.sha256.clone());
        Ok(cache::fetch(entry, self.cache_dir, None)?.path)
    }

    fn rivals(&self) -> Result<Vec<(String, Vec<u8>)>> {
        self.options
            .rivals
            .iter()
            .map(|path| {
                let name = path.display().to_string();
                let (sha256, bytes) = self.load_cached(path)?;
                // Builds of one program share a file name.
                let label = format!("{} {}", base_name(&name), &sha256[..12]);
                self.note(name, sha256);
                Ok((label, bytes))
            })
            .collect()
    }

    fn rival_paths(&self) -> Result<Vec<(String, &Path)>> {
        self.options
            .rivals
            .iter()
            .map(|path| {
                let name = path.display().to_string();
                let (sha256, _) = self.load_cached(path)?;
                // Builds of one program share a file name.
                let label = format!("{} {}", base_name(&name), &sha256[..12]);
                self.note(name, sha256);
                Ok((label, path.as_path()))
            })
            .collect()
    }

    fn published(&self, id: &str) -> Result<&Published> {
        self.published
            .iter()
            .find(|p| p.id == id)
            .ok_or_else(|| UfscError::InvalidFormat(format!("unknown reference {id}")))
    }

    /// The supplied file whose hash is the published one.
    fn supplied(&self, wanted: &Published) -> Result<Option<(PathBuf, Vec<u8>)>> {
        for path in &self.options.references {
            let (raw_sha256, bytes) = self.load_cached(path)?;
            if let Some(covered) = wanted.accept(&bytes, &raw_sha256) {
                self.note(path.display().to_string(), wanted.sha256.clone());
                return Ok(Some((path.clone(), covered)));
            }
        }
        Ok(None)
    }

    fn reference(&self, id: &str) -> Result<Vec<u8>> {
        let wanted = self.published(id)?;
        if let Some((_, bytes)) = self.supplied(wanted)? {
            return Ok(bytes);
        }
        Err(wanted.missing())
    }
}

/// Drops the folders from a path, and from the path in `ID=PATH`.
fn base_name(name: &str) -> String {
    let (id, path) = name
        .split_once('=')
        .map_or(("", name), |(id, path)| (id, path));
    let base = Path::new(path)
        .file_name()
        .map_or_else(String::new, |base| base.to_string_lossy().into_owned());
    if id.is_empty() || id.contains('/') {
        base
    } else {
        format!("{id}={base}")
    }
}

fn read(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).map_err(io_error(path))
}

pub fn run(options: &Options, manifest: &Path, cache_dir: &Path) -> Result<bool> {
    let start = Instant::now();
    let ctx = Context {
        options,
        manifest: Manifest::load(manifest)?,
        published: serde_json::from_slice(&read(&options.reference_manifest)?)?,
        cache_dir,
        used: Mutex::default(),
        files: Mutex::default(),
    };
    ctx.check_options()?;
    let name = options.target.name();
    let path = options.out_dir.join(format!("{name}.json"));
    clear(&path)?;
    let progress = ui::progress(options.json);
    let bar = ui::spinner(progress.as_ref(), name, "comparing bytes");
    let outcome = match options.target {
        Target::BrineQtwebkit => brine::qtwebkit(&ctx),
        Target::BrineCef => brine::cef(&ctx),
        Target::LocusCnc3 => locus::cnc3(&ctx),
        Target::LocusLibcef => locus::libcef(&ctx),
        Target::GoldenEvtx => golden::evtx(&ctx),
        Target::Golden10586 => golden::evtx_10586(&ctx),
        Target::LoyalDuet => loyal::duet(&ctx),
        Target::LockLeft => lock::left(&ctx),
        Target::BroadSilverlight => binary_scan::broad_silverlight(&ctx),
        Target::BrillJavafx => binary_scan::brill_javafx(&ctx),
        Target::RapidStep55 => rapid_step55::run(&ctx),
        Target::BringPeriod => bring_period::run(&ctx),
        Target::S1573671 => s15_73671::run(&ctx),
        Target::SlimStream => slim_stream::run(&ctx),
        Target::S1556849Vox => s15_56849_vox::run(&ctx),
        Target::HullUe4 => hull_ue4::run(&ctx),
        Target::SnBrotherGreen => sn_brother_green::run(&ctx),
        Target::FondDualcon => fond_dualcon::run(&ctx),
        Target::LocusMirror => locus_mirror::run(&ctx),
        Target::BreadthScrew => breadth_screw::run(&ctx),
        Target::MothGrid => moth_grid::run(&ctx),
        Target::Holdout => holdout::run(&ctx),
    }?;
    if let Some(bar) = bar {
        bar.finish_and_clear();
    }
    let unused = ctx.unused_options();
    if !unused.is_empty() {
        return Err(UfscError::InvalidFormat(format!(
            "{name} has no use for {}",
            unused.join(", ")
        )));
    }
    let mut step: Step = solve::step(
        name,
        start,
        outcome.passed,
        outcome.metric,
        Some(path.clone()),
        outcome.metrics,
    );
    step.receipt["files"] = json!(ctx.files());
    let text = serde_json::to_string_pretty(&step)?;
    write(&path, &text)?;
    if options.json {
        println!("{text}");
    } else {
        let elapsed = step.elapsed_ms;
        ui::summary(&[step], elapsed, &path);
    }
    Ok(outcome.passed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(references: Vec<PathBuf>, input: Vec<String>) -> Options {
        Options {
            target: Target::LoyalDuet,
            references,
            rivals: Vec::new(),
            input,
            reference_manifest: PathBuf::new(),
            out_dir: PathBuf::new(),
            json: true,
        }
    }

    fn published(hashed: Hashed, sha256: String) -> Published {
        Published {
            id: "file".into(),
            sha256,
            hashed,
            hint: String::new(),
        }
    }

    /// The least of a 64-bit Windows image that carries a signature at its end.
    fn signed(signature: &[u8]) -> Vec<u8> {
        let mut image = vec![7; 512];
        image[0x3c..0x40].copy_from_slice(&64_u32.to_le_bytes());
        image[88..90].copy_from_slice(&[0x0b, 0x02]);
        image[232..236].copy_from_slice(&512_u32.to_le_bytes());
        image.extend(signature);
        image
    }

    #[test]
    fn a_signature_never_reaches_the_comparison() {
        let one = signed(b"one");
        let covered = pe::unsigned_image(&one).unwrap();
        let mut never_signed = signed(b"");
        never_signed[88 + 64..88 + 68].fill(0);
        never_signed[232..240].fill(0);
        assert_eq!(covered, never_signed);
        let wanted = published(Hashed::UnsignedImage, sha256_hex(&covered));
        let another = signed(b"another");
        assert_eq!(
            wanted.accept(&another, &sha256_hex(&another)),
            Some(covered)
        );
        let mut altered = one;
        altered[300] ^= 1;
        assert_eq!(wanted.accept(&altered, &sha256_hex(&altered)), None);
    }

    fn context(options: &Options) -> Context<'_> {
        Context {
            options,
            manifest: Manifest::load(Path::new("manifests/archive.json")).unwrap(),
            published: Vec::new(),
            cache_dir: Path::new(""),
            used: Mutex::default(),
            files: Mutex::default(),
        }
    }

    #[test]
    fn mistyped_ids_and_wrong_files_stop_the_run() {
        let refused = |references, input: &[&str]| {
            let input = input.iter().map(|arg| (*arg).into()).collect();
            context(&options(references, input))
                .check_options()
                .is_err()
        };
        assert!(!refused(vec![], &["loyal=x.wav"]));
        assert!(refused(vec![], &["loyl=x.wav"]));
        assert!(refused(vec![], &["x.wav"]));
        assert!(refused(vec!["Cargo.toml".into()], &[]));
        assert!(refused(vec!["absent.dll".into()], &[]));
    }

    #[test]
    fn a_reference_nobody_supplied_is_an_error() {
        let options = options(vec![], vec![]);
        let mut ctx = context(&options);
        ctx.published = vec![published(Hashed::File, "0".into())];
        let wanted = ctx.published("file").unwrap();
        assert!(ctx.supplied(wanted).unwrap().is_none());
        assert!(matches!(
            wanted.missing(),
            UfscError::MissingReference { .. }
        ));
    }

    #[test]
    fn receipts_name_files_without_their_folders() {
        let options = options(vec![], vec![]);
        let ctx = context(&options);
        let root = ["", "home"].join("/");
        ctx.note(format!("loyal={root}/someone/x.wav"), "1".into());
        ctx.note(format!("{root}/a=b/y.dll"), "2".into());
        let text = json!(ctx.files()).to_string();
        assert!(text.contains("loyal=x.wav") && text.contains("y.dll"));
        assert!(!text.contains("someone"), "{text}");
    }

    #[test]
    fn options_that_match_nothing_are_reported() {
        let options = options(
            vec!["wrong.dll".into()],
            vec!["loyl=x.wav".into(), "x.wav".into()],
        );
        let ctx = context(&options);
        assert_eq!(ctx.unused_options().len(), 3);
        ctx.note("wrong.dll".into(), String::new());
        assert_eq!(ctx.unused_options(), ["loyl=x.wav", "x.wav"]);
    }
}
