use crate::ui;
use indicatif::{HumanBytes, MultiProgress, ProgressBar};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use ufsc::error::{io_error, Result, UfscError};

#[derive(Clone, Deserialize)]
pub struct Entry {
    pub id: String,
    pub filename: String,
    pub url: String,
    pub sha256: String,
    #[serde(default)]
    pub bytes: Option<u64>,
    pub used_by: Vec<String>,
}

#[derive(Deserialize)]
pub struct Manifest {
    pub entries: Vec<Entry>,
}

pub struct FileInfo {
    pub id: String,
    pub path: PathBuf,
    pub cached: bool,
    pub bytes: u64,
}

pub fn default_dir() -> PathBuf {
    let dir = |key| {
        std::env::var_os(key)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    };
    dir("XDG_CACHE_HOME")
        .or_else(|| dir("HOME").map(|h| h.join(".cache")))
        .map_or_else(|| PathBuf::from(".cache"), |p| p.join("ufsc"))
}

impl Manifest {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read(path).map_err(io_error(path))?;
        Ok(serde_json::from_slice(&raw)?)
    }

    pub fn entry(&self, id: &str) -> Result<&Entry> {
        self.entries
            .iter()
            .find(|e| e.id == id)
            .ok_or_else(|| UfscError::InvalidFormat(format!("unknown recording {id}")))
    }
}

fn verify(entry: &Entry, path: &Path) -> Result<u64> {
    let mut input = File::open(path).map_err(io_error(path))?;
    let mut hash = Sha256::new();
    let bytes = std::io::copy(&mut input, &mut hash).map_err(io_error(path))?;
    let actual = format!("{:x}", hash.finalize());
    if actual != entry.sha256 {
        return Err(UfscError::ChecksumMismatch {
            name: entry.id.clone(),
            expected: entry.sha256.clone(),
            actual,
        });
    }
    Ok(bytes)
}

pub fn fetch(entry: &Entry, dir: &Path, progress: Option<&ProgressBar>) -> Result<FileInfo> {
    fs::create_dir_all(dir).map_err(io_error(dir))?;
    let path = dir.join(&entry.filename);
    if path.exists() {
        match verify(entry, &path) {
            Ok(bytes) => {
                return Ok(FileInfo {
                    id: entry.id.clone(),
                    path,
                    cached: true,
                    bytes,
                })
            }
            Err(UfscError::ChecksumMismatch { .. }) => {}
            Err(err) => return Err(err),
        }
    }

    // Leave the old file alone until a replacement passes its checksum.
    let part = dir.join(format!("{}.part", entry.filename));
    if let Some(bar) = progress {
        let size = entry.bytes.or_else(|| probe_content_length(&entry.url));
        bar.set_style(ui::download_style(size.is_some()));
        if let Some(total) = size {
            bar.set_length(total);
        }
        bar.set_message("downloading");
    }
    let resume = part.exists();
    if let Err(err) = run_curl_download(&entry.url, &part, resume, progress) {
        if !resume {
            return Err(err);
        }
        run_curl_download(&entry.url, &part, false, progress)?;
    }
    if let Some(bar) = progress {
        bar.set_message("checking download");
    }
    let bytes = verify(entry, &part).inspect_err(|_| {
        let _ = fs::remove_file(&part);
    })?;
    fs::rename(&part, &path).map_err(io_error(&path))?;
    Ok(FileInfo {
        id: entry.id.clone(),
        path,
        cached: false,
        bytes,
    })
}

pub fn fetch_all(
    entries: &[&Entry],
    dir: &Path,
    progress: Option<&MultiProgress>,
) -> Result<Vec<FileInfo>> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(entries.len().clamp(1, 4))
        .build()
        .map_err(|err| UfscError::InvalidFormat(err.to_string()))?;
    pool.install(|| {
        entries
            .par_iter()
            .map(|entry| {
                let bar = ui::spinner(progress, &entry.id, "checking cache");
                let file = fetch(entry, dir, bar.as_ref());
                if let Some(bar) = bar {
                    bar.finish_and_clear();
                }
                file
            })
            .collect()
    })
}

fn probe_content_length(url: &str) -> Option<u64> {
    let output = Command::new("curl")
        .args(["-fsIL", "--max-time", "10", "--", url])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let headers = String::from_utf8_lossy(&output.stdout);
    headers
        .lines()
        .filter_map(|line| {
            let (name, val) = line.split_once(':')?;
            if name.trim().eq_ignore_ascii_case("content-length") {
                val.trim().parse::<u64>().ok()
            } else {
                None
            }
        })
        .next_back()
}

fn run_curl_download(
    url: &str,
    part_path: &Path,
    resume: bool,
    progress: Option<&ProgressBar>,
) -> Result<()> {
    let mut cmd = Command::new("curl");
    cmd.args([
        "-fsSL",
        "--connect-timeout",
        "10",
        "--speed-limit",
        "1",
        "--retry",
        "3",
        "--retry-delay",
        "2",
    ]);
    if resume {
        cmd.args(["-C", "-"]);
    }
    cmd.arg("-o").arg(part_path).arg("--").arg(url);
    cmd.stdout(Stdio::null());
    cmd.stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(io_error(part_path))?;
    if let Some(bar) = progress {
        while child.try_wait().map_err(io_error(part_path))?.is_none() {
            bar.set_position(std::fs::metadata(part_path).map_or(0, |m| m.len()));
            std::thread::sleep(std::time::Duration::from_millis(80));
        }
    }
    let output = child.wait_with_output().map_err(io_error(part_path))?;
    if !output.status.success() {
        return Err(UfscError::Download(format!(
            "curl {} {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    Ok(())
}

#[derive(Clone, Debug, Serialize)]
pub struct FamilySummary {
    pub family: String,
    pub total_files: usize,
    pub cached_files: usize,
    pub missing_files: usize,
    pub cached_bytes: u64,
    pub missing_bytes: u64,
    pub unknown_size_files: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct CacheStatus {
    pub cache_dir: String,
    pub fetcher: String,
    pub filter: Option<String>,
    pub total_files: usize,
    pub cached_files: usize,
    pub missing_files: usize,
    pub cached_bytes: u64,
    pub missing_bytes: u64,
    pub unknown_size_files: usize,
    pub est_seconds_at_5_mb_s: f64,
    pub est_seconds_at_20_mb_s: f64,
    pub families: Vec<FamilySummary>,
}

/// Match a manifest `used_by` tag against an optional `--family` filter.
/// Accepts either exact tags (`poem`, `verify:dual`) or short names (`dual` -> `verify:dual`).
pub fn matches_family_tag(tag: &str, filter: &str) -> bool {
    tag == filter || tag.strip_prefix("verify:").is_some_and(|s| s == filter)
}

pub fn filter_entries<'a>(manifest: &'a Manifest, family: Option<&str>) -> Vec<&'a Entry> {
    manifest
        .entries
        .iter()
        .filter(|e| family.is_none_or(|f| e.used_by.iter().any(|tag| matches_family_tag(tag, f))))
        .collect()
}

pub fn status(manifest: &Manifest, dir: &Path, family: Option<&str>) -> Result<CacheStatus> {
    let entries = filter_entries(manifest, family);
    if entries.is_empty() {
        return Err(UfscError::InvalidFormat(match family {
            Some(name) => format!("no recordings matched family {name:?}"),
            None => "manifest has no entries".into(),
        }));
    }

    let mut per_family: BTreeMap<String, FamilySummary> = BTreeMap::new();
    let mut cached_files = 0usize;
    let mut missing_files = 0usize;
    let mut cached_bytes = 0u64;
    let mut missing_bytes = 0u64;
    let mut unknown_size_files = 0usize;

    for entry in &entries {
        let path = dir.join(&entry.filename);
        let on_disk = fs::metadata(&path).ok().filter(fs::Metadata::is_file);
        let is_cached = on_disk.is_some();
        let bytes = on_disk.map(|m| m.len()).or(entry.bytes);
        if is_cached {
            cached_files += 1;
            cached_bytes += bytes.unwrap_or(0);
        } else {
            missing_files += 1;
            match bytes {
                Some(b) => missing_bytes += b,
                None => unknown_size_files += 1,
            }
        }
        for tag in &entry.used_by {
            if let Some(f) = family {
                if !matches_family_tag(tag, f) {
                    continue;
                }
            }
            let row = per_family
                .entry(tag.clone())
                .or_insert_with(|| FamilySummary {
                    family: tag.clone(),
                    total_files: 0,
                    cached_files: 0,
                    missing_files: 0,
                    cached_bytes: 0,
                    missing_bytes: 0,
                    unknown_size_files: 0,
                });
            row.total_files += 1;
            if is_cached {
                row.cached_files += 1;
                row.cached_bytes += bytes.unwrap_or(0);
            } else {
                row.missing_files += 1;
                match bytes {
                    Some(b) => row.missing_bytes += b,
                    None => row.unknown_size_files += 1,
                }
            }
        }
    }

    let missing_mb = missing_bytes as f64 / 1_000_000.0;
    Ok(CacheStatus {
        cache_dir: dir.display().to_string(),
        fetcher: "4-way resumable .part + SHA-256".to_owned(),
        filter: family.map(ToOwned::to_owned),
        total_files: entries.len(),
        cached_files,
        missing_files,
        cached_bytes,
        missing_bytes,
        unknown_size_files,
        est_seconds_at_5_mb_s: missing_mb / 5.0,
        est_seconds_at_20_mb_s: missing_mb / 20.0,
        families: per_family.into_values().collect(),
    })
}

pub fn format_duration(seconds: f64) -> String {
    if seconds < 1.0 {
        "<1s".to_owned()
    } else if seconds < 60.0 {
        format!("{:.0}s", seconds.round())
    } else {
        let mins = (seconds / 60.0).floor() as u64;
        let secs = (seconds - (mins as f64 * 60.0)).round() as u64;
        format!("{mins}m {secs:02}s")
    }
}

pub fn print_status(report: &CacheStatus) {
    println!("Cache directory: {}", report.cache_dir);
    println!("Fetcher:         {}", report.fetcher);
    println!();
    println!(
        "{:<22} {:>10} {:>12} {:>12}",
        "Family", "Cached", "On disk", "To download"
    );
    println!("{}", "-".repeat(60));
    for row in &report.families {
        let missing_label = if row.unknown_size_files > 0 {
            format!("{}+?", HumanBytes(row.missing_bytes))
        } else {
            HumanBytes(row.missing_bytes).to_string()
        };
        println!(
            "{:<22} {:>4}/{:<5} {:>12} {:>12}",
            row.family,
            row.cached_files,
            row.total_files,
            HumanBytes(row.cached_bytes),
            missing_label
        );
    }
    println!("{}", "-".repeat(60));
    println!(
        "Unique files: {}/{} cached ({} on disk, {} to download)",
        report.cached_files,
        report.total_files,
        HumanBytes(report.cached_bytes),
        HumanBytes(report.missing_bytes)
    );
    if report.missing_files > 0 {
        println!(
            "Estimated transfer time: {} at 5 MB/s | {} at 20 MB/s",
            format_duration(report.est_seconds_at_5_mb_s),
            format_duration(report.est_seconds_at_20_mb_s)
        );
        println!("Run `just cache fetch` (or `ufsc cache fetch --family <name>`) to download.");
    } else {
        println!("All matched recordings are cached locally.");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_manifest() -> Manifest {
        Manifest {
            entries: vec![
                Entry {
                    id: "fend_5".into(),
                    filename: "fend_5.mp4".into(),
                    url: "https://example.org/fend_5.mp4".into(),
                    sha256: "0".repeat(64),
                    bytes: Some(10_000_000),
                    used_by: vec!["poem".into()],
                },
                Entry {
                    id: "dual_5".into(),
                    filename: "dual_5.mp4".into(),
                    url: "https://example.org/dual_5.mp4".into(),
                    sha256: "1".repeat(64),
                    bytes: Some(50_000_000),
                    used_by: vec!["verify:dual".into()],
                },
                Entry {
                    id: "shared".into(),
                    filename: "shared.mp4".into(),
                    url: "https://example.org/shared.mp4".into(),
                    sha256: "2".repeat(64),
                    bytes: None,
                    used_by: vec!["poem".into(), "verify:dual".into()],
                },
            ],
        }
    }

    #[test]
    fn cache_status_estimates_missing_and_deduplicates_shared_files() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("ufsc-cache-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).map_err(io_error(&dir))?;
        fs::write(dir.join("fend_5.mp4"), vec![0u8; 4096]).map_err(io_error(&dir))?;

        let manifest = sample_manifest();
        let all = status(&manifest, &dir, None)?;
        assert_eq!(all.total_files, 3);
        assert_eq!(all.cached_files, 1);
        assert_eq!(all.missing_files, 2);
        assert_eq!(all.cached_bytes, 4096);
        assert_eq!(all.missing_bytes, 50_000_000);
        assert_eq!(all.unknown_size_files, 1);
        assert!((all.est_seconds_at_5_mb_s - 10.0).abs() < 1e-9);
        assert!((all.est_seconds_at_20_mb_s - 2.5).abs() < 1e-9);

        let dual = status(&manifest, &dir, Some("dual"))?;
        assert_eq!(dual.total_files, 2);
        assert_eq!(dual.families.len(), 1);
        assert_eq!(dual.families[0].family, "verify:dual");

        assert!(status(&manifest, &dir, Some("nonexistent")).is_err());
        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
