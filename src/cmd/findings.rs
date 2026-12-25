use crate::cache::Manifest;
use serde::de::DeserializeOwned;
use serde_json::Value;
use std::fs;
use std::path::Path;
use ufsc::error::{io_error, Result};
use ufsc::findings::{self, Connection, Coverage, Finding, FindingsSet, Series};

fn read(path: &Path) -> Result<String> {
    fs::read_to_string(path).map_err(io_error(path))
}

struct Loader<'a> {
    dir: &'a Path,
    schema: Value,
    errors: Vec<String>,
}

impl Loader<'_> {
    /// Read a JSONL file line by line and validate each record against `definition`.
    fn load_jsonl<T: DeserializeOwned>(&mut self, name: &str, definition: &str) -> Result<Vec<T>> {
        let raw = read(&self.dir.join(name))?;
        let mut items = Vec::new();
        for (idx, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let line_no = idx + 1;
            let value: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(err) => {
                    self.errors.push(format!("{name}:{line_no}: {err}"));
                    continue;
                }
            };
            let errors = findings::schema_errors(&value, &self.schema, definition)?;
            if !errors.is_empty() {
                self.errors
                    .extend(errors.iter().map(|e| format!("{name}:{line_no}: {e}")));
                continue;
            }
            match serde_json::from_value(value) {
                Ok(item) => items.push(item),
                Err(err) => self.errors.push(format!("{name}:{line_no}: {err}")),
            }
        }
        if items.is_empty() && self.errors.is_empty() {
            self.errors.push(format!("{name}: contains no records"));
        }
        Ok(items)
    }
}

pub struct CheckReport {
    pub errors: Vec<String>,
    pub coverage: Coverage,
}

/// Validate findings/ JSONL records, cross-references, reproduce targets, and privacy rules.
pub fn check(dir: &Path, manifest: &Path) -> Result<CheckReport> {
    let schema = serde_json::from_str(&read(&dir.join("schema.json"))?)?;
    let mut loader = Loader {
        dir,
        schema,
        errors: Vec::new(),
    };
    let records: Vec<Finding> = loader.load_jsonl("findings.jsonl", "finding")?;
    let series: Vec<Series> = loader.load_jsonl("series.jsonl", "series")?;
    let connections: Vec<Connection> = loader.load_jsonl("connections.jsonl", "connection")?;
    let mut errors = loader.errors;
    if !errors.is_empty() {
        return Ok(CheckReport {
            errors,
            coverage: Coverage::default(),
        });
    }

    let set = FindingsSet {
        findings: records,
        connections,
        series,
    };
    let coverage = set.coverage();

    let root = dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let justfile = read(&root.join("justfile"))?;
    let manifest = Manifest::load(manifest)?;
    let sources = manifest.entries.iter().map(|e| e.id.as_str()).collect();
    errors.extend(
        set.reference_errors(&findings::recipes(&justfile), &sources, |script| {
            root.join(script).is_file()
        }),
    );

    let published = [
        root.join("README.md"),
        dir.join("schema.json"),
        dir.join("findings.jsonl"),
        dir.join("series.jsonl"),
        dir.join("connections.jsonl"),
    ];
    for path in published {
        for problem in findings::privacy_errors(&read(&path)?) {
            errors.push(format!("{}: contains {problem}", path.display()));
        }
    }

    Ok(CheckReport { errors, coverage })
}
