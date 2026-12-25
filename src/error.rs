use std::path::{Path, PathBuf};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum UfscError {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },

    #[error("{path}: {detail}")]
    MediaDecode { path: PathBuf, detail: String },

    #[error("download failed: {0}")]
    Download(String),

    #[error("checksum mismatch for {name}: expected {expected}, got {actual}")]
    ChecksumMismatch {
        name: String,
        expected: String,
        actual: String,
    },

    #[error("need at least {required} samples, got {actual}")]
    InsufficientSamples { required: usize, actual: usize },

    #[error("calibration failed: {0}")]
    Calibration(String),

    #[error("invalid format: {0}")]
    InvalidFormat(String),

    #[error("{target} needs a file you supply: {hint}")]
    MissingReference { target: String, hint: String },

    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

pub fn io_error(path: &Path) -> impl FnOnce(std::io::Error) -> UfscError + '_ {
    |source| UfscError::Io {
        path: path.to_owned(),
        source,
    }
}

pub type Result<T> = std::result::Result<T, UfscError>;
