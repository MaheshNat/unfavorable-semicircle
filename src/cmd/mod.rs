pub mod families;
pub mod findings;
pub mod render;
pub mod verify;

use std::io::ErrorKind;
use std::path::Path;
use ufsc::error::{io_error, Result};

fn create_parent(path: &Path) -> Result<()> {
    if let Some(dir) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(io_error(dir))?;
    }
    Ok(())
}

/// Delete an earlier receipt, so a run that stops early can't leave an old pass.
pub fn clear(path: &Path) -> Result<()> {
    match std::fs::remove_file(path) {
        Err(err) if err.kind() != ErrorKind::NotFound => Err(io_error(path)(err)),
        _ => Ok(()),
    }
}

pub fn write(path: &Path, data: impl AsRef<[u8]>) -> Result<()> {
    create_parent(path)?;
    std::fs::write(path, data).map_err(io_error(path))
}
