//! Bootstrap key file handling.
//!
//! The first admin key is handed to the operator as a file with mode `0600`,
//! never as an environment variable and never printed to stdout (stdout is
//! usually a log). The write is atomic: write a temp file, fsync it, rename,
//! then fsync the directory.

use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// Default file name for the bootstrap admin key inside a data directory.
pub const BOOTSTRAP_KEY_FILE: &str = "bootstrap-admin.key";

/// Where `init` writes the bootstrap key by default.
pub fn default_key_path(data_dir: impl AsRef<Path>) -> PathBuf {
    data_dir.as_ref().join(BOOTSTRAP_KEY_FILE)
}

/// Write `key` to `path` with mode `0600`, atomically.
pub fn write_key_file(path: impl AsRef<Path>, key: &str) -> io::Result<()> {
    let path = path.as_ref();
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;

    let tmp = parent.join(format!(
        ".{}.tmp.{}",
        path.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(BOOTSTRAP_KEY_FILE),
        std::process::id()
    ));

    {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&tmp)?;
        file.write_all(key.trim().as_bytes())?;
        file.write_all(b"\n")?;
        file.sync_all()?;
    }

    std::fs::rename(&tmp, path)?;
    #[cfg(unix)]
    {
        if let Ok(dir) = std::fs::File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(())
}

/// Read a bootstrap or admin key from a file, trimming whitespace.
pub fn read_key_file(path: impl AsRef<Path>) -> io::Result<String> {
    let raw = std::fs::read_to_string(path.as_ref())?;
    let key = raw.trim();
    if key.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} is empty", path.as_ref().display()),
        ));
    }
    Ok(key.to_string())
}
