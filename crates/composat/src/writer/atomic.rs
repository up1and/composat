use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use tempfile::{Builder as TempFileBuilder, NamedTempFile};

use crate::error::{ComposatError, Result};

/// Buffered temporary file in the destination directory that atomically replaces the target path
/// on [`persist`](Self::persist) and cleans up automatically on drop if unfinished or failed.
pub(crate) struct AtomicFile {
    path: PathBuf,
    writer: BufWriter<NamedTempFile>,
}

impl AtomicFile {
    /// Create a hidden temporary file in `path`'s parent directory.
    /// Creates missing parent directories automatically and falls back to `.` for bare filenames.
    pub(crate) fn create(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => {
                std::fs::create_dir_all(p)?;
                p
            }
            _ => Path::new("."),
        };
        let temp = TempFileBuilder::new()
            .prefix(".composat_")
            .suffix(".tmp")
            .tempfile_in(parent)?;
        Ok(Self {
            path,
            writer: BufWriter::with_capacity(256 * 1024, temp),
        })
    }

    /// Flush buffered bytes and atomically rename the temporary file onto the destination path.
    pub(crate) fn persist(mut self) -> Result<()> {
        self.writer.flush()?;
        let temp = self
            .writer
            .into_inner()
            .map_err(|e| ComposatError::Io(e.into_error()))?;
        temp.persist(&self.path)
            .map_err(|e| ComposatError::Io(e.error))?;
        Ok(())
    }

    /// Atomically write an entire byte slice to `path`.
    pub(crate) fn write_bytes(path: impl AsRef<Path>, bytes: &[u8]) -> Result<()> {
        let mut file = Self::create(path)?;
        file.write_all(bytes)?;
        file.persist()
    }
}

impl Write for AtomicFile {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.writer.write(buf)
    }

    #[inline]
    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        self.writer.write_all(buf)
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

impl Seek for AtomicFile {
    #[inline]
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.writer.seek(pos)
    }
}
