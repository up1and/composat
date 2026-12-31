use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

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

    /// Flush and inspect the 2-byte TIFF version magic at offset 2 (`42` Classic, `43` BigTIFF).
    pub(crate) fn read_tiff_magic_version(&mut self) -> Result<u16> {
        self.writer.flush()?;
        let f = self.writer.get_mut();
        f.seek(SeekFrom::Start(0))?;
        let mut hdr = [0u8; 4];
        f.read_exact(&mut hdr)?;
        Ok(u16::from_le_bytes([hdr[2], hdr[3]]))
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

/// Cloneable wrapper around [`AtomicFile`] for encoders (like `png::StreamWriter`)
/// that consume their writer without exposing `into_inner()`.
///
/// The caller keeps a clone, calls the encoder's `finish()` (dropping its clone),
/// and then calls [`persist`](Self::persist). Dropping unfinished handles drops the
/// inner `AtomicFile` and deletes the temporary file automatically.
#[derive(Clone)]
pub(crate) struct SharedAtomicWriter(Arc<Mutex<AtomicFile>>);

impl SharedAtomicWriter {
    pub(crate) fn new(file: AtomicFile) -> Self {
        Self(Arc::new(Mutex::new(file)))
    }

    pub(crate) fn persist(self) -> Result<()> {
        let mutex = Arc::into_inner(self.0).ok_or_else(|| {
            ComposatError::Writer(
                "cannot persist atomic writer while shared handles remain".to_string(),
            )
        })?;
        let file = mutex
            .into_inner()
            .map_err(|_| ComposatError::Writer("atomic writer lock poisoned".to_string()))?;
        file.persist()
    }
}

impl Write for SharedAtomicWriter {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut guard = self
            .0
            .lock()
            .map_err(|_| io::Error::other("atomic writer lock poisoned"))?;
        guard.write(buf)
    }

    #[inline]
    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        let mut guard = self
            .0
            .lock()
            .map_err(|_| io::Error::other("atomic writer lock poisoned"))?;
        guard.write_all(buf)
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        let mut guard = self
            .0
            .lock()
            .map_err(|_| io::Error::other("atomic writer lock poisoned"))?;
        guard.flush()
    }
}
