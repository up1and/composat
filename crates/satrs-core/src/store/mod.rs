use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use bzip2::read::MultiBzDecoder;
use tempfile::{Builder as TempFileBuilder, NamedTempFile};

use crate::band::{BandId, ByteOrder};
use crate::error::{Result, SatrsError};
use crate::reader::hsd::discovery::{BandSegments, HsdDataset, HsdSegmentFile};

/// Default block height (in rows) for random-access LRU caching.
pub const CACHE_BLOCK_ROWS: usize = 64;

/// Default LRU budget (128 MiB) for `SpillBacked` and `Auto` random reads.
pub const DEFAULT_LRU_BUDGET_BYTES: usize = 128 * 1024 * 1024;

/// Adaptive storage strategy for `BandStore`.
#[derive(Clone, Debug)]
pub enum BandStoreMode {
    /// Native streaming uses zero temp files; random access uses `SpillBacked` with defaults.
    Auto,
    /// Strict zero-temp-file sequential streaming only; random access returns an error.
    NativeStreaming,
    /// Decompress each `.DAT.bz2` segment once to a temporary file and serve random reads via LRU.
    SpillBacked {
        cache_dir: Option<PathBuf>,
        lru_budget_bytes: usize,
    },
    /// Prefer keeping decompressed `u16` segments in RAM up to `max_memory_bytes`, spilling overflow to disk.
    MemoryBounded {
        max_memory_bytes: usize,
        spill_dir: Option<PathBuf>,
    },
}

impl Default for BandStoreMode {
    fn default() -> Self {
        Self::Auto
    }
}

/// Runtime I/O and cache statistics for `BandStore`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct StoreStats {
    pub segments_decompressed: u64,
    pub bytes_spilled: u64,
    pub bytes_in_memory: u64,
    pub lru_hits: u64,
    pub lru_misses: u64,
}

#[derive(Default)]
struct AtomicStats {
    segments_decompressed: AtomicU64,
    bytes_spilled: AtomicU64,
    bytes_in_memory: AtomicUsize,
    lru_hits: AtomicU64,
    lru_misses: AtomicU64,
}

impl AtomicStats {
    fn snapshot(&self) -> StoreStats {
        StoreStats {
            segments_decompressed: self.segments_decompressed.load(Ordering::Relaxed),
            bytes_spilled: self.bytes_spilled.load(Ordering::Relaxed),
            bytes_in_memory: self.bytes_in_memory.load(Ordering::Relaxed) as u64,
            lru_hits: self.lru_hits.load(Ordering::Relaxed),
            lru_misses: self.lru_misses.load(Ordering::Relaxed),
        }
    }
}

enum SegmentBacking {
    RawDat {
        file: File,
        data_offset: u64,
        byte_order: ByteOrder,
    },
    SpillFile {
        _temp: NamedTempFile,
        file: File,
    },
    InMemory {
        data: Arc<[u16]>,
    },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct CacheKey {
    band: BandId,
    seg_idx: usize,
    block_idx: usize,
}

struct CacheEntry {
    data: Arc<[u16]>,
    last_used: u64,
}

struct BlockLruCache {
    budget_bytes: usize,
    used_bytes: usize,
    clock: u64,
    entries: HashMap<CacheKey, CacheEntry>,
    order: BTreeMap<u64, CacheKey>,
}

impl BlockLruCache {
    fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            clock: 0,
            entries: HashMap::new(),
            order: BTreeMap::new(),
        }
    }

    fn get(&mut self, key: CacheKey) -> Option<Arc<[u16]>> {
        let entry = self.entries.get_mut(&key)?;
        self.order.remove(&entry.last_used);
        self.clock += 1;
        entry.last_used = self.clock;
        self.order.insert(entry.last_used, key);
        Some(Arc::clone(&entry.data))
    }

    fn insert(&mut self, key: CacheKey, data: Arc<[u16]>) {
        let entry_bytes = data.len() * std::mem::size_of::<u16>();
        if entry_bytes > self.budget_bytes || self.budget_bytes == 0 {
            return;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.order.remove(&old.last_used);
            self.used_bytes -= old.data.len() * std::mem::size_of::<u16>();
        }
        while self.used_bytes + entry_bytes > self.budget_bytes {
            let Some((&oldest_ts, &oldest_key)) = self.order.iter().next() else {
                break;
            };
            self.order.remove(&oldest_ts);
            if let Some(evicted) = self.entries.remove(&oldest_key) {
                self.used_bytes -= evicted.data.len() * std::mem::size_of::<u16>();
            }
        }
        self.clock += 1;
        self.order.insert(self.clock, key);
        self.entries.insert(
            key,
            CacheEntry {
                data,
                last_used: self.clock,
            },
        );
        self.used_bytes += entry_bytes;
    }
}

/// Low-memory thread-safe band data store supporting both zero-temp-file streaming
/// and single-decompression random access across Himawari HSD segments.
pub struct BandStore {
    dataset: HsdDataset,
    mode: BandStoreMode,
    backings: HashMap<(BandId, usize), Mutex<Option<SegmentBacking>>>,
    lru: Mutex<BlockLruCache>,
    stats: AtomicStats,
}

impl BandStore {
    pub fn new(dataset: HsdDataset, mode: BandStoreMode) -> Self {
        let mut backings = HashMap::new();
        for (&band, segs) in dataset.bands() {
            for seg_idx in 0..segs.segments().len() {
                backings.insert((band, seg_idx), Mutex::new(None));
            }
        }
        let lru_budget = match &mode {
            BandStoreMode::Auto => DEFAULT_LRU_BUDGET_BYTES,
            BandStoreMode::NativeStreaming => 0,
            BandStoreMode::SpillBacked {
                lru_budget_bytes, ..
            } => *lru_budget_bytes,
            BandStoreMode::MemoryBounded {
                max_memory_bytes, ..
            } => (*max_memory_bytes / 4).min(DEFAULT_LRU_BUDGET_BYTES),
        };
        Self {
            dataset,
            mode,
            backings,
            lru: Mutex::new(BlockLruCache::new(lru_budget)),
            stats: AtomicStats::default(),
        }
    }

    #[inline]
    pub fn dataset(&self) -> &HsdDataset {
        &self.dataset
    }

    #[inline]
    pub fn mode(&self) -> &BandStoreMode {
        &self.mode
    }

    #[inline]
    pub fn stats(&self) -> StoreStats {
        self.stats.snapshot()
    }

    /// Open a zero-temp-file sequential strip iterator from north to south.
    /// Each yielded strip contains raw native-endian `u16` pixel counts in row-major order.
    pub fn stream_rows(&self, band: BandId, strip_rows: usize) -> Result<BandStripStream<'_>> {
        if strip_rows == 0 {
            return Err(SatrsError::Store("strip_rows must be > 0".to_string()));
        }
        let segs = self.dataset.band(band)?;
        segs.ensure_complete()?;
        Ok(BandStripStream {
            segs,
            strip_rows,
            seg_idx: 0,
            seg_reader: None,
            seg_rows_remaining: 0,
            seg_byte_order: segs.first_header().byte_order(),
            current_y: 0,
            raw_row_buf: vec![0u8; segs.width() * 2],
            out_buf: Vec::with_capacity(segs.width() * strip_rows),
        })
    }

    /// Read a contiguous horizontal row window `[start_row, start_row + row_count)`
    /// into `dst` (length must equal `width * row_count`).
    pub fn read_row_range(
        &self,
        band: BandId,
        start_row: usize,
        row_count: usize,
        dst: &mut [u16],
    ) -> Result<()> {
        let segs = self.dataset.band(band)?;
        segs.ensure_complete()?;
        let width = segs.width();
        self.read_rect(band, 0, start_row, width, row_count, dst)
    }

    /// Read an arbitrary rectangular window `[x..x+w, y..y+h]` into `dst`
    /// (row-major, length must equal `w * h`).
    pub fn read_rect(
        &self,
        band: BandId,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        dst: &mut [u16],
    ) -> Result<()> {
        if matches!(self.mode, BandStoreMode::NativeStreaming) {
            return Err(SatrsError::Store(
                "random access read_rect/read_row_range is disabled in NativeStreaming mode; use stream_rows or SpillBacked/MemoryBounded"
                    .to_string(),
            ));
        }

        let segs = self.dataset.band(band)?;
        segs.ensure_complete()?;
        let width = segs.width();
        let height = segs.height();

        if x.checked_add(w).is_none_or(|end| end > width)
            || y.checked_add(h).is_none_or(|end| end > height)
        {
            return Err(SatrsError::InvalidRect {
                band,
                x,
                y,
                w,
                h,
                width,
                height,
            });
        }
        let expected_len = w * h;
        if dst.len() != expected_len {
            return Err(SatrsError::Store(format!(
                "destination buffer length {} does not match {}x{} ({expected_len})",
                dst.len(),
                w,
                h
            )));
        }
        if expected_len == 0 {
            return Ok(());
        }

        let mut dst_row = 0usize;
        let end_y = y + h;

        for (seg_idx, seg) in segs.segments().iter().enumerate() {
            let seg_start = (seg.header.segment.first_line_no as usize) - 1;
            let seg_lines = seg.header.data.num_lines as usize;
            let seg_end = seg_start + seg_lines;

            if seg_end <= y || seg_start >= end_y {
                continue;
            }

            let overlap_start = y.max(seg_start);
            let overlap_end = end_y.min(seg_end);
            let local_start = overlap_start - seg_start;
            let local_end = overlap_end - seg_start;

            let backing_mutex = self
                .backings
                .get(&(band, seg_idx))
                .expect("backing slot registered for all segments");
            let mut guard = backing_mutex
                .lock()
                .map_err(|_| SatrsError::Store("segment backing mutex poisoned".to_string()))?;
            if guard.is_none() {
                *guard = Some(self.open_or_materialize_segment(seg, width, seg_lines)?);
            }
            let backing = guard.as_ref().expect("initialized above");

            match backing {
                SegmentBacking::InMemory { data } => {
                    for local_y in local_start..local_end {
                        let src_off = local_y * width + x;
                        let dst_off = dst_row * w;
                        dst[dst_off..dst_off + w].copy_from_slice(&data[src_off..src_off + w]);
                        dst_row += 1;
                    }
                }
                SegmentBacking::RawDat {
                    file,
                    data_offset,
                    byte_order,
                } => {
                    self.read_segment_rect_cached(
                        band,
                        seg_idx,
                        file,
                        *data_offset,
                        *byte_order,
                        width,
                        seg_lines,
                        x,
                        local_start,
                        w,
                        local_end - local_start,
                        &mut dst[dst_row * w..],
                    )?;
                    dst_row += local_end - local_start;
                }
                SegmentBacking::SpillFile { file, .. } => {
                    let native_bo = if cfg!(target_endian = "little") {
                        ByteOrder::LittleEndian
                    } else {
                        ByteOrder::BigEndian
                    };
                    self.read_segment_rect_cached(
                        band,
                        seg_idx,
                        file,
                        0,
                        native_bo,
                        width,
                        seg_lines,
                        x,
                        local_start,
                        w,
                        local_end - local_start,
                        &mut dst[dst_row * w..],
                    )?;
                    dst_row += local_end - local_start;
                }
            }
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn read_segment_rect_cached(
        &self,
        band: BandId,
        seg_idx: usize,
        file: &File,
        base_offset: u64,
        byte_order: ByteOrder,
        seg_width: usize,
        seg_lines: usize,
        x: usize,
        local_start: usize,
        w: usize,
        h: usize,
        dst: &mut [u16],
    ) -> Result<()> {
        let use_cache = self
            .lru
            .lock()
            .map(|c| c.budget_bytes > 0)
            .unwrap_or(false);

        if !use_cache {
            let mut raw_row = vec![0u8; w * 2];
            for row_i in 0..h {
                let ly = local_start + row_i;
                let off = base_offset + ((ly * seg_width + x) * 2) as u64;
                positioned_read_exact(file, off, &mut raw_row)?;
                let out_slice = &mut dst[row_i * w..(row_i + 1) * w];
                byte_order.decode_u16_slice(&raw_row, out_slice);
            }
            return Ok(());
        }

        let local_end = local_start + h;
        let first_block = local_start / CACHE_BLOCK_ROWS;
        let last_block = (local_end - 1) / CACHE_BLOCK_ROWS;
        let mut dst_row = 0usize;

        for block_idx in first_block..=last_block {
            let key = CacheKey {
                band,
                seg_idx,
                block_idx,
            };
            let block_data = {
                let mut lru = self
                    .lru
                    .lock()
                    .map_err(|_| SatrsError::Store("LRU mutex poisoned".to_string()))?;
                if let Some(hit) = lru.get(key) {
                    self.stats.lru_hits.fetch_add(1, Ordering::Relaxed);
                    Some(hit)
                } else {
                    self.stats.lru_misses.fetch_add(1, Ordering::Relaxed);
                    None
                }
            };

            let block_data = match block_data {
                Some(data) => data,
                None => {
                    let b_start = block_idx * CACHE_BLOCK_ROWS;
                    let b_rows = (seg_lines - b_start).min(CACHE_BLOCK_ROWS);
                    let pixel_count = seg_width * b_rows;
                    let mut raw = vec![0u8; pixel_count * 2];
                    let off = base_offset + ((b_start * seg_width) * 2) as u64;
                    positioned_read_exact(file, off, &mut raw)?;
                    let mut decoded = vec![0u16; pixel_count];
                    byte_order.decode_u16_slice(&raw, &mut decoded);
                    let arc: Arc<[u16]> = decoded.into();
                    if let Ok(mut lru) = self.lru.lock() {
                        lru.insert(key, Arc::clone(&arc));
                    }
                    arc
                }
            };

            let b_start = block_idx * CACHE_BLOCK_ROWS;
            let b_rows = (seg_lines - b_start).min(CACHE_BLOCK_ROWS);
            let b_end = b_start + b_rows;
            let copy_start = local_start.max(b_start);
            let copy_end = local_end.min(b_end);
            for ly in copy_start..copy_end {
                let src_off = (ly - b_start) * seg_width + x;
                let dst_off = dst_row * w;
                dst[dst_off..dst_off + w].copy_from_slice(&block_data[src_off..src_off + w]);
                dst_row += 1;
            }
        }

        Ok(())
    }

    fn open_or_materialize_segment(
        &self,
        seg: &HsdSegmentFile,
        width: usize,
        lines: usize,
    ) -> Result<SegmentBacking> {
        let data_offset = seg.header.data_offset() as u64;
        let byte_order = seg.header.byte_order();
        let data_bytes = (width * lines) * 2;

        if !seg.is_bzip2 {
            let file = File::open(&seg.path)?;
            return Ok(SegmentBacking::RawDat {
                file,
                data_offset,
                byte_order,
            });
        }

        // Compressed `.DAT.bz2`: decompress once into either RAM (MemoryBounded) or a temp file.
        if let BandStoreMode::MemoryBounded {
            max_memory_bytes,
            spill_dir,
        } = &self.mode
        {
            let cur = self.stats.bytes_in_memory.load(Ordering::Relaxed);
            if cur.saturating_add(data_bytes) <= *max_memory_bytes {
                let data = decompress_segment_to_memory(&seg.path, data_offset, byte_order, width * lines)?;
                self.stats
                    .segments_decompressed
                    .fetch_add(1, Ordering::Relaxed);
                self.stats
                    .bytes_in_memory
                    .fetch_add(data_bytes, Ordering::Relaxed);
                return Ok(SegmentBacking::InMemory { data });
            }
            return self.decompress_segment_to_spill(
                &seg.path,
                data_offset,
                byte_order,
                data_bytes,
                spill_dir.as_deref(),
            );
        }

        let cache_dir = match &self.mode {
            BandStoreMode::SpillBacked { cache_dir, .. } => cache_dir.as_deref(),
            _ => None,
        };
        self.decompress_segment_to_spill(&seg.path, data_offset, byte_order, data_bytes, cache_dir)
    }

    fn decompress_segment_to_spill(
        &self,
        path: &Path,
        data_offset: u64,
        byte_order: ByteOrder,
        expected_bytes: usize,
        cache_dir: Option<&Path>,
    ) -> Result<SegmentBacking> {
        let mut temp_builder = TempFileBuilder::new();
        temp_builder.prefix("satrs_seg_").suffix(".bin");
        let temp = match cache_dir {
            Some(dir) => {
                std::fs::create_dir_all(dir)?;
                temp_builder.tempfile_in(dir)?
            }
            None => temp_builder.tempfile()?,
        };

        let src_file = File::open(path)?;
        let mut decoder = MultiBzDecoder::new(BufReader::with_capacity(128 * 1024, src_file));
        skip_stream_bytes(&mut decoder, data_offset as usize)?;

        let needs_swap = (cfg!(target_endian = "little") && byte_order == ByteOrder::BigEndian)
            || (cfg!(target_endian = "big") && byte_order == ByteOrder::LittleEndian);

        let mut writer = BufWriter::with_capacity(256 * 1024, temp.reopen()?);
        let mut buf = vec![0u8; 256 * 1024];
        let mut remaining = expected_bytes;
        while remaining > 0 {
            let chunk = remaining.min(buf.len());
            decoder.read_exact(&mut buf[..chunk])?;
            if needs_swap {
                for pair in buf[..chunk].chunks_exact_mut(2) {
                    pair.swap(0, 1);
                }
            }
            writer.write_all(&buf[..chunk])?;
            remaining -= chunk;
        }
        writer.flush()?;
        drop(writer);

        let read_file = temp.reopen()?;
        self.stats
            .segments_decompressed
            .fetch_add(1, Ordering::Relaxed);
        self.stats
            .bytes_spilled
            .fetch_add(expected_bytes as u64, Ordering::Relaxed);

        Ok(SegmentBacking::SpillFile {
            _temp: temp,
            file: read_file,
        })
    }
}

fn decompress_segment_to_memory(
    path: &Path,
    data_offset: u64,
    byte_order: ByteOrder,
    pixel_count: usize,
) -> Result<Arc<[u16]>> {
    let src_file = File::open(path)?;
    let mut decoder = MultiBzDecoder::new(BufReader::with_capacity(128 * 1024, src_file));
    skip_stream_bytes(&mut decoder, data_offset as usize)?;

    let mut out = vec![0u16; pixel_count];
    let mut raw = vec![0u8; 256 * 1024];
    let mut written = 0usize;
    while written < pixel_count {
        let pixels_this = (pixel_count - written).min(raw.len() / 2);
        let bytes_this = pixels_this * 2;
        decoder.read_exact(&mut raw[..bytes_this])?;
        byte_order.decode_u16_slice(&raw[..bytes_this], &mut out[written..written + pixels_this]);
        written += pixels_this;
    }
    Ok(out.into())
}

fn skip_stream_bytes<R: Read>(reader: &mut R, mut count: usize) -> Result<()> {
    let mut scratch = [0u8; 4096];
    while count > 0 {
        let chunk = count.min(scratch.len());
        reader.read_exact(&mut scratch[..chunk])?;
        count -= chunk;
    }
    Ok(())
}

/// Zero-temp-file sequential strip reader across all segments of a band.
pub struct BandStripStream<'a> {
    segs: &'a BandSegments,
    strip_rows: usize,
    seg_idx: usize,
    seg_reader: Option<Box<dyn Read>>,
    seg_rows_remaining: usize,
    seg_byte_order: ByteOrder,
    current_y: usize,
    raw_row_buf: Vec<u8>,
    out_buf: Vec<u16>,
}

/// A borrowed strip yielded by `BandStripStream::next_strip`.
pub struct StripRef<'a> {
    pub start_row: usize,
    pub rows: usize,
    pub width: usize,
    pub counts: &'a [u16],
}

impl<'a> BandStripStream<'a> {
    #[inline]
    pub fn width(&self) -> usize {
        self.segs.width()
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.segs.height()
    }

    /// Read the next horizontal strip into the internal reusable buffer.
    /// Returns `Ok(None)` when all rows of the band have been consumed.
    pub fn next_strip(&mut self) -> Result<Option<StripRef<'_>>> {
        let width = self.segs.width();
        let height = self.segs.height();
        if self.current_y >= height {
            return Ok(None);
        }

        let start_row = self.current_y;
        let rows_to_read = (height - start_row).min(self.strip_rows);
        self.out_buf.resize(width * rows_to_read, 0);

        for r in 0..rows_to_read {
            while self.seg_rows_remaining == 0 {
                // Close previous segment decoder immediately before opening the next one.
                self.seg_reader = None;
                let Some(seg) = self.segs.segments().get(self.seg_idx) else {
                    return Err(SatrsError::Store(format!(
                        "unexpected end of segments for {} at row {}",
                        self.segs.band(),
                        start_row + r
                    )));
                };
                self.seg_idx += 1;
                let mut file = File::open(&seg.path)?;
                let data_offset = seg.header.data_offset();
                let reader: Box<dyn Read> = if seg.is_bzip2 {
                    let mut dec = MultiBzDecoder::new(BufReader::with_capacity(128 * 1024, file));
                    skip_stream_bytes(&mut dec, data_offset)?;
                    Box::new(dec)
                } else {
                    file.seek(SeekFrom::Start(data_offset as u64))?;
                    Box::new(BufReader::with_capacity(128 * 1024, file))
                };
                self.seg_reader = Some(reader);
                self.seg_rows_remaining = seg.header.data.num_lines as usize;
                self.seg_byte_order = seg.header.byte_order();
            }

            let reader = self.seg_reader.as_mut().expect("segment reader open");
            reader.read_exact(&mut self.raw_row_buf)?;
            let dst = &mut self.out_buf[r * width..(r + 1) * width];
            self.seg_byte_order.decode_u16_slice(&self.raw_row_buf, dst);
            self.seg_rows_remaining -= 1;
        }

        self.current_y += rows_to_read;
        Ok(Some(StripRef {
            start_row,
            rows: rows_to_read,
            width,
            counts: &self.out_buf,
        }))
    }
}

#[cfg(windows)]
fn positioned_read_exact(file: &File, offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    let mut pos = offset;
    while !buf.is_empty() {
        let n = file.seek_read(buf, pos)?;
        if n == 0 {
            return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof));
        }
        pos += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(unix)]
fn positioned_read_exact(file: &File, offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let mut pos = offset;
    while !buf.is_empty() {
        let n = file.read_at(buf, pos)?;
        if n == 0 {
            return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof));
        }
        pos += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(not(any(windows, unix)))]
fn positioned_read_exact(file: &File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    let mut f = file.try_clone()?;
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(buf)
}
