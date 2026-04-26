//! MJPEG-AVI writer that mirrors the Python `Recording` class.

use std::fs::{self, File};
use std::io::{self, Seek, SeekFrom, Write};

use image::codecs::jpeg::JpegEncoder;
use image::RgbImage;
use tracing::info;

/// Writes RGB frames as MJPEG inside an AVI container (one `.avi` file per session).
pub struct Recording {
    file: File,
    width: u32,
    height: u32,
    frame_count: u32,
    /// (file offset, compressed size) for each `00dc` chunk, used to build idx1.
    index: Vec<(u32, u32)>,
    /// Byte offset where the `movi` LIST data starts (points to the four-CC "movi").
    movi_start: u64,
}

impl Recording {
    /// Open a new timestamped AVI file inside `recordings/` and write the AVI header skeleton.
    pub fn new(width: u32, height: u32, fps: u32) -> io::Result<Self> {
        fs::create_dir_all("recordings")?;
        let ts = chrono_utc_filename();
        let path = format!("recordings/{ts}.avi");
        info!("Recording to {}", path);
        let mut file = File::create(&path)?;

        // ---- Write placeholder AVI header ----
        // Total sizes are patched in Drop; write zeros for now.
        write_riff_header(&mut file, width, height, fps)?;

        let movi_start = file.stream_position()?;
        // LIST "movi" with placeholder size
        file.write_all(b"LIST")?;
        file.write_all(&0u32.to_le_bytes())?; // patched in Drop
        file.write_all(b"movi")?;

        Ok(Self { file, width, height, frame_count: 0, index: Vec::new(), movi_start })
    }

    /// Encode `rgb_frame` as JPEG and append it as a `00dc` chunk in the movi list.
    pub fn write(&mut self, rgb_frame: &RgbImage) {
        if let Err(e) = self.write_frame(rgb_frame) {
            tracing::warn!("Recording::write failed: {e}");
        }
    }

    fn write_frame(&mut self, rgb_frame: &RgbImage) -> io::Result<()> {
        // JPEG-encode the frame.
        let mut jpeg_buf: Vec<u8> = Vec::with_capacity((self.width * self.height * 3) as usize);
        JpegEncoder::new_with_quality(&mut jpeg_buf, 85)
            .encode_image(rgb_frame)
            .map_err(|e| io::Error::other(e.to_string()))?;

        let chunk_data_size = jpeg_buf.len() as u32;
        // Record offset of this chunk (relative to movi list start, as idx1 requires).
        let chunk_offset = (self.file.stream_position()? - self.movi_start - 4) as u32;
        self.index.push((chunk_offset, chunk_data_size));

        // Write 00dc chunk: fourcc + size + data (+ 1-byte pad if odd length).
        self.file.write_all(b"00dc")?;
        self.file.write_all(&chunk_data_size.to_le_bytes())?;
        self.file.write_all(&jpeg_buf)?;
        if !chunk_data_size.is_multiple_of(2) {
            self.file.write_all(&[0u8])?;
        }
        self.frame_count += 1;
        Ok(())
    }

    fn finalize(&mut self) -> io::Result<()> {
        // Patch movi LIST size.
        let eof = self.file.stream_position()?;
        let movi_list_size = (eof - self.movi_start - 8) as u32; // excludes "LIST" + size field
        self.file.seek(SeekFrom::Start(self.movi_start + 4))?;
        self.file.write_all(&movi_list_size.to_le_bytes())?;
        self.file.seek(SeekFrom::Start(eof))?;

        // Write idx1 index.
        let idx1_data_size = (self.index.len() as u32) * 16;
        self.file.write_all(b"idx1")?;
        self.file.write_all(&idx1_data_size.to_le_bytes())?;
        for &(offset, size) in &self.index {
            self.file.write_all(b"00dc")?;
            self.file.write_all(&0x10u32.to_le_bytes())?; // AVIIF_KEYFRAME
            self.file.write_all(&offset.to_le_bytes())?;
            self.file.write_all(&size.to_le_bytes())?;
        }

        // Patch top-level RIFF size.
        let final_eof = self.file.stream_position()?;
        let riff_size = (final_eof - 8) as u32;
        self.file.seek(SeekFrom::Start(4))?;
        self.file.write_all(&riff_size.to_le_bytes())?;

        // Patch avih frame count (at offset 32 inside the RIFF chunk = byte 40).
        self.file.seek(SeekFrom::Start(AVIH_FRAME_COUNT_OFFSET))?;
        self.file.write_all(&self.frame_count.to_le_bytes())?;

        // Patch strh dwLength (stream frame count) at its offset.
        self.file.seek(SeekFrom::Start(STRH_LENGTH_OFFSET))?;
        self.file.write_all(&self.frame_count.to_le_bytes())?;

        self.file.flush()?;
        Ok(())
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        if let Err(e) = self.finalize() {
            tracing::warn!("Recording::finalize failed: {e}");
        }
    }
}

// ---- AVI binary layout constants ----

// Byte offset inside the file where `avih.dwTotalFrames` lives.
// Layout: "RIFF"(4) + riff_size(4) + "AVI "(4) + "LIST"(4) + hdrl_size(4) + "hdrl"(4)
//         + "avih"(4) + avih_size(4) = 32 bytes before the avih payload.
// avih layout: dwMicroSecPerFrame(4) + dwMaxBytesPerSec(4) + dwPaddingGranularity(4)
//              + dwFlags(4) + dwTotalFrames(4) → offset 32 + 16 = 48
const AVIH_FRAME_COUNT_OFFSET: u64 = 48;

// strh starts right after avih: avih ends at 32 + 8 + 56 = 96.
// LIST "strl" header: "LIST"(4) + size(4) + "strl"(4) = 12 bytes → strh at 96 + 12 = 108.
// "strh"(4) + size(4) = 8 → strh payload at 116.
// strh layout: fccType(4) + fccHandler(4) + dwFlags(4) + wPriority(2) + wLanguage(2)
//              + dwInitialFrames(4) + dwScale(4) + dwRate(4) + dwStart(4) + dwLength(4)
//              → offset 116 + 36 = 152
const STRH_LENGTH_OFFSET: u64 = 152;

/// Write the fixed AVI RIFF header with placeholder sizes for fields patched in `finalize`.
fn write_riff_header(w: &mut impl Write, width: u32, height: u32, fps: u32) -> io::Result<()> {
    let us_per_frame: u32 = 1_000_000u32.checked_div(fps).unwrap_or(33_333);

    // RIFF header — size patched in finalize
    w.write_all(b"RIFF")?;
    w.write_all(&0u32.to_le_bytes())?;
    w.write_all(b"AVI ")?;

    // LIST "hdrl" — compute size: 4 ("hdrl") + 8+56 (avih) + 12 + 8+56 (strh) + 8+40 (strf) = 192
    let hdrl_size: u32 = 4 + 8 + 56 + 12 + 8 + 56 + 8 + 40;
    w.write_all(b"LIST")?;
    w.write_all(&hdrl_size.to_le_bytes())?;
    w.write_all(b"hdrl")?;

    // avih (56 bytes)
    w.write_all(b"avih")?;
    w.write_all(&56u32.to_le_bytes())?;
    w.write_all(&us_per_frame.to_le_bytes())?;   // dwMicroSecPerFrame
    w.write_all(&0u32.to_le_bytes())?;            // dwMaxBytesPerSec (0 = unknown)
    w.write_all(&0u32.to_le_bytes())?;            // dwPaddingGranularity
    w.write_all(&0x00000910u32.to_le_bytes())?;   // dwFlags: AVIF_HASINDEX | AVIF_ISINTERLEAVED
    w.write_all(&0u32.to_le_bytes())?;            // dwTotalFrames (patched in finalize)
    w.write_all(&0u32.to_le_bytes())?;            // dwInitialFrames
    w.write_all(&1u32.to_le_bytes())?;            // dwStreams
    w.write_all(&0u32.to_le_bytes())?;            // dwSuggestedBufferSize
    w.write_all(&width.to_le_bytes())?;           // dwWidth
    w.write_all(&height.to_le_bytes())?;          // dwHeight
    w.write_all(&[0u8; 16])?;                     // dwReserved[4]

    // LIST "strl" (4 + 8+56 (strh) + 8+40 (strf) = 116)
    let strl_size: u32 = 4 + 8 + 56 + 8 + 40;
    w.write_all(b"LIST")?;
    w.write_all(&strl_size.to_le_bytes())?;
    w.write_all(b"strl")?;

    // strh (56 bytes)
    w.write_all(b"strh")?;
    w.write_all(&56u32.to_le_bytes())?;
    w.write_all(b"vids")?;                        // fccType
    w.write_all(b"MJPG")?;                        // fccHandler
    w.write_all(&0u32.to_le_bytes())?;            // dwFlags
    w.write_all(&0u16.to_le_bytes())?;            // wPriority
    w.write_all(&0u16.to_le_bytes())?;            // wLanguage
    w.write_all(&0u32.to_le_bytes())?;            // dwInitialFrames
    w.write_all(&1u32.to_le_bytes())?;            // dwScale
    w.write_all(&fps.to_le_bytes())?;             // dwRate
    w.write_all(&0u32.to_le_bytes())?;            // dwStart
    w.write_all(&0u32.to_le_bytes())?;            // dwLength (patched in finalize)
    w.write_all(&0u32.to_le_bytes())?;            // dwSuggestedBufferSize
    w.write_all(&0xFFFF_FFFFu32.to_le_bytes())?;  // dwQuality (-1 = default)
    w.write_all(&0u32.to_le_bytes())?;            // dwSampleSize
    // rcFrame: left(2) top(2) right(2) bottom(2)
    w.write_all(&0u16.to_le_bytes())?;
    w.write_all(&0u16.to_le_bytes())?;
    w.write_all(&(width as u16).to_le_bytes())?;
    w.write_all(&(height as u16).to_le_bytes())?;
    // padding to reach 56 bytes: fccType(4)+fccHandler(4)+dwFlags(4)+wPriority(2)+wLanguage(2)
    // +dwInitialFrames(4)+dwScale(4)+dwRate(4)+dwStart(4)+dwLength(4)+dwSuggestedBufferSize(4)
    // +dwQuality(4)+dwSampleSize(4)+rcFrame(8) = 56 — already 56 bytes, no pad needed.

    // strf = BITMAPINFOHEADER (40 bytes)
    w.write_all(b"strf")?;
    w.write_all(&40u32.to_le_bytes())?;
    w.write_all(&40u32.to_le_bytes())?;           // biSize
    w.write_all(&(width as i32).to_le_bytes())?;  // biWidth
    w.write_all(&(height as i32).to_le_bytes())?; // biHeight
    w.write_all(&1u16.to_le_bytes())?;            // biPlanes
    w.write_all(&24u16.to_le_bytes())?;           // biBitCount
    w.write_all(b"MJPG")?;                        // biCompression
    w.write_all(&(width * height * 3).to_le_bytes())?; // biSizeImage
    w.write_all(&0u32.to_le_bytes())?;            // biXPelsPerMeter
    w.write_all(&0u32.to_le_bytes())?;            // biYPelsPerMeter
    w.write_all(&0u32.to_le_bytes())?;            // biClrUsed
    w.write_all(&0u32.to_le_bytes())?;            // biClrImportant

    Ok(())
}

fn chrono_utc_filename() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let (y, mo, d, h, mi, s) = secs_to_utc(secs);
    format!("{y:04}{mo:02}{d:02}_{h:02}{mi:02}{s:02}")
}

fn secs_to_utc(secs: u64) -> (u32, u32, u32, u32, u32, u32) {
    let s = (secs % 60) as u32;
    let m = ((secs / 60) % 60) as u32;
    let h = ((secs / 3600) % 24) as u32;
    let days = secs / 86400;
    let (y, mo, d) = days_to_ymd(days);
    (y, mo, d, h, m, s)
}

fn days_to_ymd(mut days: u64) -> (u32, u32, u32) {
    let mut y = 1970u32;
    loop {
        let dy = if is_leap(y) { 366 } else { 365 };
        if days < dy { break; }
        days -= dy;
        y += 1;
    }
    let months = if is_leap(y) { [31,29,31,30,31,30,31,31,30,31,30,31] } else { [31,28,31,30,31,30,31,31,30,31,30,31] };
    let mut mo = 0usize;
    for &dim in &months {
        if days < dim { break; }
        days -= dim;
        mo += 1;
    }
    (y, (mo + 1) as u32, (days + 1) as u32)
}

fn is_leap(y: u32) -> bool { (y.is_multiple_of(4) && !y.is_multiple_of(100)) || y.is_multiple_of(400) }

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_recording_writes_valid_avi_file() {
        let _dir = TempDir::new().unwrap();
        // We must write into `recordings/` inside the current dir, so create a small helper
        // that uses a temp dir by overriding cwd is not practical; instead create the dir and
        // clean up manually.
        std::fs::create_dir_all("recordings").unwrap();
        let mut rec = Recording::new(8, 8, 30).unwrap();
        for _ in 0..3 {
            let img = RgbImage::from_pixel(8, 8, image::Rgb([128u8, 64u8, 32u8]));
            rec.write(&img);
        }
        // Drop finalizes the file.
        drop(rec);

        // Find the most recently created file.
        let entries: Vec<_> = std::fs::read_dir("recordings").unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("avi"))
            .collect();
        assert!(!entries.is_empty(), "no .avi files found in recordings/");
        let path = entries.iter().max_by_key(|e| e.metadata().unwrap().modified().unwrap()).unwrap().path();

        let data = std::fs::read(&path).unwrap();
        assert!(data.len() > 100, "file is too small");
        assert_eq!(&data[0..4], b"RIFF", "file does not start with RIFF magic");
        assert_eq!(&data[8..12], b"AVI ", "RIFF type is not AVI");
    }
}
