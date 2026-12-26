//! Camera capture with latest-frame-only overwriting slot, Media Foundation backend,
//! unplug/busy handling, and deterministic ReplaySource for tests.

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Mutex};

/// Raw RGB24 camera frame held strictly in memory (never written to disk).
#[derive(Debug, Clone)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub t_ms: u64,
    /// Tightly packed RGB24 bytes (`width * height * 3`).
    pub rgb: Vec<u8>,
}

impl Frame {
    pub fn solid(width: u32, height: u32, t_ms: u64, r: u8, g: u8, b: u8) -> Self {
        let mut rgb = vec![0u8; (width as usize) * (height as usize) * 3];
        for px in rgb.as_chunks_mut::<3>().0 {
            px[0] = r;
            px[1] = g;
            px[2] = b;
        }
        Self {
            width,
            height,
            t_ms,
            rgb,
        }
    }

    /// Mean luma and standard deviation across a strided sample of the frame.
    /// Used to detect blocked camera lenses (HF-13) with negligible CPU cost.
    pub fn luma_mean_std(&self) -> (f32, f32) {
        if self.rgb.len() < 3 {
            return (0.0, 0.0);
        }
        let step = ((self.width as usize * self.height as usize) / 2048).max(1);
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut count = 0usize;
        let mut idx = 0usize;
        while idx + 2 < self.rgb.len() {
            let l = 0.299 * self.rgb[idx] as f64
                + 0.587 * self.rgb[idx + 1] as f64
                + 0.114 * self.rgb[idx + 2] as f64;
            sum += l;
            sum_sq += l * l;
            count += 1;
            idx += step * 3;
        }
        if count == 0 {
            return (0.0, 0.0);
        }
        let mean = sum / count as f64;
        let var = (sum_sq / count as f64 - mean * mean).max(0.0);
        (mean as f32, var.sqrt() as f32)
    }

    /// Returns true if the camera lens appears completely covered or flat dark (HF-13).
    pub fn is_lens_blocked(&self) -> bool {
        let (mean, std) = self.luma_mean_std();
        mean < 12.0 && std < 5.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptureError {
    NoCamera,
    Busy,
    Disconnected,
    Failed(String),
}

impl fmt::Display for CaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCamera => write!(f, "No camera found"),
            Self::Busy => write!(f, "Camera is in use by another app"),
            Self::Disconnected => write!(f, "Camera disconnected"),
            Self::Failed(s) => write!(f, "Camera error: {s}"),
        }
    }
}

impl std::error::Error for CaptureError {}

/// Abstract camera or test-replay frame producer.
pub trait FrameSource {
    fn read_latest(&mut self) -> Result<Option<Frame>, CaptureError>;
    fn is_open(&self) -> bool;
    fn close(&mut self);
}

/// Overwriting single-frame slot (latest frame only; never queues old frames).
/// Reuses buffer capacity via swap to guarantee flat memory usage.
#[derive(Clone, Default)]
pub struct LatestFrameSlot {
    inner: Arc<Mutex<Option<Frame>>>,
}

impl LatestFrameSlot {
    pub fn new() -> Self {
        Self::default()
    }

    /// Store `frame`, overwriting any unread older frame and returning its buffer for reuse.
    pub fn publish(&self, frame: Frame) -> Option<Frame> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.replace(frame)
    }

    /// Take the latest frame if one is available.
    pub fn take(&self) -> Option<Frame> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.take()
    }

    pub fn clear(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }
}

/// Deterministic in-memory replay source for unit tests and offline verification.
pub struct ReplaySource {
    frames: VecDeque<Result<Frame, CaptureError>>,
    open: bool,
}

impl ReplaySource {
    pub fn new(frames: Vec<Frame>) -> Self {
        Self {
            frames: frames.into_iter().map(Ok).collect(),
            open: true,
        }
    }

    pub fn from_results(items: Vec<Result<Frame, CaptureError>>) -> Self {
        Self {
            frames: items.into_iter().collect(),
            open: true,
        }
    }
}

impl FrameSource for ReplaySource {
    fn read_latest(&mut self) -> Result<Option<Frame>, CaptureError> {
        if !self.open {
            return Ok(None);
        }
        match self.frames.pop_front() {
            Some(Ok(f)) => Ok(Some(f)),
            Some(Err(e)) => Err(e),
            None => Ok(None),
        }
    }

    fn is_open(&self) -> bool {
        self.open
    }

    fn close(&mut self) {
        self.open = false;
        self.frames.clear();
    }
}

/// Windows Media Foundation camera backend (1280x720 preferred, 640x480 fallback).
#[cfg(windows)]
pub mod mf_camera {
    use super::{CaptureError, Frame, FrameSource};
    use std::ptr;
    use std::time::Instant;
    use windows::Win32::Media::MediaFoundation::{
        IMFAttributes, IMFMediaBuffer, IMFMediaSource, IMFSourceReader,
        MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID,
        MF_MT_DEFAULT_STRIDE, MF_MT_FRAME_SIZE, MF_MT_SUBTYPE, MF_READWRITE_DISABLE_CONVERTERS,
        MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, MF_SOURCE_READER_FIRST_VIDEO_STREAM,
        MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED, MF_SOURCE_READERF_ERROR,
        MF_SOURCE_READERF_STREAMTICK, MF_VERSION, MFCreateAttributes, MFCreateMediaType,
        MFCreateSourceReaderFromMediaSource, MFEnumDeviceSources, MFSTARTUP_FULL, MFShutdown,
        MFStartup, MFVideoFormat_NV12, MFVideoFormat_RGB32, MFVideoFormat_YUY2,
    };
    use windows::Win32::System::Com::{
        COINIT_MULTITHREADED, CoInitializeEx, CoTaskMemFree, CoUninitialize,
    };
    use windows::core::{GUID, Interface};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum PixelFmt {
        Rgb32,
        Yuy2,
        Nv12,
    }

    pub struct MediaFoundationCamera {
        reader: Option<IMFSourceReader>,
        width: u32,
        height: u32,
        stride: i32,
        fmt: PixelFmt,
        epoch: Instant,
        com_initialized: bool,
        mf_started: bool,
        reusable_rgb: Vec<u8>,
    }

    impl MediaFoundationCamera {
        pub fn open_default() -> Result<Self, CaptureError> {
            let mut cam = Self {
                reader: None,
                width: 0,
                height: 0,
                stride: 0,
                fmt: PixelFmt::Rgb32,
                epoch: Instant::now(),
                com_initialized: false,
                mf_started: false,
                reusable_rgb: Vec::new(),
            };
            cam.connect()?;
            Ok(cam)
        }

        fn refresh_format(&mut self, reader: &IMFSourceReader) -> Result<(), CaptureError> {
            unsafe {
                let current = reader
                    .GetCurrentMediaType(MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32)
                    .map_err(|e| CaptureError::Failed(format!("GetCurrentMediaType: {e}")))?;
                let packed = current
                    .GetUINT64(&MF_MT_FRAME_SIZE)
                    .map_err(|e| CaptureError::Failed(format!("MF_MT_FRAME_SIZE: {e}")))?;
                self.width = (packed >> 32) as u32;
                self.height = (packed & 0xFFFF_FFFF) as u32;

                let subtype: GUID = current
                    .GetGUID(&MF_MT_SUBTYPE)
                    .unwrap_or(MFVideoFormat_RGB32);
                self.fmt = if subtype == MFVideoFormat_RGB32 {
                    PixelFmt::Rgb32
                } else if subtype == MFVideoFormat_YUY2 {
                    PixelFmt::Yuy2
                } else if subtype == MFVideoFormat_NV12 {
                    PixelFmt::Nv12
                } else {
                    return Err(CaptureError::Failed(format!(
                        "unsupported webcam subtype: {subtype:?}"
                    )));
                };

                let default_stride = match self.fmt {
                    PixelFmt::Rgb32 => (self.width * 4) as i32,
                    PixelFmt::Yuy2 => (self.width * 2) as i32,
                    PixelFmt::Nv12 => self.width as i32,
                };
                // Negative stride indicates bottom-up RGB32 (common on Windows webcams).
                let raw_stride = current
                    .GetUINT32(&MF_MT_DEFAULT_STRIDE)
                    .map(|v| v as i32)
                    .unwrap_or(default_stride);
                self.stride = if raw_stride == 0 {
                    default_stride
                } else {
                    raw_stride
                };
                self.reusable_rgb
                    .resize((self.width as usize) * (self.height as usize) * 3, 0);
                Ok(())
            }
        }

        pub fn format_info(&self) -> String {
            format!(
                "{}x{} {:?} stride={}",
                self.width, self.height, self.fmt, self.stride
            )
        }

        pub fn reconnect(&mut self) -> Result<(), CaptureError> {
            self.reader = None;
            self.connect()
        }

        pub fn resolution(&self) -> (u32, u32) {
            (self.width, self.height)
        }

        fn connect(&mut self) -> Result<(), CaptureError> {
            unsafe {
                if !self.com_initialized {
                    let hr = CoInitializeEx(None, COINIT_MULTITHREADED);
                    if hr.is_ok() {
                        self.com_initialized = true;
                    }
                }
                if !self.mf_started {
                    MFStartup(MF_VERSION, MFSTARTUP_FULL)
                        .map_err(|e| CaptureError::Failed(format!("MFStartup: {e}")))?;
                    self.mf_started = true;
                }

                let mut attrs: Option<IMFAttributes> = None;
                MFCreateAttributes(&mut attrs, 1)
                    .map_err(|e| CaptureError::Failed(format!("MFCreateAttributes: {e}")))?;
                let attrs = attrs.ok_or_else(|| CaptureError::Failed("null attributes".into()))?;
                attrs
                    .SetGUID(
                        &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,
                        &MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID,
                    )
                    .map_err(|e| CaptureError::Failed(format!("SetGUID: {e}")))?;

                let mut devices = ptr::null_mut();
                let mut count: u32 = 0;
                MFEnumDeviceSources(&attrs, &mut devices, &mut count)
                    .map_err(|e| CaptureError::Failed(format!("MFEnumDeviceSources: {e}")))?;

                if count == 0 || devices.is_null() {
                    if !devices.is_null() {
                        CoTaskMemFree(Some(devices.cast()));
                    }
                    return Err(CaptureError::NoCamera);
                }

                let slice = std::slice::from_raw_parts(devices, count as usize);
                let first = slice[0].clone();
                for dev in slice.iter().skip(1) {
                    drop(dev.clone());
                }
                let activate = first.ok_or(CaptureError::NoCamera)?;
                let source_res: windows::core::Result<IMFMediaSource> = activate.ActivateObject();
                drop(activate);
                CoTaskMemFree(Some(devices.cast()));

                let source = match source_res {
                    Ok(s) => s,
                    Err(e) => {
                        let code = e.code().0 as u32;
                        if code == 0xC00D_3E8E || code == 0x8007_0020 {
                            return Err(CaptureError::Busy);
                        }
                        return Err(CaptureError::Failed(format!("ActivateObject: {e}")));
                    }
                };

                let mut reader_attrs: Option<IMFAttributes> = None;
                MFCreateAttributes(&mut reader_attrs, 2)
                    .map_err(|e| CaptureError::Failed(format!("reader attrs: {e}")))?;
                if let Some(ra) = reader_attrs.as_ref() {
                    // Enable video processing so YUY2/NV12/MJPG webcams convert reliably to RGB32.
                    let _ = ra.SetUINT32(&MF_READWRITE_DISABLE_CONVERTERS, 0);
                    let _ = ra.SetUINT32(&MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, 1);
                }
                let reader = MFCreateSourceReaderFromMediaSource(&source, reader_attrs.as_ref())
                    .map_err(|e| CaptureError::Failed(format!("CreateSourceReader: {e}")))?;

                // Prefer RGB32 (with MF video processor), then fall back to native YUY2/NV12.
                let mut chosen = false;
                for (w, h) in [(1280u32, 720u32), (640u32, 480u32)] {
                    if let Ok(mt) = MFCreateMediaType() {
                        let _ = mt.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_RGB32);
                        let packed = ((w as u64) << 32) | (h as u64);
                        let _ = mt.SetUINT64(&MF_MT_FRAME_SIZE, packed);
                        if reader
                            .SetCurrentMediaType(
                                MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32,
                                None,
                                &mt,
                            )
                            .is_ok()
                        {
                            chosen = true;
                            break;
                        }
                    }
                }
                if !chosen {
                    for subtype in [MFVideoFormat_RGB32, MFVideoFormat_YUY2, MFVideoFormat_NV12] {
                        if let Ok(mt) = MFCreateMediaType() {
                            let _ = mt.SetGUID(&MF_MT_SUBTYPE, &subtype);
                            if reader
                                .SetCurrentMediaType(
                                    MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32,
                                    None,
                                    &mt,
                                )
                                .is_ok()
                            {
                                break;
                            }
                        }
                    }
                }

                self.refresh_format(&reader)?;
                self.reader = Some(reader);
                self.epoch = Instant::now();
                Ok(())
            }
        }
    }

    impl FrameSource for MediaFoundationCamera {
        fn read_latest(&mut self) -> Result<Option<Frame>, CaptureError> {
            let Some(reader) = self.reader.clone() else {
                return Err(CaptureError::Disconnected);
            };
            unsafe {
                let mut stream_index = 0u32;
                let mut flags = 0u32;
                let mut timestamp = 0i64;
                let mut sample = None;
                let hr = reader.ReadSample(
                    MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32,
                    0,
                    Some(&mut stream_index),
                    Some(&mut flags),
                    Some(&mut timestamp),
                    Some(&mut sample),
                );
                if hr.is_err() || (flags & MF_SOURCE_READERF_ERROR.0 as u32) != 0 {
                    self.reader = None;
                    return Err(CaptureError::Disconnected);
                }
                if (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.0 as u32) != 0 {
                    let _ = self.refresh_format(&reader);
                }
                if (flags & MF_SOURCE_READERF_STREAMTICK.0 as u32) != 0 {
                    return Ok(None);
                }
                let Some(sample) = sample else {
                    return Ok(None);
                };
                let buffer: IMFMediaBuffer = sample
                    .ConvertToContiguousBuffer()
                    .map_err(|e| CaptureError::Failed(format!("ConvertToContiguousBuffer: {e}")))?;
                let mut data_ptr = ptr::null_mut();
                let mut max_len = 0u32;
                let mut cur_len = 0u32;
                buffer
                    .Lock(&mut data_ptr, Some(&mut max_len), Some(&mut cur_len))
                    .map_err(|e| CaptureError::Failed(format!("buffer Lock: {e}")))?;

                let w = self.width as usize;
                let h = self.height as usize;
                let row_stride = self.stride.unsigned_abs() as usize;
                let bottom_up = self.stride < 0;
                let mut ok = false;
                if !data_ptr.is_null() && w > 0 && h > 0 {
                    let src = std::slice::from_raw_parts(data_ptr, cur_len as usize);
                    if self.reusable_rgb.len() != w * h * 3 {
                        self.reusable_rgb.resize(w * h * 3, 0);
                    }
                    match self.fmt {
                        PixelFmt::Rgb32 if row_stride >= w * 4 && src.len() >= row_stride * h => {
                            for y in 0..h {
                                let src_y = if bottom_up { h - 1 - y } else { y };
                                let row = &src[src_y * row_stride..src_y * row_stride + w * 4];
                                let dst_row = &mut self.reusable_rgb[y * w * 3..(y + 1) * w * 3];
                                for (dst, bgra) in dst_row
                                    .as_chunks_mut::<3>()
                                    .0
                                    .iter_mut()
                                    .zip(row.as_chunks::<4>().0.iter())
                                {
                                    dst[0] = bgra[2];
                                    dst[1] = bgra[1];
                                    dst[2] = bgra[0];
                                }
                            }
                            ok = true;
                        }
                        PixelFmt::Yuy2 if row_stride >= w * 2 && src.len() >= row_stride * h => {
                            for y in 0..h {
                                let row = &src[y * row_stride..y * row_stride + w * 2];
                                let dst_row = &mut self.reusable_rgb[y * w * 3..(y + 1) * w * 3];
                                for (pair_idx, yuv) in row.as_chunks::<4>().0.iter().enumerate() {
                                    let u = yuv[1] as f32 - 128.0;
                                    let v = yuv[3] as f32 - 128.0;
                                    for (k, &yy) in [yuv[0], yuv[2]].iter().enumerate() {
                                        let fy = yy as f32;
                                        let r = (fy + 1.402 * v).clamp(0.0, 255.0) as u8;
                                        let g = (fy - 0.344136 * u - 0.714136 * v).clamp(0.0, 255.0)
                                            as u8;
                                        let b = (fy + 1.772 * u).clamp(0.0, 255.0) as u8;
                                        let o = (pair_idx * 2 + k) * 3;
                                        if o + 2 < dst_row.len() {
                                            dst_row[o] = r;
                                            dst_row[o + 1] = g;
                                            dst_row[o + 2] = b;
                                        }
                                    }
                                }
                            }
                            ok = true;
                        }
                        PixelFmt::Nv12
                            if row_stride >= w && src.len() >= row_stride * h * 3 / 2 =>
                        {
                            let uv_base = row_stride * h;
                            for y in 0..h {
                                let y_row = &src[y * row_stride..y * row_stride + w];
                                let uv_row = &src[uv_base + (y / 2) * row_stride..];
                                let dst_row = &mut self.reusable_rgb[y * w * 3..(y + 1) * w * 3];
                                for (x, &y_val) in y_row.iter().enumerate().take(w) {
                                    let fy = y_val as f32;
                                    let uv_i = x & !1;
                                    let u = uv_row[uv_i] as f32 - 128.0;
                                    let v = uv_row[uv_i + 1] as f32 - 128.0;
                                    let o = x * 3;
                                    dst_row[o] = (fy + 1.402 * v).clamp(0.0, 255.0) as u8;
                                    dst_row[o + 1] =
                                        (fy - 0.344136 * u - 0.714136 * v).clamp(0.0, 255.0) as u8;
                                    dst_row[o + 2] = (fy + 1.772 * u).clamp(0.0, 255.0) as u8;
                                }
                            }
                            ok = true;
                        }
                        _ => {}
                    }
                }
                let _ = buffer.Unlock();
                if !ok {
                    return Ok(None);
                }
                // Check Interface unused lint suppression.
                let _ = <IMFMediaBuffer as Interface>::IID;

                Ok(Some(Frame {
                    width: self.width,
                    height: self.height,
                    t_ms: self.epoch.elapsed().as_millis() as u64,
                    rgb: self.reusable_rgb.clone(),
                }))
            }
        }

        fn is_open(&self) -> bool {
            self.reader.is_some()
        }

        fn close(&mut self) {
            self.reader = None;
            unsafe {
                if self.mf_started {
                    let _ = MFShutdown();
                    self.mf_started = false;
                }
                if self.com_initialized {
                    CoUninitialize();
                    self.com_initialized = false;
                }
            }
        }
    }

    impl Drop for MediaFoundationCamera {
        fn drop(&mut self) {
            self.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latest_frame_slot_overwrites_without_queuing() {
        let slot = LatestFrameSlot::new();
        assert!(slot.publish(Frame::solid(4, 4, 1, 10, 10, 10)).is_none());
        let old = slot.publish(Frame::solid(4, 4, 2, 20, 20, 20)).unwrap();
        assert_eq!(old.t_ms, 1);
        let latest = slot.take().unwrap();
        assert_eq!(latest.t_ms, 2);
        assert!(slot.take().is_none());
    }

    #[test]
    fn replay_source_returns_frames_and_errors() {
        let mut src = ReplaySource::from_results(vec![
            Ok(Frame::solid(8, 8, 10, 128, 128, 128)),
            Err(CaptureError::Disconnected),
        ]);
        assert!(src.is_open());
        let f = src.read_latest().unwrap().unwrap();
        assert_eq!(f.t_ms, 10);
        assert_eq!(src.read_latest().unwrap_err(), CaptureError::Disconnected);
        assert!(src.read_latest().unwrap().is_none());
        src.close();
        assert!(!src.is_open());
    }

    #[test]
    fn lens_blocked_detected_on_dark_flat_frame() {
        let dark = Frame::solid(64, 48, 0, 2, 2, 2);
        assert!(dark.is_lens_blocked());
        let bright = Frame::solid(64, 48, 0, 120, 120, 120);
        assert!(!bright.is_lens_blocked());
    }
}
