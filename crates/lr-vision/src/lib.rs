//! Eye detector pipeline combining BlazeFace detection, MediaPipe 478 landmarks,
//! primary user lock, feature extraction, quality gate, and in-memory debug snapshot.

pub mod anchors;
pub mod geometry;
pub mod ort_ffi;
pub mod quality;

use crate::anchors::{DETECTOR_INPUT_SIZE, decode_detections, generate_anchors};
use crate::geometry::{
    CropTransform, LANDMARK_INPUT_SIZE, extract_features, prepare_detector_input,
    prepare_landmark_crop,
};
use crate::ort_ffi::{OrtRuntime, OrtSession};
use crate::quality::{QualityConfig, classify_frame};
use lr_capture::Frame;
use lr_gaze::{EyeFrame, Eyes, FaceBox, Lock, Quality, UserLock, feat};
use std::path::Path;

/// Developer-only in-memory snapshot for the debug overlay (never written to disk).
#[derive(Debug, Clone)]
pub struct DebugSnapshot {
    pub frame_width: u32,
    pub frame_height: u32,
    pub faces: Vec<FaceBox>,
    pub locked_box: Option<FaceBox>,
    pub eye_points: Vec<(f32, f32)>,
    pub quality: Quality,
    pub eyes: Eyes,
    pub lock: Lock,
    pub fps: f32,
    pub diagnostics: String,
}

/// High-level eye detector managing ONNX Runtime sessions and pre-allocated input tensors.
pub struct EyeDetector<'a> {
    detector: OrtSession<'a>,
    landmarks: OrtSession<'a>,
    anchors: Vec<(f32, f32)>,
    det_input: Vec<f32>,
    lm_input: Vec<f32>,
    last_detect_ms: Option<u64>,
    cached_faces: Vec<anchors::FaceDetection>,
    prev_features: Option<[f32; feat::DIM]>,
    pub quality_cfg: QualityConfig,
}

impl<'a> EyeDetector<'a> {
    pub fn load(
        rt: &'a OrtRuntime,
        detector_onnx: &Path,
        landmarks_onnx: &Path,
        quality_cfg: QualityConfig,
    ) -> Result<Self, String> {
        let detector = rt.load_session(detector_onnx)?;
        let landmarks = rt.load_session(landmarks_onnx)?;
        Ok(Self {
            detector,
            landmarks,
            anchors: generate_anchors(),
            det_input: vec![0.0f32; DETECTOR_INPUT_SIZE * DETECTOR_INPUT_SIZE * 3],
            lm_input: vec![0.0f32; LANDMARK_INPUT_SIZE * LANDMARK_INPUT_SIZE * 3],
            last_detect_ms: None,
            cached_faces: Vec::new(),
            prev_features: None,
            quality_cfg,
        })
    }

    /// Run face detector only (used by setup check and tests DET-01/02).
    pub fn detect_faces(&mut self, frame: &Frame) -> Result<Vec<FaceBox>, String> {
        let dets = self.run_detector(frame)?;
        Ok(dets.into_iter().map(|d| d.box_norm).collect())
    }

    /// Full pipeline step: detect faces (~5 Hz or when tracking lost), lock user,
    /// crop eye-aligned square, run 478 landmarks, extract 12 features, gate quality.
    pub fn process(
        &mut self,
        frame: &Frame,
        user_lock: &mut UserLock,
        fps: f32,
    ) -> Result<(EyeFrame, DebugSnapshot), String> {
        if frame.is_lens_blocked() {
            let ef = EyeFrame::empty(frame.t_ms, Quality::Covered);
            let snap = DebugSnapshot {
                frame_width: frame.width,
                frame_height: frame.height,
                faces: Vec::new(),
                locked_box: None,
                eye_points: Vec::new(),
                quality: Quality::Covered,
                eyes: Eyes::None,
                lock: Lock::Lost,
                fps,
                diagnostics: "Camera lens appears dark or blocked".into(),
            };
            return Ok((ef, snap));
        }

        // Run full-frame face detector at ~5 Hz (every 200 ms) or whenever tracking is lost.
        let need_detect = self
            .last_detect_ms
            .map(|p| frame.t_ms.saturating_sub(p) >= 200)
            .unwrap_or(true)
            || user_lock.anchor().is_none()
            || self.cached_faces.is_empty();

        if need_detect {
            self.cached_faces = self.run_detector(frame)?;
            self.last_detect_ms = Some(frame.t_ms);
        }

        let boxes: Vec<FaceBox> = self.cached_faces.iter().map(|d| d.box_norm).collect();
        let lock_up = user_lock.update(&boxes, frame.t_ms);

        let Some(idx) = lock_up.matched_index else {
            let q = Quality::NoFace;
            let ef = EyeFrame {
                t_ms: frame.t_ms,
                features: None,
                eyes: Eyes::None,
                quality: q,
                lock: lock_up.lock,
                faces_seen: boxes.len().min(255) as u8,
            };
            let diag = if boxes.is_empty() {
                "No face detected — face the camera with good light".to_string()
            } else {
                format!("Found {} face(s) but none matched locked user", boxes.len())
            };
            let snap = DebugSnapshot {
                frame_width: frame.width,
                frame_height: frame.height,
                faces: boxes,
                locked_box: user_lock.anchor(),
                eye_points: Vec::new(),
                quality: q,
                eyes: Eyes::None,
                lock: lock_up.lock,
                fps,
                diagnostics: diag,
            };
            return Ok((ef, snap));
        };

        let det = self.cached_faces[idx];
        let fw = frame.width as f32;
        let fh = frame.height as f32;
        let crop = CropTransform::from_eyes(
            (det.right_eye.0 * fw, det.right_eye.1 * fh),
            (det.left_eye.0 * fw, det.left_eye.1 * fh),
            (det.box_norm.x + det.box_norm.w * 0.5) * fw,
            (det.box_norm.y + det.box_norm.h * 0.5) * fh,
            (det.box_norm.w * fw).max(det.box_norm.h * fh),
        );

        prepare_landmark_crop(frame, crop, &mut self.lm_input);
        let outs = self.landmarks.run_f32(
            &mut self.lm_input,
            &[1, LANDMARK_INPUT_SIZE as i64, LANDMARK_INPUT_SIZE as i64, 3],
        )?;
        if outs.len() < 2 || outs[0].len() < 478 * 3 || outs[1].is_empty() {
            return Err("unexpected landmark model outputs".into());
        }
        let lm_flat = &outs[0];
        let presence_logit = outs[1][0].clamp(-100.0, 100.0);
        let presence = 1.0 / (1.0 + (-presence_logit).exp());

        let (features, left_m, right_m, yaw, pitch) = extract_features(lm_flat, crop, frame);
        let (quality, eyes) = classify_frame(
            &self.quality_cfg,
            presence,
            left_m,
            right_m,
            yaw,
            pitch,
            &features,
            self.prev_features.as_ref(),
        );
        if quality == Quality::Good {
            self.prev_features = Some(features);
        }

        let mut eye_points = Vec::with_capacity(10);
        for lm_idx in [
            geometry::RIGHT_EYE_OUTER,
            geometry::RIGHT_EYE_INNER,
            geometry::RIGHT_EYE_UPPER,
            geometry::RIGHT_EYE_LOWER,
            geometry::RIGHT_IRIS_CENTER,
            geometry::LEFT_EYE_OUTER,
            geometry::LEFT_EYE_INNER,
            geometry::LEFT_EYE_UPPER,
            geometry::LEFT_EYE_LOWER,
            geometry::LEFT_IRIS_CENTER,
        ] {
            let b = lm_idx * 3;
            eye_points.push(crop.crop_to_frame(lm_flat[b], lm_flat[b + 1]));
        }

        let ef = EyeFrame {
            t_ms: frame.t_ms,
            features: if quality == Quality::NoFace {
                None
            } else {
                Some(features)
            },
            eyes,
            quality,
            lock: lock_up.lock,
            faces_seen: boxes.len().min(255) as u8,
        };
        let diagnostics = format!(
            "pres={:.2} eye={:.0}px light={:.2} glare={:.2}/{:.2} yaw={:.0}° pitch={:.0}° open={:.2} ({:?})",
            presence,
            left_m.width_px.min(right_m.width_px),
            0.5 * (left_m.brightness + right_m.brightness),
            left_m.glare_fraction,
            right_m.glare_fraction,
            yaw,
            pitch,
            0.5 * (left_m.open + right_m.open),
            quality
        );
        let snap = DebugSnapshot {
            frame_width: frame.width,
            frame_height: frame.height,
            faces: boxes,
            locked_box: Some(det.box_norm),
            eye_points,
            quality,
            eyes,
            lock: lock_up.lock,
            fps,
            diagnostics,
        };
        Ok((ef, snap))
    }

    fn run_detector(&mut self, frame: &Frame) -> Result<Vec<anchors::FaceDetection>, String> {
        let lb = prepare_detector_input(frame, &mut self.det_input);
        let outs = self.detector.run_f32(
            &mut self.det_input,
            &[1, DETECTOR_INPUT_SIZE as i64, DETECTOR_INPUT_SIZE as i64, 3],
        )?;
        if outs.len() < 2 {
            return Err("unexpected face detector outputs".into());
        }
        let mut dets = decode_detections(&outs[0], &outs[1], &self.anchors, 0.50, 0.30);
        // Unmap letterboxed square coordinates back into full-frame [0, 1] coordinates.
        for d in &mut dets {
            let (x0, y0) = lb.unmap_point(d.box_norm.x, d.box_norm.y);
            let (bw, bh) = lb.unmap_size(d.box_norm.w, d.box_norm.h);
            d.box_norm.x = x0;
            d.box_norm.y = y0;
            d.box_norm.w = bw;
            d.box_norm.h = bh;
            d.right_eye = lb.unmap_point(d.right_eye.0, d.right_eye.1);
            d.left_eye = lb.unmap_point(d.left_eye.0, d.left_eye.1);
        }
        Ok(dets)
    }
}

/// Convenience helper: locate `assets/models/` relative to the executable ancestors or cwd.
pub fn find_models_dir() -> Option<std::path::PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        for dir in exe.ancestors().take(5) {
            candidates.push(dir.join("assets").join("models"));
        }
    }
    candidates.push(std::path::PathBuf::from("assets/models"));
    candidates.push(std::path::PathBuf::from("../../assets/models"));
    candidates
        .into_iter()
        .find(|p| p.join("face_detector.onnx").exists() && p.join("face_landmarks.onnx").exists())
}
