//! BlazeFace short-range 128x128 anchor generation and non-maximum suppression.

use lr_gaze::FaceBox;

pub const DETECTOR_INPUT_SIZE: usize = 128;
pub const NUM_ANCHORS: usize = 896;

/// Decoded face detection with box + right/left eye centers (normalized [0, 1]).
#[derive(Debug, Clone, Copy)]
pub struct FaceDetection {
    pub box_norm: FaceBox,
    pub right_eye: (f32, f32),
    pub left_eye: (f32, f32),
}

/// Generate the 896 canonical BlazeFace short-range anchors (`16x16x2 + 8x8x6`).
pub fn generate_anchors() -> Vec<(f32, f32)> {
    let mut anchors = Vec::with_capacity(NUM_ANCHORS);
    // Stride 8 -> 16x16, 2 anchors per cell
    for y in 0..16 {
        for x in 0..16 {
            let cx = (x as f32 + 0.5) / 16.0;
            let cy = (y as f32 + 0.5) / 16.0;
            anchors.push((cx, cy));
            anchors.push((cx, cy));
        }
    }
    // Stride 16 -> 8x8, 6 anchors per cell
    for y in 0..8 {
        for x in 0..8 {
            let cx = (x as f32 + 0.5) / 8.0;
            let cy = (y as f32 + 0.5) / 8.0;
            for _ in 0..6 {
                anchors.push((cx, cy));
            }
        }
    }
    debug_assert_eq!(anchors.len(), NUM_ANCHORS);
    anchors
}

/// Decode BlazeFace outputs and run IoU NMS.
pub fn decode_detections(
    regressors: &[f32],
    classificators: &[f32],
    anchors: &[(f32, f32)],
    score_threshold: f32,
    nms_iou: f32,
) -> Vec<FaceDetection> {
    let mut raw = Vec::new();
    let scale = DETECTOR_INPUT_SIZE as f32;
    let count = anchors
        .len()
        .min(classificators.len())
        .min(regressors.len() / 16);

    for i in 0..count {
        let logit = classificators[i].clamp(-100.0, 100.0);
        let score = 1.0 / (1.0 + (-logit).exp());
        if score < score_threshold {
            continue;
        }
        let (ax, ay) = anchors[i];
        let r = &regressors[i * 16..(i + 1) * 16];
        let cx = r[0] / scale + ax;
        let cy = r[1] / scale + ay;
        let w = r[2] / scale;
        let h = r[3] / scale;
        let re = (r[4] / scale + ax, r[5] / scale + ay);
        let le = (r[6] / scale + ax, r[7] / scale + ay);
        raw.push(FaceDetection {
            box_norm: FaceBox {
                x: (cx - w * 0.5).clamp(0.0, 1.0),
                y: (cy - h * 0.5).clamp(0.0, 1.0),
                w: w.clamp(0.0, 1.0),
                h: h.clamp(0.0, 1.0),
                score,
            },
            right_eye: re,
            left_eye: le,
        });
    }

    raw.sort_by(|a, b| b.box_norm.score.total_cmp(&a.box_norm.score));
    let mut kept: Vec<FaceDetection> = Vec::new();
    for cand in raw {
        if kept.iter().all(|k| k.box_norm.iou(cand.box_norm) < nms_iou) {
            kept.push(cand);
        }
    }
    kept
}
