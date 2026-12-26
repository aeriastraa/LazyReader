//! Quality gate and hidden-face detection (sections 5.4 and 8.3).

use crate::geometry::EyeMetrics;
use lr_gaze::{Eyes, Quality, feat};

#[derive(Debug, Clone, Copy)]
pub struct QualityConfig {
    pub glare_limit: f32,
    pub max_yaw_deg: f32,
    pub max_pitch_deg: f32,
    pub min_eye_width_px: f32,
    pub min_brightness: f32,
    pub open_eye_median: f32,
    pub max_feature_jump: f32,
}

impl Default for QualityConfig {
    fn default() -> Self {
        Self {
            glare_limit: 0.05,
            max_yaw_deg: 30.0,
            max_pitch_deg: 25.0,
            min_eye_width_px: 20.0,
            min_brightness: 0.12,
            open_eye_median: 0.28,
            max_feature_jump: 0.35,
        }
    }
}

/// Evaluate frame quality and usable eyes (`Both`, `LeftOnly`, `RightOnly`, `None`).
#[allow(clippy::too_many_arguments)]
pub fn classify_frame(
    cfg: &QualityConfig,
    presence: f32,
    left: EyeMetrics,
    right: EyeMetrics,
    yaw_deg: f32,
    pitch_deg: f32,
    features: &[f32; feat::DIM],
    prev_features: Option<&[f32; feat::DIM]>,
) -> (Quality, Eyes) {
    if presence < 0.5 {
        return (Quality::NoFace, Eyes::None);
    }

    // Sudden impossible landmark jump -> likely covered/occluded hand wave (section 8.3).
    if let Some(prev) = prev_features {
        let jump_l = (features[feat::LEFT_U] - prev[feat::LEFT_U]).abs()
            + (features[feat::LEFT_V] - prev[feat::LEFT_V]).abs();
        let jump_r = (features[feat::RIGHT_U] - prev[feat::RIGHT_U]).abs()
            + (features[feat::RIGHT_V] - prev[feat::RIGHT_V]).abs();
        if jump_l > cfg.max_feature_jump && jump_r > cfg.max_feature_jump {
            return (Quality::Covered, Eyes::None);
        }
    }

    // Flat eye crops (no iris/sclera contrast) -> covered by hand/hair/sunglasses (HF-05, GL-08).
    let left_covered = left.contrast < 0.035;
    let right_covered = right.contrast < 0.035;
    if left_covered && right_covered {
        return (Quality::Covered, Eyes::None);
    }

    if left.width_px < cfg.min_eye_width_px && right.width_px < cfg.min_eye_width_px {
        return (Quality::TooSmall, Eyes::None);
    }

    if left.brightness < cfg.min_brightness && right.brightness < cfg.min_brightness {
        return (Quality::TooDark, Eyes::None);
    }

    if yaw_deg.abs() > cfg.max_yaw_deg || pitch_deg.abs() > cfg.max_pitch_deg {
        return (Quality::HeadTurned, Eyes::None);
    }

    // Per-eye glare check with one-eye fallback (DET-07, GL-05/06).
    let left_glare = left.glare_fraction > cfg.glare_limit;
    let right_glare = right.glare_fraction > cfg.glare_limit;
    let usable_eyes = match (left_glare || left_covered, right_glare || right_covered) {
        (false, false) => Eyes::Both,
        (false, true) => Eyes::LeftOnly,
        (true, false) => Eyes::RightOnly,
        (true, true) => Eyes::None,
    };
    if usable_eyes == Eyes::None {
        return (Quality::Glare, Eyes::None);
    }
    if left_glare || right_glare {
        // Still report the usable eye so caller can invoke one-eye fallback mapper (DET-07).
        return (Quality::Glare, usable_eyes);
    }
    if left_covered || right_covered {
        return (Quality::Covered, usable_eyes);
    }

    // Blink detection against the user's own open-eye baseline (DET-05).
    // Use 0.42x so naturally lowered eyelids when reading the bottom of a page don't trigger false blinks.
    let blink_thresh = (cfg.open_eye_median * 0.42).max(0.06);
    if left.open < blink_thresh && right.open < blink_thresh {
        return (Quality::Blink, Eyes::Both);
    }

    (Quality::Good, Eyes::Both)
}
