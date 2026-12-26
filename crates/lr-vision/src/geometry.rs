//! MediaPipe 478-landmark geometry, eye-aligned 256x256 crop, 12-feature extraction,
//! and head pose estimation (sections 5.1 to 5.3).

use lr_capture::Frame;
use lr_gaze::feat;

pub const LANDMARK_COUNT: usize = 478;
pub const LANDMARK_INPUT_SIZE: usize = 256;

// MediaPipe Face Mesh landmark indices (section 5.2)
pub const RIGHT_EYE_OUTER: usize = 33;
pub const RIGHT_EYE_INNER: usize = 133;
pub const RIGHT_EYE_UPPER: usize = 159;
pub const RIGHT_EYE_LOWER: usize = 145;
pub const RIGHT_IRIS_CENTER: usize = 468;

pub const LEFT_EYE_OUTER: usize = 263;
pub const LEFT_EYE_INNER: usize = 362;
pub const LEFT_EYE_UPPER: usize = 386;
pub const LEFT_EYE_LOWER: usize = 374;
pub const LEFT_IRIS_CENTER: usize = 473;

pub const FOREHEAD: usize = 10;
pub const CHIN: usize = 152;
pub const NOSE_TIP: usize = 1;

/// Mapping from letterboxed square detector space [0,1] back to frame space [0,1].
#[derive(Debug, Clone, Copy)]
pub struct Letterbox {
    pub scale_x: f32,
    pub scale_y: f32,
    pub pad_x: f32,
    pub pad_y: f32,
}

impl Letterbox {
    pub fn for_frame(width: u32, height: u32) -> Self {
        let w = width.max(1) as f32;
        let h = height.max(1) as f32;
        let long = w.max(h);
        let scale_x = w / long;
        let scale_y = h / long;
        let pad_x = (1.0 - scale_x) * 0.5;
        let pad_y = (1.0 - scale_y) * 0.5;
        Self {
            scale_x,
            scale_y,
            pad_x,
            pad_y,
        }
    }

    pub fn unmap_point(self, nx: f32, ny: f32) -> (f32, f32) {
        (
            ((nx - self.pad_x) / self.scale_x).clamp(0.0, 1.0),
            ((ny - self.pad_y) / self.scale_y).clamp(0.0, 1.0),
        )
    }

    pub fn unmap_size(self, nw: f32, nh: f32) -> (f32, f32) {
        (
            (nw / self.scale_x).clamp(0.0, 1.0),
            (nh / self.scale_y).clamp(0.0, 1.0),
        )
    }
}

/// Eye-aligned affine crop descriptor so landmarks can be mapped back to full-frame pixels.
#[derive(Debug, Clone, Copy)]
pub struct CropTransform {
    pub cx: f32,
    pub cy: f32,
    pub side_px: f32,
    pub angle_rad: f32,
}

impl CropTransform {
    /// Build MediaPipe-style eye-aligned square crop with 1.5x margin.
    /// Always orients the eye vector left-to-right in image space so mirrored webcams
    /// or reversed BlazeFace keypoints can never flip the crop 180° upside down.
    pub fn from_eyes(
        right_eye_px: (f32, f32),
        left_eye_px: (f32, f32),
        box_cx: f32,
        box_cy: f32,
        box_long: f32,
    ) -> Self {
        let mut dx = left_eye_px.0 - right_eye_px.0;
        let mut dy = left_eye_px.1 - right_eye_px.1;
        if dx < 0.0 {
            dx = -dx;
            dy = -dy;
        }
        let max_roll = 45.0f32.to_radians();
        let angle_rad = if dx.abs() < 1e-3 && dy.abs() < 1e-3 {
            0.0
        } else {
            dy.atan2(dx).clamp(-max_roll, max_roll)
        };
        Self {
            cx: box_cx,
            cy: box_cy,
            side_px: (box_long * 1.5).max(32.0),
            angle_rad,
        }
    }

    /// Map a point from 256x256 crop space back to full-frame pixel coordinates.
    pub fn crop_to_frame(self, u_px: f32, v_px: f32) -> (f32, f32) {
        let half = LANDMARK_INPUT_SIZE as f32 * 0.5;
        let scale = self.side_px / LANDMARK_INPUT_SIZE as f32;
        let dx = (u_px - half) * scale;
        let dy = (v_px - half) * scale;
        let (sin_a, cos_a) = self.angle_rad.sin_cos();
        (
            self.cx + dx * cos_a - dy * sin_a,
            self.cy + dx * sin_a + dy * cos_a,
        )
    }
}

/// Fill pre-allocated `[128 * 128 * 3]` detector input normalized to `[-1.0, 1.0]`
/// using aspect-ratio-preserving square letterboxing (so 16:9 faces aren't squished).
pub fn prepare_detector_input(frame: &Frame, dst: &mut [f32]) -> Letterbox {
    let n = 128usize;
    let w = frame.width.max(1) as f32;
    let h = frame.height.max(1) as f32;
    let lb = Letterbox::for_frame(frame.width, frame.height);
    let long = w.max(h);
    let off_x = (long - w) * 0.5;
    let off_y = (long - h) * 0.5;

    for y in 0..n {
        let fy = (y as f32 + 0.5) * long / n as f32 - off_y;
        let in_y = fy >= 0.0 && fy < h;
        let y0 = fy.clamp(0.0, (h - 1.0).max(0.0)) as usize;
        for x in 0..n {
            let fx = (x as f32 + 0.5) * long / n as f32 - off_x;
            let dst_idx = (y * n + x) * 3;
            if in_y && fx >= 0.0 && fx < w {
                let x0 = fx as usize;
                let src_idx = (y0 * frame.width as usize + x0) * 3;
                dst[dst_idx] = frame.rgb[src_idx] as f32 / 127.5 - 1.0;
                dst[dst_idx + 1] = frame.rgb[src_idx + 1] as f32 / 127.5 - 1.0;
                dst[dst_idx + 2] = frame.rgb[src_idx + 2] as f32 / 127.5 - 1.0;
            } else {
                dst[dst_idx] = -1.0;
                dst[dst_idx + 1] = -1.0;
                dst[dst_idx + 2] = -1.0;
            }
        }
    }
    lb
}

/// Sample eye-aligned 256x256 square crop into pre-allocated `[256 * 256 * 3]` in `[0.0, 1.0]`
/// using bilinear interpolation so sub-pixel iris motion is preserved accurately.
pub fn prepare_landmark_crop(frame: &Frame, crop: CropTransform, dst: &mut [f32]) {
    let n = LANDMARK_INPUT_SIZE;
    let half = n as f32 * 0.5;
    let scale = crop.side_px / n as f32;
    let (sin_a, cos_a) = crop.angle_rad.sin_cos();
    let fw = frame.width as i32;
    let fh = frame.height as i32;
    let stride = frame.width as usize * 3;
    let max_x = (fw - 1).max(0);
    let max_y = (fh - 1).max(0);
    let inv255 = 1.0 / 255.0;

    for y in 0..n {
        let dy = (y as f32 + 0.5 - half) * scale;
        for x in 0..n {
            let dx = (x as f32 + 0.5 - half) * scale;
            let sx = crop.cx + dx * cos_a - dy * sin_a;
            let sy = crop.cy + dx * sin_a + dy * cos_a;
            let out_idx = (y * n + x) * 3;
            if sx >= 0.0 && sx <= max_x as f32 && sy >= 0.0 && sy <= max_y as f32 {
                let x0 = sx.floor() as i32;
                let y0 = sy.floor() as i32;
                let x1 = (x0 + 1).min(max_x);
                let y1 = (y0 + 1).min(max_y);
                let fx = sx - x0 as f32;
                let fy = sy - y0 as f32;
                let w00 = (1.0 - fx) * (1.0 - fy);
                let w10 = fx * (1.0 - fy);
                let w01 = (1.0 - fx) * fy;
                let w11 = fx * fy;
                let i00 = y0 as usize * stride + x0 as usize * 3;
                let i10 = y0 as usize * stride + x1 as usize * 3;
                let i01 = y1 as usize * stride + x0 as usize * 3;
                let i11 = y1 as usize * stride + x1 as usize * 3;
                for c in 0..3 {
                    let v = frame.rgb[i00 + c] as f32 * w00
                        + frame.rgb[i10 + c] as f32 * w10
                        + frame.rgb[i01 + c] as f32 * w01
                        + frame.rgb[i11 + c] as f32 * w11;
                    dst[out_idx + c] = v * inv255;
                }
            } else {
                dst[out_idx] = 0.0;
                dst[out_idx + 1] = 0.0;
                dst[out_idx + 2] = 0.0;
            }
        }
    }
}

/// Metrics extracted for one eye region, used by both features and quality gate.
#[derive(Debug, Clone, Copy)]
pub struct EyeMetrics {
    pub u: f32,
    pub v: f32,
    pub open: f32,
    pub width_px: f32,
    pub brightness: f32,
    pub contrast: f32,
    pub glare_fraction: f32,
}

/// Extract the 12-element feature vector plus per-eye crop statistics from 478 landmarks.
/// `landmarks_flat` has 478 * 3 = 1434 floats in 256x256 crop space.
pub fn extract_features(
    landmarks_flat: &[f32],
    crop: CropTransform,
    frame: &Frame,
) -> ([f32; feat::DIM], EyeMetrics, EyeMetrics, f32, f32) {
    let pt = |idx: usize| -> (f32, f32, f32) {
        let base = idx * 3;
        (
            landmarks_flat[base],
            landmarks_flat[base + 1],
            landmarks_flat[base + 2],
        )
    };
    let pt2_frame = |idx: usize| -> (f32, f32) {
        let (x, y, _) = pt(idx);
        crop.crop_to_frame(x, y)
    };

    // Same image direction for both eyes (section 5.3): left-to-right across image.
    let right_outer = pt2_frame(RIGHT_EYE_OUTER);
    let right_inner = pt2_frame(RIGHT_EYE_INNER);
    let right_upper = pt2_frame(RIGHT_EYE_UPPER);
    let right_lower = pt2_frame(RIGHT_EYE_LOWER);
    let right_iris = pt2_frame(RIGHT_IRIS_CENTER);

    let left_outer = pt2_frame(LEFT_EYE_OUTER);
    let left_inner = pt2_frame(LEFT_EYE_INNER);
    let left_upper = pt2_frame(LEFT_EYE_UPPER);
    let left_lower = pt2_frame(LEFT_EYE_LOWER);
    let left_iris = pt2_frame(LEFT_IRIS_CENTER);

    // For image-consistent horizontal axis: right corner (larger x) minus left corner (smaller x).
    let (right_u, right_v, right_open, right_w) = eye_coords(
        right_inner,
        right_outer,
        right_upper,
        right_lower,
        right_iris,
    );
    let (left_u, left_v, left_open, left_w) =
        eye_coords(left_outer, left_inner, left_upper, left_lower, left_iris);

    let right_mid = midpoint(right_outer, right_inner);
    let left_mid = midpoint(left_outer, left_inner);
    let (rb, rc, rg) = eye_crop_stats(frame, right_mid, right_w);
    let (lb, lc, lg) = eye_crop_stats(frame, left_mid, left_w);

    // Head pose (yaw, pitch, roll in degrees) from 3D crop landmarks.
    let (yaw, pitch, roll) = estimate_head_pose(pt);

    let face_x = ((right_mid.0 + left_mid.0) * 0.5) / frame.width.max(1) as f32;
    let face_y = ((right_mid.1 + left_mid.1) * 0.5) / frame.height.max(1) as f32;
    let eye_dist = dist(right_mid, left_mid) / frame.width.max(1) as f32;

    let mut features = [0.0f32; feat::DIM];
    features[feat::LEFT_U] = left_u;
    features[feat::LEFT_V] = left_v;
    features[feat::RIGHT_U] = right_u;
    features[feat::RIGHT_V] = right_v;
    features[feat::LEFT_OPEN] = left_open;
    features[feat::RIGHT_OPEN] = right_open;
    features[feat::YAW] = yaw;
    features[feat::PITCH] = pitch;
    features[feat::ROLL] = roll;
    features[feat::FACE_X] = face_x;
    features[feat::FACE_Y] = face_y;
    features[feat::EYE_DIST] = eye_dist;

    let left_m = EyeMetrics {
        u: left_u,
        v: left_v,
        open: left_open,
        width_px: left_w,
        brightness: lb,
        contrast: lc,
        glare_fraction: lg,
    };
    let right_m = EyeMetrics {
        u: right_u,
        v: right_v,
        open: right_open,
        width_px: right_w,
        brightness: rb,
        contrast: rc,
        glare_fraction: rg,
    };
    (features, left_m, right_m, yaw, pitch)
}

fn eye_coords(
    a_right: (f32, f32),
    b_left: (f32, f32),
    upper: (f32, f32),
    lower: (f32, f32),
    iris: (f32, f32),
) -> (f32, f32, f32, f32) {
    let mut ax = a_right.0 - b_left.0;
    let mut ay = a_right.1 - b_left.1;
    // Guarantee left-to-right image axis so the perpendicular always points DOWN in image space,
    // even on horizontally mirrored webcams or swapped corners.
    if ax < 0.0 {
        ax = -ax;
        ay = -ay;
    }
    let width = (ax * ax + ay * ay).sqrt().max(1e-3);
    let ux = ax / width;
    let uy = ay / width;
    // Perpendicular pointing down in image coordinates (py = ux >= 0).
    let px = -uy;
    let py = ux;
    let mid = midpoint(a_right, b_left);
    let dx = iris.0 - mid.0;
    let dy = iris.1 - mid.1;
    let u = (dx * ux + dy * uy) / width;
    let v = (dx * px + dy * py) / width;
    let open = dist(upper, lower) / width;
    (u, v, open, width)
}

fn estimate_head_pose<F: Fn(usize) -> (f32, f32, f32)>(pt: F) -> (f32, f32, f32) {
    let ro = pt(RIGHT_EYE_OUTER);
    let lo = pt(LEFT_EYE_OUTER);
    let fh = pt(FOREHEAD);
    let ch = pt(CHIN);
    let nose = pt(NOSE_TIP);

    // Roll from eye line (oriented left-to-right to avoid 180° flips).
    let mut dx = lo.0 - ro.0;
    let mut dy = lo.1 - ro.1;
    let mut dz = lo.2 - ro.2;
    if dx < 0.0 {
        dx = -dx;
        dy = -dy;
        dz = -dz;
    }
    let eye_span = (dx * dx + dy * dy).sqrt().max(1e-3);
    let roll = dy.atan2(dx).to_degrees();

    // Yaw from eye-corner z difference (fallback to nose symmetry if z unavailable).
    let yaw = if dz.abs() > 1e-4 {
        (dz * 0.85).atan2(eye_span).to_degrees()
    } else {
        let eye_mid_x = 0.5 * (ro.0 + lo.0);
        ((nose.0 - eye_mid_x) / eye_span) * 60.0
    };

    // Pitch from nose-tip vertical ratio relative to eye line and chin (bias-free straight ahead!).
    // Typical neutral straight-on ratio (nose - eye_mid) / (chin - eye_mid) is ~0.42.
    let eye_mid_y = 0.5 * (ro.1 + lo.1);
    let face_h = (ch.1 - fh.1).abs().max(1e-3);
    let lower_h = (ch.1 - eye_mid_y).abs().max(face_h * 0.3);
    let pitch_ratio = (nose.1 - eye_mid_y) / lower_h;
    let pitch = if nose.0.abs() > 1e-3 || nose.1.abs() > 1e-3 {
        ((pitch_ratio - 0.42) * 90.0).clamp(-75.0, 75.0)
    } else {
        0.0
    };
    (yaw, pitch, roll)
}

/// Measure mean brightness [0,1], std contrast [0,1], and near-white glare fraction in an eye crop.
fn eye_crop_stats(frame: &Frame, center: (f32, f32), width_px: f32) -> (f32, f32, f32) {
    let half_w = (width_px * 0.6).max(6.0) as i32;
    let half_h = (width_px * 0.4).max(5.0) as i32;
    let cx = center.0 as i32;
    let cy = center.1 as i32;
    let fw = frame.width as i32;
    let fh = frame.height as i32;
    let stride = frame.width as usize * 3;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut glare = 0usize;
    let mut count = 0usize;

    for y in (cy - half_h).max(0)..=(cy + half_h).min(fh - 1) {
        for x in (cx - half_w).max(0)..=(cx + half_w).min(fw - 1) {
            let i = y as usize * stride + x as usize * 3;
            let l = (0.299 * frame.rgb[i] as f64
                + 0.587 * frame.rgb[i + 1] as f64
                + 0.114 * frame.rgb[i + 2] as f64)
                / 255.0;
            sum += l;
            sum_sq += l * l;
            if l >= 0.96 {
                glare += 1;
            }
            count += 1;
        }
    }
    if count == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mean = sum / count as f64;
    let var = (sum_sq / count as f64 - mean * mean).max(0.0);
    (mean as f32, var.sqrt() as f32, glare as f32 / count as f32)
}

fn midpoint(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    (0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1))
}

fn dist(a: (f32, f32), b: (f32, f32)) -> f32 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
}
