//! Pure Rust Ridge Regression with standardization, equal per-dot weighting,
//! leave-one-dot-out cross-validation, linear vs squared model choice, and
//! three-mapper fallback (both eyes, left only, right only).

use crate::types::{Eyes, feat};
use serde::{Deserialize, Serialize};

pub const LAMBDA_GRID: [f32; 9] = [1e-2, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0];

/// Number of leading iris features (`LEFT_U, LEFT_V, RIGHT_U, RIGHT_V`) squared when `use_squared` is true.
/// Only squaring iris features prevents overfitting on head-position/distance drift (`FACE_X, FACE_Y, EYE_DIST`).
const SQUARED_IRIS_COUNT: usize = 4;

/// A single collected calibration sample.
#[derive(Debug, Clone, Copy)]
pub struct Sample {
    /// Group ID identifying which dot position this sample came from.
    /// Head-round samples share a single group ID so they are held out together.
    pub group_id: u32,
    pub target_x: f32,
    pub target_y: f32,
    pub features: [f32; feat::DIM],
    pub eyes: Eyes,
}

/// Fitted ridge model for one eye configuration (both, left-only, or right-only).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RidgeMapper {
    pub feature_indices: Vec<usize>,
    pub use_squared: bool,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub weights_x: Vec<f32>,
    pub bias_x: f32,
    pub weights_y: Vec<f32>,
    pub bias_y: f32,
    pub lambda_x: f32,
    pub lambda_y: f32,
    /// Cross-validation or verification median errors (fraction of screen).
    pub median_err_x: f32,
    pub median_err_y: f32,
    pub passed: bool,
}

impl RidgeMapper {
    /// Predict normalized screen `(x, y)`. Output is clamped gently to `[-0.25, 1.25]`
    /// so off-screen gaze can still be detected by scrolling safety rules (SCR-03).
    pub fn predict(&self, raw: &[f32; feat::DIM]) -> (f32, f32) {
        let mut x = self.bias_x;
        let mut y = self.bias_y;
        let n_lin = self.feature_indices.len();
        for (i, &idx) in self.feature_indices.iter().enumerate() {
            let z = (raw[idx] - self.mean[i]) / self.std[i];
            x += self.weights_x[i] * z;
            y += self.weights_y[i] * z;
        }
        if self.use_squared {
            let sq_n = self.feature_indices.len().min(SQUARED_IRIS_COUNT);
            for (i, &idx) in self.feature_indices.iter().take(sq_n).enumerate() {
                let j = n_lin + i;
                let v = raw[idx];
                let z = (v * v - self.mean[j]) / self.std[j];
                x += self.weights_x[j] * z;
                y += self.weights_y[j] * z;
            }
        }
        (x.clamp(-0.25, 1.25), y.clamp(-0.25, 1.25))
    }
}

/// D17 calibration grade.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CalibrationGrade {
    Good,
    Usable,
    Failed,
}

impl CalibrationGrade {
    pub fn allow_reread(self) -> bool {
        matches!(self, Self::Good)
    }

    pub fn should_save(self) -> bool {
        !matches!(self, Self::Failed)
    }
}

/// Evaluate D17 limits. `good_vertical_limit` is configurable (default 0.05);
/// failure limits stay fixed at `vertical <= 0.10` and `horizontal <= 0.20`.
pub fn evaluate_grade(
    median_err_x: f32,
    median_err_y: f32,
    good_vertical_limit: f32,
) -> CalibrationGrade {
    if !median_err_x.is_finite() || !median_err_y.is_finite() {
        return CalibrationGrade::Failed;
    }
    if median_err_x <= 0.20 && median_err_y <= good_vertical_limit {
        CalibrationGrade::Good
    } else if median_err_x <= 0.20 && median_err_y <= 0.10 {
        CalibrationGrade::Usable
    } else {
        CalibrationGrade::Failed
    }
}

/// Compact numeric-only sample stored for online adaptation (no camera images ever saved).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CompactSample {
    pub group_id: u32,
    pub target_x: f32,
    pub target_y: f32,
    pub features: [f32; feat::DIM],
}

/// Versioned calibration profile saved to disk (contains weights, scaling, errors, and compact numeric samples only).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CalibrationProfile {
    pub version: u32,
    pub monitor_id: String,
    pub width: u32,
    pub height: u32,
    pub glasses_mode: String,
    pub grade: CalibrationGrade,
    pub median_err_x: f32,
    pub median_err_y: f32,
    pub open_eye_median: f32,
    /// Quick-adaptation offset (updated instantly by Ctrl+Alt+K recenter).
    #[serde(default)]
    pub offset_x: f32,
    #[serde(default)]
    pub offset_y: f32,
    /// Compact numeric feature memory (max 120 samples) used by click-to-teach online refitting.
    #[serde(default)]
    pub adapt_samples: Vec<CompactSample>,
    pub both: RidgeMapper,
    pub left_only: Option<RidgeMapper>,
    pub right_only: Option<RidgeMapper>,
}

impl CalibrationProfile {
    pub const CURRENT_VERSION: u32 = 1;
    pub const MAX_ADAPT_SAMPLES: usize = 120;

    /// Predict gaze using the appropriate verified mapper for the visible eyes, plus quick offset.
    pub fn predict_for_eyes(&self, features: &[f32; feat::DIM], eyes: Eyes) -> Option<(f32, f32)> {
        let (px, py) = match eyes {
            Eyes::Both => self.both.predict(features),
            Eyes::LeftOnly => self
                .left_only
                .as_ref()
                .filter(|m| m.passed)?
                .predict(features),
            Eyes::RightOnly => self
                .right_only
                .as_ref()
                .filter(|m| m.passed)?
                .predict(features),
            Eyes::None => return None,
        };
        Some((
            (px + self.offset_x).clamp(-0.25, 1.25),
            (py + self.offset_y).clamp(-0.25, 1.25),
        ))
    }

    /// Returns true if the current camera/head angle shifted significantly from calibration.
    pub fn camera_angle_shifted(&self, features: &[f32; feat::DIM]) -> bool {
        let pos_of = |target_feat: usize| -> Option<usize> {
            self.both
                .feature_indices
                .iter()
                .position(|&i| i == target_feat)
        };
        let pitch_shift = pos_of(feat::PITCH)
            .map(|p| (features[feat::PITCH] - self.both.mean[p]).abs())
            .unwrap_or(0.0);
        let face_y_shift = pos_of(feat::FACE_Y)
            .map(|p| (features[feat::FACE_Y] - self.both.mean[p]).abs())
            .unwrap_or(0.0);
        pitch_shift > 8.0 || face_y_shift > 0.12
    }

    /// Instantly adapt prediction bias so `features` maps to `(target_x, target_y)`.
    /// Fixes a tilted laptop lid or new chair height in one step without losing slope weights.
    pub fn adapt_offset(&mut self, target_x: f32, target_y: f32, features: &[f32; feat::DIM]) {
        let (raw_x, raw_y) = self.both.predict(features);
        let new_ox = (target_x - raw_x).clamp(-0.75, 0.75);
        let new_oy = (target_y - raw_y).clamp(-0.75, 0.75);
        if new_ox.is_finite() && new_oy.is_finite() {
            self.offset_x = new_ox;
            self.offset_y = new_oy;
        }
    }

    /// Learn from a new labeled gaze point (e.g. user looks at a point and clicks to teach).
    /// Stores only the 12 numeric features (no image), gives user-taught points 4x recency weight
    /// over old calibration anchors, retires old anchors once 20+ new points are taught, and
    /// refits the ridge mapper in-memory. Returns true if the model was refitted.
    pub fn teach_sample(
        &mut self,
        target_x: f32,
        target_y: f32,
        features: &[f32; feat::DIM],
        _eyes: Eyes,
    ) -> bool {
        let next_gid = self
            .adapt_samples
            .iter()
            .map(|s| s.group_id)
            .max()
            .unwrap_or(10_000)
            + 1;
        // Tag taught points with group_id >= 10_000 so they get stronger recency weight.
        self.adapt_samples.push(CompactSample {
            group_id: next_gid.max(10_000),
            target_x: target_x.clamp(0.0, 1.0),
            target_y: target_y.clamp(0.0, 1.0),
            features: *features,
        });

        // Once the user has taught 20+ points at the current angle, retire old base anchors
        // so the model fully adapts to the new laptop lid angle instead of fighting stale data.
        let taught_count = self
            .adapt_samples
            .iter()
            .filter(|s| s.group_id >= 10_000)
            .count();
        if taught_count >= 20
            && let Some(pos) = self.adapt_samples.iter().position(|s| s.group_id < 10_000)
        {
            self.adapt_samples.remove(pos);
        }

        while self.adapt_samples.len() > Self::MAX_ADAPT_SAMPLES {
            if let Some(pos) = self.adapt_samples.iter().position(|s| s.group_id < 10_000) {
                self.adapt_samples.remove(pos);
            } else if let Some(pos) = self.adapt_samples.iter().position(|s| s.group_id >= 10_000) {
                self.adapt_samples.remove(pos);
            } else {
                self.adapt_samples.remove(0);
            }
        }

        let train: Vec<Sample> = self
            .adapt_samples
            .iter()
            .map(|c| Sample {
                group_id: c.group_id,
                target_x: c.target_x,
                target_y: c.target_y,
                features: c.features,
                eyes: Eyes::Both,
            })
            .collect();

        if train.len() < 8 {
            self.adapt_offset(target_x, target_y, features);
            return false;
        }
        // Refit with linear ridge (fast ~3 ms) using 4x weight on newly taught points.
        if let Some(mut refit) = fit_best_mapper(&train, &feat::BOTH_IDXS, false) {
            refit.passed = true;
            self.both = refit;
            // Blend residual bias only slightly after full refit so single clicks stay smooth.
            self.offset_x = 0.0;
            self.offset_y = 0.0;
            true
        } else {
            self.adapt_offset(target_x, target_y, features);
            false
        }
    }

    pub fn to_toml_string(&self) -> Result<String, toml::ser::Error> {
        toml::to_string_pretty(self)
    }

    pub fn from_toml_str(s: &str) -> Result<Self, String> {
        let p: Self = toml::from_str(s).map_err(|e| e.to_string())?;
        if p.version != Self::CURRENT_VERSION {
            return Err(format!("unsupported profile version {}", p.version));
        }
        Ok(p)
    }
}

/// Fit a mapper for the specified feature indices, choosing `lambda` via leave-one-dot-out CV
/// and keeping linear unless squared features improve CV error by more than 10% (CAL-12).
pub fn fit_best_mapper(
    samples: &[Sample],
    feature_indices: &[usize],
    allow_squared: bool,
) -> Option<RidgeMapper> {
    if samples.len() < 4 {
        return None;
    }
    let linear = fit_with_degree(samples, feature_indices, false)?;
    if !allow_squared {
        return Some(linear);
    }
    let squared = fit_with_degree(samples, feature_indices, true)?;
    let lin_err = linear.median_err_x + linear.median_err_y;
    let sq_err = squared.median_err_x + squared.median_err_y;
    // Keep linear unless squared iris features beat it clearly (> 8% lower combined error).
    if sq_err < lin_err * 0.92 {
        Some(squared)
    } else {
        Some(linear)
    }
}

fn fit_with_degree(
    samples: &[Sample],
    feature_indices: &[usize],
    use_squared: bool,
) -> Option<RidgeMapper> {
    let mut groups: Vec<u32> = samples.iter().map(|s| s.group_id).collect();
    groups.sort_unstable();
    groups.dedup();
    if groups.len() < 2 {
        return None;
    }

    let sq_n = if use_squared {
        feature_indices.len().min(SQUARED_IRIS_COUNT)
    } else {
        0
    };
    let dim = feature_indices.len() + sq_n;

    // Build equal-total-weight-per-group weights, giving user-taught adaptive points
    // (group_id >= 10_000) 4x recency weight so clicking in Test Bands adapts quickly.
    let mut counts = vec![0usize; groups.len()];
    let sample_group: Vec<usize> = samples
        .iter()
        .map(|s| {
            let gi = groups.binary_search(&s.group_id).unwrap();
            counts[gi] += 1;
            gi
        })
        .collect();
    let weights: Vec<f32> = sample_group
        .iter()
        .zip(samples.iter())
        .map(|(&gi, s)| {
            let boost = if s.group_id >= 10_000 { 4.0 } else { 1.0 };
            boost / (counts[gi] as f32)
        })
        .collect();

    // Extract raw design matrix rows.
    let mut x_raw = vec![0.0f32; samples.len() * dim];
    for (r, s) in samples.iter().enumerate() {
        let base = r * dim;
        for (i, &idx) in feature_indices.iter().enumerate() {
            x_raw[base + i] = s.features[idx];
        }
        if use_squared {
            let off = feature_indices.len();
            for (i, &idx) in feature_indices.iter().take(sq_n).enumerate() {
                let v = s.features[idx];
                x_raw[base + off + i] = v * v;
            }
        }
    }
    let yx: Vec<f32> = samples.iter().map(|s| s.target_x).collect();
    let yy: Vec<f32> = samples.iter().map(|s| s.target_y).collect();

    let mut best_lx = LAMBDA_GRID[3];
    let mut best_ly = LAMBDA_GRID[3];
    let mut best_ex = f32::INFINITY;
    let mut best_ey = f32::INFINITY;

    // Leave-one-dot-out CV (reuses standardization computed from training fold only!).
    for &lam in &LAMBDA_GRID {
        let mut errs_x = Vec::with_capacity(samples.len());
        let mut errs_y = Vec::with_capacity(samples.len());
        for hold_gi in 0..groups.len() {
            let (wx, bx, wy, by, mean, std) = match solve_fold(
                &x_raw,
                &yx,
                &yy,
                &weights,
                &sample_group,
                dim,
                Some(hold_gi),
                lam,
            ) {
                Some(res) => res,
                None => continue,
            };
            for (r, &gi) in sample_group.iter().enumerate() {
                if gi != hold_gi {
                    continue;
                }
                let base = r * dim;
                let mut px = bx;
                let mut py = by;
                for j in 0..dim {
                    let z = (x_raw[base + j] - mean[j]) / std[j];
                    px += wx[j] * z;
                    py += wy[j] * z;
                }
                errs_x.push((px - yx[r]).abs());
                errs_y.push((py - yy[r]).abs());
            }
        }
        let mx = median(&mut errs_x);
        let my = median(&mut errs_y);
        if mx < best_ex {
            best_ex = mx;
            best_lx = lam;
        }
        if my < best_ey {
            best_ey = my;
            best_ly = lam;
        }
    }

    // Fit final models on all samples with the selected lambdas.
    let (weights_x, bias_x, _, _, mean, std) = solve_fold(
        &x_raw,
        &yx,
        &yy,
        &weights,
        &sample_group,
        dim,
        None,
        best_lx,
    )?;
    let (_, _, weights_y, bias_y, _, _) = solve_fold(
        &x_raw,
        &yx,
        &yy,
        &weights,
        &sample_group,
        dim,
        None,
        best_ly,
    )?;

    Some(RidgeMapper {
        feature_indices: feature_indices.to_vec(),
        use_squared,
        mean,
        std,
        weights_x,
        bias_x,
        weights_y,
        bias_y,
        lambda_x: best_lx,
        lambda_y: best_ly,
        median_err_x: best_ex,
        median_err_y: best_ey,
        passed: false,
    })
}

/// Evaluate a mapper on held-out verification samples and return `(median_err_x, median_err_y)`.
pub fn measure_error(mapper: &RidgeMapper, verify: &[Sample]) -> (f32, f32) {
    if verify.is_empty() {
        return (f32::INFINITY, f32::INFINITY);
    }
    let mut ex = Vec::with_capacity(verify.len());
    let mut ey = Vec::with_capacity(verify.len());
    for s in verify {
        let (px, py) = mapper.predict(&s.features);
        ex.push((px - s.target_x).abs());
        ey.push((py - s.target_y).abs());
    }
    (median(&mut ex), median(&mut ey))
}

/// Compute per-group median error so repair dots target the worst areas.
pub fn worst_groups(mapper: &RidgeMapper, samples: &[Sample], max_count: usize) -> Vec<(f32, f32)> {
    let mut by_group: Vec<(u32, f32, f32, Vec<f32>)> = Vec::new();
    for s in samples {
        let (px, py) = mapper.predict(&s.features);
        let err = ((px - s.target_x).powi(2) + (py - s.target_y).powi(2)).sqrt();
        if let Some(entry) = by_group.iter_mut().find(|e| e.0 == s.group_id) {
            entry.3.push(err);
        } else {
            by_group.push((s.group_id, s.target_x, s.target_y, vec![err]));
        }
    }
    let mut scored: Vec<(f32, f32, f32)> = by_group
        .into_iter()
        .map(|(_, tx, ty, mut errs)| (median(&mut errs), tx, ty))
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored
        .into_iter()
        .take(max_count)
        .map(|(_, tx, ty)| (tx, ty))
        .collect()
}

type FoldSolution = (Vec<f32>, f32, Vec<f32>, f32, Vec<f32>, Vec<f32>);

#[allow(clippy::too_many_arguments)]
fn solve_fold(
    x_raw: &[f32],
    yx: &[f32],
    yy: &[f32],
    weights: &[f32],
    sample_group: &[usize],
    dim: usize,
    hold_gi: Option<usize>,
    lambda: f32,
) -> Option<FoldSolution> {
    let mut wsum = 0.0f64;
    let mut mean = vec![0.0f64; dim];
    let mut yx_mean = 0.0f64;
    let mut yy_mean = 0.0f64;

    for (r, &gi) in sample_group.iter().enumerate() {
        if hold_gi == Some(gi) {
            continue;
        }
        let w = weights[r] as f64;
        wsum += w;
        yx_mean += w * yx[r] as f64;
        yy_mean += w * yy[r] as f64;
        let base = r * dim;
        for j in 0..dim {
            mean[j] += w * x_raw[base + j] as f64;
        }
    }
    if wsum <= 1e-12 {
        return None;
    }
    yx_mean /= wsum;
    yy_mean /= wsum;
    for m in &mut mean {
        *m /= wsum;
    }

    let mut var = vec![0.0f64; dim];
    for (r, &gi) in sample_group.iter().enumerate() {
        if hold_gi == Some(gi) {
            continue;
        }
        let w = weights[r] as f64;
        let base = r * dim;
        for j in 0..dim {
            let d = x_raw[base + j] as f64 - mean[j];
            var[j] += w * d * d;
        }
    }
    let std: Vec<f64> = var
        .into_iter()
        .map(|v| {
            let s = (v / wsum).sqrt();
            if s < 1e-6 { 1.0 } else { s }
        })
        .collect();

    // Form normal equations (X^T W X + lambda I) w = X^T W (y - y_mean).
    // Centering y leaves the intercept unpenalized.
    let mut a = vec![0.0f64; dim * dim];
    let mut bx = vec![0.0f64; dim];
    let mut by = vec![0.0f64; dim];
    let mut z = vec![0.0f64; dim];

    for (r, &gi) in sample_group.iter().enumerate() {
        if hold_gi == Some(gi) {
            continue;
        }
        let w = weights[r] as f64;
        let base = r * dim;
        for j in 0..dim {
            z[j] = (x_raw[base + j] as f64 - mean[j]) / std[j];
        }
        let dx = yx[r] as f64 - yx_mean;
        let dy = yy[r] as f64 - yy_mean;
        for i in 0..dim {
            let wzi = w * z[i];
            bx[i] += wzi * dx;
            by[i] += wzi * dy;
            let row = i * dim;
            for j in i..dim {
                a[row + j] += wzi * z[j];
            }
        }
    }
    for i in 0..dim {
        a[i * dim + i] += lambda as f64;
        for j in 0..i {
            a[i * dim + j] = a[j * dim + i];
        }
    }

    let wx = solve_linear_system(a.clone(), bx, dim)?;
    let wy = solve_linear_system(a, by, dim)?;

    Some((
        wx.into_iter().map(|v| v as f32).collect(),
        yx_mean as f32,
        wy.into_iter().map(|v| v as f32).collect(),
        yy_mean as f32,
        mean.into_iter().map(|v| v as f32).collect(),
        std.into_iter().map(|v| v as f32).collect(),
    ))
}

/// Gaussian elimination with partial pivoting for small dense systems (`n <= 24`).
fn solve_linear_system(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    for col in 0..n {
        let mut pivot = col;
        let mut max_abs = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_abs {
                max_abs = v;
                pivot = row;
            }
        }
        if max_abs < 1e-12 {
            return None;
        }
        if pivot != col {
            for k in col..n {
                a.swap(col * n + k, pivot * n + k);
            }
            b.swap(col, pivot);
        }
        let diag = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / diag;
            a[row * n + col] = 0.0;
            for k in (col + 1)..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in (i + 1)..n {
            s -= a[i * n + k] * x[k];
        }
        x[i] = s / a[i * n + i];
    }
    Some(x)
}

pub fn median(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return f32::INFINITY;
    }
    vals.sort_by(f32::total_cmp);
    let mid = vals.len() / 2;
    if vals.len().is_multiple_of(2) {
        0.5 * (vals[mid - 1] + vals[mid])
    } else {
        vals[mid]
    }
}
