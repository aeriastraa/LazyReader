//! 5x5 calibration sequence, precision boundary dots, head round, verify, repair,
//! retry/timeout logic, and eye-rest pause (section 6). Pure: takes time and EyeFrame.

use crate::ridge::{
    CalibrationGrade, CalibrationProfile, CompactSample, Sample, evaluate_grade, fit_best_mapper,
    measure_error, median, worst_groups,
};
use crate::types::{EyeFrame, Quality, feat};
use lr_config::{CalibrationConfig, GlassesMode};

pub const GRID_COORDS: [f32; 5] = [0.10, 0.30, 0.50, 0.70, 0.90];
pub const MAX_GRID_FAILURES: usize = 5; // NEW-2
pub const REST_AFTER_DOT_INDEX: usize = 13;
pub const REST_DURATION_MS: u64 = 1_500;
pub const HEAD_ROUND_DURATION_MS: u64 = 6_000;
pub const HEAD_ROUND_GROUP_ID: u32 = 9_000;

/// Return the 25 canonical 5x5 grid points (CAL-14).
pub fn grid_points_5x5() -> Vec<(f32, f32)> {
    let mut pts = Vec::with_capacity(25);
    for &y in &GRID_COORDS {
        for &x in &GRID_COORDS {
            pts.push((x, y));
        }
    }
    pts
}

/// Deterministic Fisher-Yates shuffle using a simple xorshift64 seed (no extra crate).
pub fn shuffled_grid_points(seed: u64) -> Vec<(f32, f32)> {
    let mut pts = grid_points_5x5();
    let mut s = if seed == 0 {
        0x9E37_79B9_7F4A_7C15
    } else {
        seed
    };
    for i in (1..pts.len()).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let j = (s as usize) % (i + 1);
        pts.swap(i, j);
    }
    pts
}

/// 12 precision boundary dots (step 2).
pub fn precision_points() -> Vec<(f32, f32)> {
    let xs = [0.30, 0.50, 0.70];
    let ys = [0.15, 0.27, 0.66, 0.80];
    let mut pts = Vec::with_capacity(12);
    for &y in &ys {
        for &x in &xs {
            pts.push((x, y));
        }
    }
    pts
}

/// 4 unused verification points (step 3).
pub fn verify_points() -> [(f32, f32); 4] {
    [(0.40, 0.20), (0.60, 0.74), (0.25, 0.55), (0.75, 0.88)]
}

/// 4 different verification points used after a repair round.
pub fn repair_verify_points() -> [(f32, f32); 4] {
    [(0.20, 0.22), (0.80, 0.25), (0.35, 0.82), (0.65, 0.42)]
}

/// Active phase of calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalibPhase {
    Grid,
    Rest,
    Precision,
    HeadRound,
    Verify,
    Repair,
    RepairVerify,
    Done,
    Aborted,
}

/// Snapshot for rendering the calibration UI.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibView {
    pub phase: CalibPhase,
    pub dot: Option<(f32, f32)>,
    pub fill: f32,
    pub step_index: usize,
    pub step_total: usize,
    pub message: &'static str,
    pub failed_grid_dots: usize,
    pub result_grade: Option<CalibrationGrade>,
    pub profile: Option<CalibrationProfile>,
}

/// Pure calibration state machine.
#[derive(Debug, Clone)]
pub struct CalibrationSession {
    cfg: CalibrationConfig,
    monitor_id: String,
    width: u32,
    height: u32,
    glasses_mode: GlassesMode,

    phase: CalibPhase,
    queue: Vec<(f32, f32)>,
    cursor: usize,
    next_group_id: u32,
    current_group_id: u32,
    dot_start_ms: Option<u64>,
    rest_start_ms: Option<u64>,
    pause_accum_ms: u64,
    last_frame_ms: Option<u64>,
    retried_current: bool,
    noisy_repeated: Vec<u32>,
    failed_grid_dots: usize,
    did_rest: bool,
    did_repair: bool,

    current_samples: Vec<Sample>,
    train_samples: Vec<Sample>,
    verify_samples: Vec<Sample>,
    open_ratios: Vec<f32>,
    prev_iris: Option<[f32; 4]>,

    message: &'static str,
    result_grade: Option<CalibrationGrade>,
    profile: Option<CalibrationProfile>,
}

impl CalibrationSession {
    pub fn new(
        cfg: CalibrationConfig,
        monitor_id: String,
        width: u32,
        height: u32,
        glasses_mode: GlassesMode,
        seed: u64,
    ) -> Self {
        let queue = shuffled_grid_points(seed);
        Self {
            cfg,
            monitor_id,
            width,
            height,
            glasses_mode,
            phase: CalibPhase::Grid,
            queue,
            cursor: 0,
            next_group_id: 1,
            current_group_id: 1,
            dot_start_ms: None,
            rest_start_ms: None,
            pause_accum_ms: 0,
            last_frame_ms: None,
            retried_current: false,
            noisy_repeated: Vec::new(),
            failed_grid_dots: 0,
            did_rest: false,
            did_repair: false,
            current_samples: Vec::new(),
            train_samples: Vec::new(),
            verify_samples: Vec::new(),
            open_ratios: Vec::new(),
            prev_iris: None,
            message: "Sit as you normally read. Look at each dot until it fills.",
            result_grade: None,
            profile: None,
        }
    }

    pub fn phase(&self) -> CalibPhase {
        self.phase
    }

    pub fn failed_grid_dots(&self) -> usize {
        self.failed_grid_dots
    }

    pub fn profile(&self) -> Option<&CalibrationProfile> {
        self.profile.as_ref()
    }

    pub fn take_profile(&mut self) -> Option<CalibrationProfile> {
        self.profile.take()
    }

    /// Cancel calibration cleanly (CAL-09).
    pub fn cancel(&mut self) {
        self.phase = CalibPhase::Aborted;
        self.message = "Calibration cancelled. Previous calibration kept.";
    }

    /// Restart the current dot cleanly (Spacebar or click if you blinked or looked away).
    pub fn restart_current_dot(&mut self, now_ms: u64) {
        if matches!(
            self.phase,
            CalibPhase::Grid
                | CalibPhase::Precision
                | CalibPhase::Verify
                | CalibPhase::Repair
                | CalibPhase::RepairVerify
        ) {
            self.current_samples.clear();
            self.prev_iris = None;
            self.reset_dot_timer(now_ms);
            self.message = "Restarted dot — hold your eyes steady on the dot.";
        }
    }

    pub fn view(&self) -> CalibView {
        let dot = match self.phase {
            CalibPhase::Grid
            | CalibPhase::Precision
            | CalibPhase::Verify
            | CalibPhase::Repair
            | CalibPhase::RepairVerify => self.queue.get(self.cursor).copied(),
            CalibPhase::HeadRound => Some((0.5, 0.5)),
            _ => None,
        };
        let fill = if self.phase == CalibPhase::HeadRound {
            if let (Some(start), Some(now)) = (self.dot_start_ms, self.last_frame_ms) {
                (now.saturating_sub(start)
                    .saturating_sub(self.pause_accum_ms) as f32
                    / HEAD_ROUND_DURATION_MS as f32)
                    .clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else {
            (self.current_samples.len() as f32 / self.cfg.min_samples.max(1) as f32).clamp(0.0, 1.0)
        };
        CalibView {
            phase: self.phase,
            dot,
            fill,
            step_index: self.cursor + usize::from(dot.is_some()),
            step_total: self.queue.len(),
            message: self.message,
            failed_grid_dots: self.failed_grid_dots,
            result_grade: self.result_grade,
            profile: self.profile.clone(),
        }
    }

    /// Advance the calibration state machine with one camera frame.
    /// `bystander_interfering` pauses the dot timer and rejects samples (BY-12).
    pub fn step(&mut self, frame: &EyeFrame, bystander_interfering: bool) -> CalibView {
        if matches!(self.phase, CalibPhase::Done | CalibPhase::Aborted) {
            return self.view();
        }

        let dt_ms = self
            .last_frame_ms
            .map(|p| frame.t_ms.saturating_sub(p))
            .unwrap_or(0);
        self.last_frame_ms = Some(frame.t_ms);

        // Eye rest pause after dot 13.
        if self.phase == CalibPhase::Rest {
            let start = *self.rest_start_ms.get_or_insert(frame.t_ms);
            if frame.t_ms.saturating_sub(start) >= REST_DURATION_MS {
                self.phase = CalibPhase::Grid;
                self.rest_start_ms = None;
                self.reset_dot_timer(frame.t_ms);
                self.message = "Sit as you normally read. Look at each dot until it fills.";
            }
            return self.view();
        }

        let dot_start = *self.dot_start_ms.get_or_insert(frame.t_ms);

        // Pause timer if bystander interferes (BY-12) or face is covered (HF-14).
        if bystander_interfering {
            self.pause_accum_ms = self.pause_accum_ms.saturating_add(dt_ms);
            self.message = "Someone else is in view.";
            return self.view();
        }
        if frame.quality == Quality::Covered {
            self.pause_accum_ms = self.pause_accum_ms.saturating_add(dt_ms);
            self.message = "Face or eyes are covered. Hold still with both eyes visible.";
            return self.view();
        }

        let elapsed_ms = frame
            .t_ms
            .saturating_sub(dot_start)
            .saturating_sub(self.pause_accum_ms);

        // Handle HeadRound (6 seconds looking at center while moving head slightly).
        if self.phase == CalibPhase::HeadRound {
            self.message = "Keep looking at the dot and move your head a little.";
            if elapsed_ms >= self.cfg.settle_ms
                && frame.quality == Quality::Good
                && let Some(features) = frame.features
            {
                self.train_samples.push(Sample {
                    group_id: HEAD_ROUND_GROUP_ID,
                    target_x: 0.5,
                    target_y: 0.5,
                    features,
                    eyes: frame.eyes,
                });
                self.open_ratios
                    .push(0.5 * (features[feat::LEFT_OPEN] + features[feat::RIGHT_OPEN]));
            }
            if elapsed_ms >= HEAD_ROUND_DURATION_MS {
                self.start_verify();
            }
            return self.view();
        }

        let Some(&(tx, ty)) = self.queue.get(self.cursor) else {
            self.advance_phase(frame.t_ms);
            return self.view();
        };

        // Restore phase prompt.
        self.message = match self.phase {
            CalibPhase::Grid => "Sit as you normally read. Look at each dot until it fills.",
            CalibPhase::Precision => "A few more dots to make scrolling accurate.",
            CalibPhase::Verify | CalibPhase::RepairVerify => "Checking accuracy...",
            CalibPhase::Repair => "Refining a few areas for better accuracy.",
            _ => self.message,
        };

        // Collect valid samples ONLY after settle_ms (CAL-08) AND while iris is steady (fixation gate).
        if elapsed_ms >= self.cfg.settle_ms
            && frame.quality == Quality::Good
            && let Some(features) = frame.features
        {
            let iris = [
                features[feat::LEFT_U],
                features[feat::LEFT_V],
                features[feat::RIGHT_U],
                features[feat::RIGHT_V],
            ];
            let moving = self.phase != CalibPhase::Precision
                && self
                    .prev_iris
                    .map(|p| {
                        let mut max_d = 0.0f32;
                        for i in 0..4 {
                            max_d = max_d.max((iris[i] - p[i]).abs());
                        }
                        // Reject rapid eye motion (saccades / glancing away) while allowing natural noise.
                        max_d > 0.06
                    })
                    .unwrap_or(false);
            self.prev_iris = Some(iris);

            if moving {
                self.message = "Hold your eyes steady on the dot...";
            } else {
                self.current_samples.push(Sample {
                    group_id: self.current_group_id,
                    target_x: tx,
                    target_y: ty,
                    features,
                    eyes: frame.eyes,
                });
                self.open_ratios
                    .push(0.5 * (features[feat::LEFT_OPEN] + features[feat::RIGHT_OPEN]));
            }
        }

        // Collected enough samples for this dot!
        if self.current_samples.len() >= self.cfg.min_samples {
            // In Precision phase, repeat a noisy dot ONCE only (CAL-11).
            if self.phase == CalibPhase::Precision
                && !self.noisy_repeated.contains(&self.current_group_id)
                && is_dot_noisy(&self.current_samples)
            {
                self.noisy_repeated.push(self.current_group_id);
                self.current_samples.clear();
                self.prev_iris = None;
                self.reset_dot_timer(frame.t_ms);
                self.message = "Holding a bit steadier for this dot...";
                return self.view();
            }

            let collected = trim_iris_outliers(std::mem::take(&mut self.current_samples));
            self.prev_iris = None;
            match self.phase {
                CalibPhase::Verify | CalibPhase::RepairVerify => {
                    self.verify_samples.extend(collected)
                }
                _ => self.train_samples.extend(collected),
            }
            self.retried_current = false;
            self.cursor += 1;
            self.next_group_id += 1;
            self.current_group_id = self.next_group_id;

            // Pause briefly after dot 13 during Grid.
            if self.phase == CalibPhase::Grid
                && !self.did_rest
                && self.cursor == REST_AFTER_DOT_INDEX
            {
                self.did_rest = true;
                self.phase = CalibPhase::Rest;
                self.rest_start_ms = Some(frame.t_ms);
                self.message = "Rest your eyes for a moment...";
                return self.view();
            }

            if self.cursor >= self.queue.len() {
                self.advance_phase(frame.t_ms);
            } else {
                self.reset_dot_timer(frame.t_ms);
            }
            return self.view();
        }

        // Check per-dot timeout.
        let timeout_ms = self.cfg.point_timeout_seconds.saturating_mul(1000);
        if elapsed_ms >= timeout_ms {
            if !self.retried_current {
                self.retried_current = true;
                self.current_samples.clear();
                self.reset_dot_timer(frame.t_ms);
                self.message = "Trying that dot once more. Look straight at it.";
            } else {
                self.retried_current = false;
                self.current_samples.clear();
                if self.phase == CalibPhase::Grid {
                    self.failed_grid_dots += 1;
                    // NEW-2 / CAL-15: abort if more than 5 grid dots fail after retry.
                    if self.failed_grid_dots > MAX_GRID_FAILURES {
                        self.phase = CalibPhase::Aborted;
                        self.result_grade = Some(CalibrationGrade::Failed);
                        self.message = "Too many dots timed out. Check lighting, glare, and camera distance, then retry.";
                        return self.view();
                    }
                }
                self.cursor += 1;
                self.next_group_id += 1;
                self.current_group_id = self.next_group_id;
                if self.cursor >= self.queue.len() {
                    self.advance_phase(frame.t_ms);
                } else {
                    self.reset_dot_timer(frame.t_ms);
                }
            }
        }

        self.view()
    }

    fn reset_dot_timer(&mut self, now_ms: u64) {
        self.dot_start_ms = Some(now_ms);
        self.pause_accum_ms = 0;
    }

    fn advance_phase(&mut self, now_ms: u64) {
        match self.phase {
            CalibPhase::Grid => {
                if self.cfg.precision_step {
                    self.phase = CalibPhase::Precision;
                    self.queue = precision_points();
                    self.cursor = 0;
                    self.reset_dot_timer(now_ms);
                    self.message = "A few more dots to make scrolling accurate.";
                } else {
                    self.start_verify();
                }
            }
            CalibPhase::Precision => {
                self.phase = CalibPhase::HeadRound;
                self.queue.clear();
                self.cursor = 0;
                self.reset_dot_timer(now_ms);
                self.message = "Keep looking at the dot and move your head a little.";
            }
            CalibPhase::Verify | CalibPhase::RepairVerify => {
                self.finish_or_repair(now_ms);
            }
            CalibPhase::Repair => {
                self.phase = CalibPhase::RepairVerify;
                self.queue = repair_verify_points().to_vec();
                self.verify_samples.clear();
                self.cursor = 0;
                self.reset_dot_timer(now_ms);
                self.message = "Re-checking accuracy...";
            }
            _ => {}
        }
    }

    fn start_verify(&mut self) {
        self.phase = CalibPhase::Verify;
        self.queue = verify_points().to_vec();
        self.verify_samples.clear();
        self.cursor = 0;
        self.dot_start_ms = self.last_frame_ms;
        self.pause_accum_ms = 0;
        self.message = "Checking accuracy...";
    }

    fn finish_or_repair(&mut self, now_ms: u64) {
        let Some(mut both) = fit_best_mapper(&self.train_samples, &feat::BOTH_IDXS, true) else {
            self.phase = CalibPhase::Done;
            self.result_grade = Some(CalibrationGrade::Failed);
            self.message = "Not enough valid samples. Check lighting and try again.";
            return;
        };

        let (err_x, err_y) = measure_error(&both, &self.verify_samples);
        let grade = evaluate_grade(err_x, err_y, self.cfg.good_vertical_error);

        // One repair round if initial verify failed.
        if grade == CalibrationGrade::Failed && !self.did_repair && !self.verify_samples.is_empty()
        {
            self.did_repair = true;
            let worst = worst_groups(&both, &self.verify_samples, 6);
            if !worst.is_empty() {
                // Keep verify samples as additional training data after repair? No, keep verify separate.
                self.phase = CalibPhase::Repair;
                self.queue = worst;
                self.cursor = 0;
                self.reset_dot_timer(now_ms);
                self.message = "Refining a few areas for better accuracy.";
                return;
            }
        }

        both.median_err_x = err_x;
        both.median_err_y = err_y;
        both.passed = grade.should_save();

        // Fit one-eye fallback mappers (NEW-11, GL-05/06). Each must pass limits on its own.
        let left_only =
            fit_best_mapper(&self.train_samples, &feat::LEFT_ONLY_IDXS, false).map(|mut m| {
                let (ex, ey) = measure_error(&m, &self.verify_samples);
                m.median_err_x = ex;
                m.median_err_y = ey;
                m.passed = evaluate_grade(ex, ey, self.cfg.good_vertical_error).should_save();
                m
            });
        let right_only =
            fit_best_mapper(&self.train_samples, &feat::RIGHT_ONLY_IDXS, false).map(|mut m| {
                let (ex, ey) = measure_error(&m, &self.verify_samples);
                m.median_err_x = ex;
                m.median_err_y = ey;
                m.passed = evaluate_grade(ex, ey, self.cfg.good_vertical_error).should_save();
                m
            });

        let open_eye_median = {
            let mut r = self.open_ratios.clone();
            if r.is_empty() { 0.28 } else { median(&mut r) }
        };

        let adapt_samples = summarize_per_group(&self.train_samples);
        self.result_grade = Some(grade);
        self.phase = CalibPhase::Done;
        match grade {
            CalibrationGrade::Good => {
                self.message = "Ready. Press Ctrl+Alt+L to pause, Ctrl+Alt+K to recenter.";
                self.profile = Some(CalibrationProfile {
                    version: CalibrationProfile::CURRENT_VERSION,
                    monitor_id: self.monitor_id.clone(),
                    width: self.width,
                    height: self.height,
                    glasses_mode: self.glasses_mode.as_str().to_string(),
                    grade,
                    median_err_x: err_x,
                    median_err_y: err_y,
                    open_eye_median,
                    offset_x: 0.0,
                    offset_y: 0.0,
                    adapt_samples,
                    both,
                    left_only,
                    right_only,
                });
            }
            CalibrationGrade::Usable => {
                self.message = "Saved (Usable). Scroll-up is off because vertical error exceeded the Good limit.";
                self.profile = Some(CalibrationProfile {
                    version: CalibrationProfile::CURRENT_VERSION,
                    monitor_id: self.monitor_id.clone(),
                    width: self.width,
                    height: self.height,
                    glasses_mode: self.glasses_mode.as_str().to_string(),
                    grade,
                    median_err_x: err_x,
                    median_err_y: err_y,
                    open_eye_median,
                    offset_x: 0.0,
                    offset_y: 0.0,
                    adapt_samples,
                    both,
                    left_only,
                    right_only,
                });
            }
            CalibrationGrade::Failed => {
                self.message = "Calibration did not pass accuracy limits. Check light, glare, and distance, then retry.";
                self.profile = None;
            }
        }
    }
}

/// Detect whether samples for a precision dot have excessive iris jitter.
fn is_dot_noisy(samples: &[Sample]) -> bool {
    if samples.len() < 4 {
        return false;
    }
    let mut std_sum = 0.0f32;
    for idx in [feat::LEFT_U, feat::LEFT_V, feat::RIGHT_U, feat::RIGHT_V] {
        let mean = samples.iter().map(|s| s.features[idx]).sum::<f32>() / samples.len() as f32;
        let var = samples
            .iter()
            .map(|s| (s.features[idx] - mean).powi(2))
            .sum::<f32>()
            / samples.len() as f32;
        std_sum += var.sqrt();
    }
    (std_sum / 4.0) > 0.08
}

/// Remove the 20% farthest iris outliers from a completed dot's samples before ridge fitting.
fn trim_iris_outliers(mut samples: Vec<Sample>) -> Vec<Sample> {
    if samples.len() < 8 {
        return samples;
    }
    let mut med = [0.0f32; 4];
    for (k, &idx) in [feat::LEFT_U, feat::LEFT_V, feat::RIGHT_U, feat::RIGHT_V]
        .iter()
        .enumerate()
    {
        let mut vals: Vec<f32> = samples.iter().map(|s| s.features[idx]).collect();
        med[k] = median(&mut vals);
    }
    let mut scored: Vec<(f32, usize)> = samples
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let d = (s.features[feat::LEFT_U] - med[0]).powi(2)
                + (s.features[feat::LEFT_V] - med[1]).powi(2)
                + (s.features[feat::RIGHT_U] - med[2]).powi(2)
                + (s.features[feat::RIGHT_V] - med[3]).powi(2);
            (d, i)
        })
        .collect();
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    let keep = (samples.len() * 4 / 5).max(5);
    let mut keep_flags = vec![false; samples.len()];
    for &(_, i) in scored.iter().take(keep) {
        keep_flags[i] = true;
    }
    let mut out = Vec::with_capacity(keep);
    for (i, s) in samples.drain(..).enumerate() {
        if keep_flags[i] {
            out.push(s);
        }
    }
    out
}

/// Condense calibration training samples to 1 median numeric vector per dot position
/// (max 48 anchors) so future click-to-teach updates preserve full-screen geometry.
fn summarize_per_group(samples: &[Sample]) -> Vec<CompactSample> {
    let mut groups: Vec<u32> = samples.iter().map(|s| s.group_id).collect();
    groups.sort_unstable();
    groups.dedup();

    let mut out = Vec::with_capacity(groups.len().min(48));
    for gid in groups.into_iter().take(48) {
        let bucket: Vec<&Sample> = samples.iter().filter(|s| s.group_id == gid).collect();
        if bucket.is_empty() {
            continue;
        }
        let mut features = [0.0f32; feat::DIM];
        for (idx, feat_out) in features.iter_mut().enumerate() {
            let mut vals: Vec<f32> = bucket.iter().map(|s| s.features[idx]).collect();
            *feat_out = median(&mut vals);
        }
        out.push(CompactSample {
            group_id: gid,
            target_x: bucket[0].target_x,
            target_y: bucket[0].target_y,
            features,
        });
    }
    out
}
