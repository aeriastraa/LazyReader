//! Primary user face-lock logic (section 8.2).
//! Pure: takes bounding boxes and timestamps, returns lock state and matched face index.

use crate::types::{FaceBox, Lock};

/// Configuration thresholds for bystander rejection.
#[derive(Debug, Clone, Copy)]
pub struct LockConfig {
    pub min_iou: f32,
    pub max_size_delta: f32,
    pub auto_resume_ms: u64,
    pub stable_resume_ms: u64,
    pub pause_after_ms: u64,
}

impl Default for LockConfig {
    fn default() -> Self {
        Self {
            min_iou: 0.30,
            max_size_delta: 0.30,
            auto_resume_ms: 3_000,
            stable_resume_ms: 1_000,
            pause_after_ms: 10_000,
        }
    }
}

/// Result of a single lock update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LockUpdate {
    pub lock: Lock,
    /// Index into the input slice of the locked user face, if locked.
    pub matched_index: Option<usize>,
    /// True when the user has been missing longer than `pause_after_ms`.
    pub should_pause: bool,
    /// True when scrolling is safe right now.
    pub allow_scroll: bool,
}

/// Tracks one user by bounding-box position and size in memory only (NEW-8).
#[derive(Debug, Clone)]
pub struct UserLock {
    cfg: LockConfig,
    anchor: Option<FaceBox>,
    last_seen_ms: Option<u64>,
    reacquire_start_ms: Option<u64>,
    paused_by_absence: bool,
    setup_single_since_ms: Option<u64>,
}

impl UserLock {
    pub fn new(cfg: LockConfig) -> Self {
        Self {
            cfg,
            anchor: None,
            last_seen_ms: None,
            reacquire_start_ms: None,
            paused_by_absence: false,
            setup_single_since_ms: None,
        }
    }

    pub fn update_config(&mut self, cfg: LockConfig) {
        self.cfg = cfg;
    }

    pub fn anchor(&self) -> Option<FaceBox> {
        self.anchor
    }

    pub fn is_paused_by_absence(&self) -> bool {
        self.paused_by_absence
    }

    /// Clear any absence pause (e.g., user pressed `Ctrl+Alt+L` to resume).
    pub fn resume_from_hotkey(&mut self, now_ms: u64) {
        self.paused_by_absence = false;
        self.reacquire_start_ms = None;
        if self.anchor.is_some() {
            self.last_seen_ms = Some(now_ms);
        }
    }

    /// Reset the lock completely.
    pub fn reset(&mut self) {
        self.anchor = None;
        self.last_seen_ms = None;
        self.reacquire_start_ms = None;
        self.paused_by_absence = false;
        self.setup_single_since_ms = None;
    }

    /// Setup check (step 0): Start enables only after 1 s of exactly one visible face (BY-08).
    pub fn check_setup(&mut self, faces: &[FaceBox], now_ms: u64) -> (bool, Option<&'static str>) {
        match faces.len() {
            0 => {
                self.setup_single_since_ms = None;
                (false, Some("No face detected. Sit in front of the camera."))
            }
            1 => {
                let start = *self.setup_single_since_ms.get_or_insert(now_ms);
                if now_ms.saturating_sub(start) >= self.cfg.stable_resume_ms {
                    (true, None)
                } else {
                    (false, Some("Hold still for 1 second..."))
                }
            }
            _ => {
                self.setup_single_since_ms = None;
                (
                    false,
                    Some("More than one face is visible. Only one person should be in view."),
                )
            }
        }
    }

    /// Lock onto the sole visible face (call once setup check passes).
    pub fn lock_initial(&mut self, faces: &[FaceBox], now_ms: u64) -> bool {
        if faces.len() != 1 {
            return false;
        }
        self.anchor = Some(faces[0]);
        self.last_seen_ms = Some(now_ms);
        self.reacquire_start_ms = None;
        self.paused_by_absence = false;
        true
    }

    /// Check whether calibration should pause the dot timer because a bystander interferes.
    /// A small, separate face is ignored; an overlapping or similar-sized face pauses.
    pub fn calibration_interfered(&self, faces: &[FaceBox]) -> bool {
        let Some(anchor) = self.anchor else {
            return faces.len() > 1;
        };
        if faces.len() <= 1 {
            return false;
        }
        let anchor_area = anchor.area().max(1e-6);
        let mut matched_idx = None;
        let mut best_score = -1.0f32;
        for (i, f) in faces.iter().enumerate() {
            let iou = anchor.iou(*f);
            let sd = anchor.size_delta(*f);
            if iou >= self.cfg.min_iou && sd < self.cfg.max_size_delta && iou > best_score {
                best_score = iou;
                matched_idx = Some(i);
            }
        }
        for (i, f) in faces.iter().enumerate() {
            if Some(i) == matched_idx {
                continue;
            }
            let overlaps = anchor.iou(*f) >= 0.05;
            let similar_size = f.area() >= anchor_area * 0.55;
            if overlaps || similar_size {
                return true;
            }
        }
        false
    }

    /// Update lock state from the latest detected faces.
    pub fn update(&mut self, faces: &[FaceBox], now_ms: u64) -> LockUpdate {
        let Some(anchor) = self.anchor else {
            return LockUpdate {
                lock: Lock::Lost,
                matched_index: None,
                should_pause: false,
                allow_scroll: false,
            };
        };

        if self.paused_by_absence {
            return LockUpdate {
                lock: Lock::Lost,
                matched_index: None,
                should_pause: true,
                allow_scroll: false,
            };
        }

        let absent_ms = self
            .last_seen_ms
            .map(|t| now_ms.saturating_sub(t))
            .unwrap_or(0);

        // If already missing for longer than pause_after_ms, latch pause until hotkey (BY-07).
        if absent_ms > self.cfg.pause_after_ms {
            self.paused_by_absence = true;
            self.reacquire_start_ms = None;
            return LockUpdate {
                lock: Lock::Lost,
                matched_index: None,
                should_pause: true,
                allow_scroll: false,
            };
        }

        // Find all faces matching the anchor by IoU and size delta.
        let mut candidates = Vec::new();
        for (i, f) in faces.iter().enumerate() {
            if anchor.iou(*f) >= self.cfg.min_iou && anchor.size_delta(*f) < self.cfg.max_size_delta
            {
                candidates.push(i);
            }
        }

        // Two or more candidates could be the user -> Ambiguous, hold (BY-03).
        if candidates.len() >= 2 {
            self.reacquire_start_ms = None;
            return LockUpdate {
                lock: Lock::Ambiguous,
                matched_index: None,
                should_pause: false,
                allow_scroll: false,
            };
        }

        // Matched a single candidate matching the anchor.
        if let Some(&idx) = candidates.first() {
            let matched = faces[idx];
            if absent_ms <= self.cfg.auto_resume_ms {
                // Smoothly follow (BY-05) and update anchor gently to resist drift while staying locked.
                self.anchor = Some(blend_box(anchor, matched, 0.35));
                self.last_seen_ms = Some(now_ms);
                self.reacquire_start_ms = None;
                return LockUpdate {
                    lock: Lock::Locked,
                    matched_index: Some(idx),
                    should_pause: false,
                    allow_scroll: true,
                };
            }

            // Gone 3..=10 s: resume only if there is exactly ONE face stable for 1 s (BY-06).
            if faces.len() == 1 {
                let start = *self.reacquire_start_ms.get_or_insert(now_ms);
                if now_ms.saturating_sub(start) >= self.cfg.stable_resume_ms {
                    self.anchor = Some(matched);
                    self.last_seen_ms = Some(now_ms);
                    self.reacquire_start_ms = None;
                    return LockUpdate {
                        lock: Lock::Locked,
                        matched_index: Some(idx),
                        should_pause: false,
                        allow_scroll: true,
                    };
                }
            } else {
                self.reacquire_start_ms = None;
            }

            return LockUpdate {
                lock: Lock::Lost,
                matched_index: None,
                should_pause: false,
                allow_scroll: false,
            };
        }

        // No candidate matched the anchor! Never switch to another face (BY-04).
        self.reacquire_start_ms = None;
        LockUpdate {
            lock: Lock::Lost,
            matched_index: None,
            should_pause: false,
            allow_scroll: false,
        }
    }
}

fn blend_box(a: FaceBox, b: FaceBox, alpha: f32) -> FaceBox {
    let t = alpha.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    FaceBox {
        x: a.x * inv + b.x * t,
        y: a.y * inv + b.y * t,
        w: a.w * inv + b.w * t,
        h: a.h * inv + b.h * t,
        score: b.score,
    }
}
