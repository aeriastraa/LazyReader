//! Eye icon state machine with priority order, hysteresis, hold time, and mirror mode (section 7).

use crate::types::{AppState, EyeIconState, Quality};

/// Configuration for the eye icon state machine.
#[derive(Debug, Clone, Copy)]
pub struct IconStateConfig {
    pub hold_ms: u64,
    pub blink_min_ms: u64,
    pub lost_ms: u64,
    pub mirror: bool,
    pub margin: f32,
}

impl Default for IconStateConfig {
    fn default() -> Self {
        Self {
            hold_ms: 150,
            blink_min_ms: 150,
            lost_ms: 500,
            mirror: false,
            margin: 0.03,
        }
    }
}

/// Pure state machine producing which of the 9 SVG icons to display.
#[derive(Debug, Clone)]
pub struct EyeIconMachine {
    cfg: IconStateConfig,
    current_dir: EyeIconState,
    pending_dir: Option<(EyeIconState, u64)>,
    blink_since_ms: Option<u64>,
    lost_since_ms: Option<u64>,
}

impl EyeIconMachine {
    pub fn new(cfg: IconStateConfig) -> Self {
        Self {
            cfg,
            current_dir: EyeIconState::Center,
            pending_dir: None,
            blink_since_ms: None,
            lost_since_ms: None,
        }
    }

    pub fn update_config(&mut self, cfg: IconStateConfig) {
        self.cfg = cfg;
    }

    /// Compute the icon to display. Priority: Stop > Pause > Lost > Blink > Direction.
    /// Returns `None` during `Calibrating` (floating icon hidden, OVL-05).
    pub fn update(
        &mut self,
        state: AppState,
        quality: Quality,
        gaze: Option<(f32, f32)>,
        t_ms: u64,
    ) -> Option<EyeIconState> {
        match state {
            AppState::Calibrating => return None,
            AppState::Idle => {
                self.blink_since_ms = None;
                self.lost_since_ms = None;
                self.pending_dir = None;
                return Some(EyeIconState::Stop);
            }
            AppState::Paused => {
                self.blink_since_ms = None;
                self.lost_since_ms = None;
                self.pending_dir = None;
                return Some(EyeIconState::Pause);
            }
            AppState::FaceLost => {
                self.blink_since_ms = None;
                return Some(EyeIconState::Lost);
            }
            AppState::Reading => {}
        }

        // Lost check (500 ms default).
        if matches!(quality, Quality::NoFace | Quality::Covered) {
            self.blink_since_ms = None;
            let start = *self.lost_since_ms.get_or_insert(t_ms);
            if t_ms.saturating_sub(start) >= self.cfg.lost_ms {
                return Some(EyeIconState::Lost);
            }
            return Some(self.current_dir);
        }
        self.lost_since_ms = None;

        // Blink check (150 ms minimum duration).
        if quality == Quality::Blink {
            let start = *self.blink_since_ms.get_or_insert(t_ms);
            if t_ms.saturating_sub(start) >= self.cfg.blink_min_ms {
                return Some(EyeIconState::Blink);
            }
            return Some(self.current_dir);
        }
        self.blink_since_ms = None;

        // Direction with hysteresis and hold time.
        let Some((gx, gy)) = gaze else {
            return Some(self.current_dir);
        };
        let gx = if self.cfg.mirror { 1.0 - gx } else { gx };
        let candidate = classify_direction(gx, gy, self.current_dir, self.cfg.margin);

        if candidate == self.current_dir {
            self.pending_dir = None;
            return Some(self.current_dir);
        }
        match self.pending_dir {
            Some((dir, since)) if dir == candidate => {
                if t_ms.saturating_sub(since) >= self.cfg.hold_ms {
                    self.current_dir = candidate;
                    self.pending_dir = None;
                }
            }
            _ => {
                self.pending_dir = Some((candidate, t_ms));
            }
        }
        Some(self.current_dir)
    }
}

/// Classify gaze `(x, y)` into Left/Right/Up/Down/Center with boundary hysteresis (0.03 margin).
/// In a corner, chooses whichever axis is farther from center `(0.5, 0.5)`.
fn classify_direction(x: f32, y: f32, prev: EyeIconState, margin: f32) -> EyeIconState {
    let low_enter = 0.33;
    let high_enter = 0.67;
    let low_exit = low_enter + margin;
    let high_exit = high_enter - margin;

    let left = if prev == EyeIconState::Left {
        x < low_exit
    } else {
        x < low_enter
    };
    let right = if prev == EyeIconState::Right {
        x > high_exit
    } else {
        x > high_enter
    };
    let up = if prev == EyeIconState::Up {
        y < low_exit
    } else {
        y < low_enter
    };
    let down = if prev == EyeIconState::Down {
        y > high_exit
    } else {
        y > high_enter
    };

    let horiz = if left {
        Some(EyeIconState::Left)
    } else if right {
        Some(EyeIconState::Right)
    } else {
        None
    };
    let vert = if up {
        Some(EyeIconState::Up)
    } else if down {
        Some(EyeIconState::Down)
    } else {
        None
    };

    match (horiz, vert) {
        (Some(h), Some(v)) => {
            if (x - 0.5).abs() >= (y - 0.5).abs() {
                h
            } else {
                v
            }
        }
        (Some(h), None) => h,
        (None, Some(v)) => v,
        (None, None) => EyeIconState::Center,
    }
}
