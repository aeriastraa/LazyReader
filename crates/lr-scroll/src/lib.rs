//! Reading zones, safety gates, and native Windows SendInput wheel scrolling.
//! Never moves the system cursor (NEW-3).

use lr_config::ScrollConfig;
use lr_gaze::{AppState, Lock, Quality};

/// Pure scroll controller converting gaze coordinates into mouse-wheel deltas.
#[derive(Debug, Clone)]
pub struct ScrollController {
    cfg: ScrollConfig,
    last_t_ms: Option<u64>,
    accumulator: f32,
}

impl ScrollController {
    pub fn new(cfg: ScrollConfig) -> Self {
        Self {
            cfg,
            last_t_ms: None,
            accumulator: 0.0,
        }
    }

    pub fn update_config(&mut self, cfg: ScrollConfig) {
        self.cfg = cfg;
    }

    pub fn reset(&mut self) {
        self.last_t_ms = None;
        self.accumulator = 0.0;
    }

    /// Compute wheel delta for one update step (`+` = scroll up/reread, `-` = scroll down).
    /// Returns 0 immediately on any safety condition (SCR-01..03, CAL-13).
    pub fn step(
        &mut self,
        state: AppState,
        lock: Lock,
        quality: Quality,
        allow_reread: bool,
        gaze: Option<(f32, f32)>,
        t_ms: u64,
    ) -> i32 {
        let dt_s = self
            .last_t_ms
            .map(|p| (t_ms.saturating_sub(p) as f32 / 1000.0).clamp(0.0, 0.25))
            .unwrap_or(0.0);
        self.last_t_ms = Some(t_ms);

        // SCR-01 & SCR-02: stop immediately unless Reading + Locked + Good.
        if state != AppState::Reading || lock != Lock::Locked || quality != Quality::Good {
            self.accumulator = 0.0;
            return 0;
        }
        let Some((gx, gy)) = gaze else {
            self.accumulator = 0.0;
            return 0;
        };

        // SCR-03: looking clearly off-screen -> no scrolling.
        // Allow small edge overshoot (-0.08..=1.20) so glancing at the top/bottom line
        // doesn't cut off scrolling while looking off-monitor (-0.10) still stops.
        if !(-0.08..=1.08).contains(&gx) || !(-0.08..=1.20).contains(&gy) {
            self.accumulator = 0.0;
            return 0;
        }

        // Convert reading zone position into signed speed factor in [-1.0, 1.0].
        let factor = if gy >= self.cfg.bottom_zone {
            let span = (1.0 - self.cfg.bottom_zone).max(0.05);
            let t = ((gy - self.cfg.bottom_zone) / span).clamp(0.0, 1.0);
            -(0.40 + 0.60 * t)
        } else if gy <= self.cfg.top_zone && allow_reread {
            let span = self.cfg.top_zone.max(0.05);
            let t = ((self.cfg.top_zone - gy) / span).clamp(0.0, 1.0);
            0.40 + 0.60 * t
        } else {
            self.accumulator = 0.0;
            return 0;
        };

        // Convert px/sec into Windows WHEEL_DELTA (120 units per notch ~= 100 px).
        let wheel_per_sec = self.cfg.scroll_speed * (120.0 / 100.0);
        self.accumulator += factor * wheel_per_sec * dt_s;
        let out = self.accumulator as i32;
        if out.abs() >= 20 {
            self.accumulator -= out as f32;
            out
        } else {
            0
        }
    }
}

/// Dispatch a vertical wheel scroll via Windows `SendInput` without moving the cursor.
#[cfg(windows)]
pub fn send_wheel_scroll(delta: i32) {
    if delta == 0 {
        return;
    }
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_WHEEL, MOUSEINPUT, SendInput,
    };
    let input = INPUT {
        r#type: INPUT_MOUSE,
        Anonymous: INPUT_0 {
            mi: MOUSEINPUT {
                dx: 0,
                dy: 0,
                mouseData: delta as u32,
                dwFlags: MOUSEEVENTF_WHEEL,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    };
    unsafe {
        let _ = SendInput(&[input], std::mem::size_of::<INPUT>() as i32);
    }
}

#[cfg(not(windows))]
pub fn send_wheel_scroll(_delta: i32) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scr_01_02_03_safety_gates_stop_scrolling() {
        let mut sc = ScrollController::new(ScrollConfig::default());
        assert_eq!(
            sc.step(
                AppState::Reading,
                Lock::Locked,
                Quality::Good,
                true,
                Some((0.5, 0.9)),
                0
            ),
            0
        );
        // Active scroll down at bottom zone.
        let d = sc.step(
            AppState::Reading,
            Lock::Locked,
            Quality::Good,
            true,
            Some((0.5, 0.9)),
            200,
        );
        assert!(d < 0, "expected downward scroll delta, got {d}");

        // SCR-01: lost / no face stops immediately (within 200 ms -> instant 0).
        assert_eq!(
            sc.step(
                AppState::Reading,
                Lock::Lost,
                Quality::NoFace,
                true,
                Some((0.5, 0.9)),
                250
            ),
            0
        );
        // SCR-02: paused or Ambiguous stops scrolling.
        assert_eq!(
            sc.step(
                AppState::Paused,
                Lock::Locked,
                Quality::Good,
                true,
                Some((0.5, 0.9)),
                400
            ),
            0
        );
        assert_eq!(
            sc.step(
                AppState::Reading,
                Lock::Ambiguous,
                Quality::Good,
                true,
                Some((0.5, 0.9)),
                550
            ),
            0
        );
        // SCR-03: looking away from monitor stops scrolling.
        assert_eq!(
            sc.step(
                AppState::Reading,
                Lock::Locked,
                Quality::Good,
                true,
                Some((1.12, 0.9)),
                700
            ),
            0
        );
        assert_eq!(
            sc.step(
                AppState::Reading,
                Lock::Locked,
                Quality::Good,
                true,
                Some((0.5, -0.1)),
                850
            ),
            0
        );
        // Usable grade (allow_reread = false) disables scroll up.
        assert_eq!(
            sc.step(
                AppState::Reading,
                Lock::Locked,
                Quality::Good,
                false,
                Some((0.5, 0.1)),
                1000
            ),
            0
        );
        // Good grade allows scroll up.
        let up = sc.step(
            AppState::Reading,
            Lock::Locked,
            Quality::Good,
            true,
            Some((0.5, 0.1)),
            1200,
        );
        assert!(up > 0, "expected upward reread delta, got {up}");
        // Slight bottom-edge overshoot (1.08) still scrolls down instead of cutting off.
        let edge_down = sc.step(
            AppState::Reading,
            Lock::Locked,
            Quality::Good,
            true,
            Some((0.5, 1.08)),
            1400,
        );
        assert!(
            edge_down < 0,
            "expected downward edge scroll, got {edge_down}"
        );
        // Slight top-edge overshoot (-0.05) still scrolls up instead of cutting off.
        let edge_up = sc.step(
            AppState::Reading,
            Lock::Locked,
            Quality::Good,
            true,
            Some((0.5, -0.05)),
            1600,
        );
        assert!(edge_up > 0, "expected upward edge scroll, got {edge_up}");
    }
}
