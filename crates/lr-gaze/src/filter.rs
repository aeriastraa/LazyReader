//! One Euro filter, dead zone, and blink/loss hold (FIL-01 to FIL-03).

use crate::types::Quality;
use std::f32::consts::PI;

#[derive(Debug, Clone, Copy)]
pub struct FilterConfig {
    pub min_cutoff: f32,
    pub beta: f32,
    pub dead_zone_px: u32,
    pub screen_width_px: u32,
    pub screen_height_px: u32,
}

impl Default for FilterConfig {
    fn default() -> Self {
        Self {
            min_cutoff: 1.0,
            beta: 0.007,
            dead_zone_px: 24,
            screen_width_px: 1920,
            screen_height_px: 1080,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct OneEuro1D {
    prev_x: Option<f32>,
    prev_dx: f32,
    prev_t_ms: Option<u64>,
}

impl OneEuro1D {
    fn new() -> Self {
        Self {
            prev_x: None,
            prev_dx: 0.0,
            prev_t_ms: None,
        }
    }

    fn alpha(cutoff: f32, dt_s: f32) -> f32 {
        let tau = 1.0 / (2.0 * PI * cutoff.max(1e-4));
        1.0 / (1.0 + tau / dt_s.max(1e-4))
    }

    fn filter(&mut self, x: f32, t_ms: u64, min_cutoff: f32, beta: f32) -> f32 {
        let (Some(px), Some(pt)) = (self.prev_x, self.prev_t_ms) else {
            self.prev_x = Some(x);
            self.prev_dx = 0.0;
            self.prev_t_ms = Some(t_ms);
            return x;
        };
        let dt_s = ((t_ms.saturating_sub(pt)) as f32 / 1000.0).clamp(0.001, 0.5);
        let dx = (x - px) / dt_s;
        let a_d = Self::alpha(1.0, dt_s);
        let dx_hat = a_d * dx + (1.0 - a_d) * self.prev_dx;
        let cutoff = min_cutoff + beta * dx_hat.abs();
        let a = Self::alpha(cutoff, dt_s);
        let x_hat = a * x + (1.0 - a) * px;
        self.prev_x = Some(x_hat);
        self.prev_dx = dx_hat;
        self.prev_t_ms = Some(t_ms);
        x_hat
    }
}

/// 2D gaze smoother with One Euro filtering, pixel dead zone, and blink hold.
#[derive(Debug, Clone)]
pub struct GazeFilter {
    cfg: FilterConfig,
    fx: OneEuro1D,
    fy: OneEuro1D,
    last_out: Option<(f32, f32)>,
}

impl GazeFilter {
    pub fn new(cfg: FilterConfig) -> Self {
        Self {
            cfg,
            fx: OneEuro1D::new(),
            fy: OneEuro1D::new(),
            last_out: None,
        }
    }

    pub fn update_config(&mut self, cfg: FilterConfig) {
        self.cfg = cfg;
    }

    pub fn reset(&mut self) {
        self.fx = OneEuro1D::new();
        self.fy = OneEuro1D::new();
        self.last_out = None;
    }

    pub fn last(&self) -> Option<(f32, f32)> {
        self.last_out
    }

    /// Filter raw normalized gaze `(gx, gy)`. On blink/invalid quality, holds last position (FIL-03).
    pub fn update(
        &mut self,
        raw: Option<(f32, f32)>,
        quality: Quality,
        t_ms: u64,
    ) -> Option<(f32, f32)> {
        if quality != Quality::Good {
            return self.last_out;
        }
        let (gx, gy) = raw?;
        if !gx.is_finite() || !gy.is_finite() {
            return self.last_out;
        }
        let sx = self.fx.filter(gx, t_ms, self.cfg.min_cutoff, self.cfg.beta);
        let sy = self.fy.filter(gy, t_ms, self.cfg.min_cutoff, self.cfg.beta);

        if let Some((lx, ly)) = self.last_out {
            let dx_px = (sx - lx) * self.cfg.screen_width_px as f32;
            let dy_px = (sy - ly) * self.cfg.screen_height_px as f32;
            let dist_px = (dx_px * dx_px + dy_px * dy_px).sqrt();
            if dist_px < self.cfg.dead_zone_px as f32 {
                return Some((lx, ly));
            }
        }
        self.last_out = Some((sx, sy));
        Some((sx, sy))
    }
}
