//! Configuration structs, clamping, legacy migration, and atomic TOML persistence.

use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Screen corner where the floating eye icon is anchored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Corner {
    TopLeft,
    TopRight,
    BottomLeft,
    #[default]
    BottomRight,
}

/// Glasses profile selector per monitor and resolution (NEW-10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum GlassesMode {
    #[default]
    WithoutGlasses,
    WithGlasses,
}

impl GlassesMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WithoutGlasses => "no_glasses",
            Self::WithGlasses => "with_glasses",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::WithoutGlasses => "Without glasses",
            Self::WithGlasses => "With glasses",
        }
    }
}

/// Top-level application configuration matching section 9 of the plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct AppConfig {
    pub calibration: CalibrationConfig,
    pub eye_icon: EyeIconConfig,
    pub tracking: TrackingConfig,
    pub smoothing: SmoothingConfig,
    pub scroll: ScrollConfig,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CalibrationConfig {
    /// Fixed at 5 for version 1 (NEW-1).
    pub grid: u8,
    /// Milliseconds discarded after a new dot appears (300..=1000).
    pub settle_ms: u64,
    /// Minimum valid samples per dot (10..=60).
    pub min_samples: usize,
    /// Timeout per dot in seconds (4..=15).
    pub point_timeout_seconds: u64,
    /// Whether to run step 2 precision boundary dots + head round.
    pub precision_step: bool,
    /// Vertical error threshold for "Good" result (0.02..=0.10).
    pub good_vertical_error: f32,
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            grid: 5,
            settle_ms: 500,
            min_samples: 15,
            point_timeout_seconds: 6,
            precision_step: true,
            good_vertical_error: 0.05,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EyeIconConfig {
    pub floating: bool,
    pub corner: Corner,
    /// Icon width/height in logical pixels (24..=128).
    pub size_px: u32,
    /// Window opacity (0.10..=1.00).
    pub opacity: f32,
    /// Flip left and right eye direction.
    pub mirror: bool,
    /// Hold time before switching direction in ms (50..=500).
    pub hold_ms: u64,
    /// Show a click-through live dot at the current predicted gaze position.
    pub show_gaze_dot: bool,
}

impl Default for EyeIconConfig {
    fn default() -> Self {
        Self {
            floating: true,
            corner: Corner::BottomRight,
            size_px: 48,
            opacity: 0.80,
            mirror: false,
            hold_ms: 150,
            show_gaze_dot: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackingConfig {
    /// Delay before showing lost icon when face disappears (200..=2000 ms).
    pub lost_ms: u64,
    /// Auto-resume window if face returns near same spot (0..=5 s).
    pub auto_resume_seconds: u64,
    /// Pause tracking after user is gone for this long (5..=60 s).
    pub pause_after_seconds: u64,
    /// Fraction of near-white pixels in an eye crop treated as glare (0.01..=0.30).
    pub glare_limit: f32,
    /// Max absolute head yaw in degrees (15..=45).
    pub max_yaw_deg: f32,
    /// Max absolute head pitch in degrees (15..=40).
    pub max_pitch_deg: f32,
}

impl Default for TrackingConfig {
    fn default() -> Self {
        Self {
            lost_ms: 500,
            auto_resume_seconds: 3,
            pause_after_seconds: 10,
            glare_limit: 0.05,
            max_yaw_deg: 30.0,
            max_pitch_deg: 25.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SmoothingConfig {
    /// One Euro filter minimum cutoff frequency (0.1..=5.0).
    pub min_cutoff: f32,
    /// One Euro filter speed coefficient (0.0..=0.1).
    pub beta: f32,
    /// Dead zone radius in pixels (0..=150).
    pub dead_zone_px: u32,
}

impl Default for SmoothingConfig {
    fn default() -> Self {
        Self {
            min_cutoff: 1.0,
            beta: 0.007,
            dead_zone_px: 24,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScrollConfig {
    /// Canonical scroll speed setting in pixels per second (NEW-7).
    pub scroll_speed: f32,
    /// Legacy alias accepted on read only; never written back.
    #[serde(default, skip_serializing)]
    pub speed_pixels_per_second: Option<f32>,
    /// Upper boundary of top (reread/scroll-up) zone as screen fraction (0.10..=0.40).
    pub top_zone: f32,
    /// Lower boundary of bottom (scroll-down) zone as screen fraction (0.60..=0.90).
    pub bottom_zone: f32,
    /// Allow scrolling up when looking in the top zone even on a Usable calibration.
    pub allow_scroll_up: bool,
    /// Active glasses profile.
    pub glasses_mode: GlassesMode,
}

impl Default for ScrollConfig {
    fn default() -> Self {
        Self {
            scroll_speed: 240.0,
            speed_pixels_per_second: None,
            top_zone: 0.25,
            bottom_zone: 0.72,
            allow_scroll_up: true,
            glasses_mode: GlassesMode::WithoutGlasses,
        }
    }
}

impl AppConfig {
    /// Clamp every field to its documented range and migrate legacy field names.
    /// Returns human-readable warnings for every adjusted value.
    pub fn sanitize(&mut self) -> Vec<String> {
        let mut warnings = Vec::new();
        let def = Self::default();

        // Calibration
        if self.calibration.grid != 5 {
            warnings.push(format!(
                "calibration.grid={} forced to 5 for v1",
                self.calibration.grid
            ));
            self.calibration.grid = 5;
        }
        clamp_u64(
            &mut self.calibration.settle_ms,
            300,
            1000,
            "calibration.settle_ms",
            &mut warnings,
        );
        clamp_usize(
            &mut self.calibration.min_samples,
            10,
            60,
            "calibration.min_samples",
            &mut warnings,
        );
        clamp_u64(
            &mut self.calibration.point_timeout_seconds,
            4,
            15,
            "calibration.point_timeout_seconds",
            &mut warnings,
        );
        clamp_f32(
            &mut self.calibration.good_vertical_error,
            0.02,
            0.10,
            def.calibration.good_vertical_error,
            "calibration.good_vertical_error",
            &mut warnings,
        );

        // Eye icon
        clamp_u32(
            &mut self.eye_icon.size_px,
            24,
            128,
            "eye_icon.size_px",
            &mut warnings,
        );
        clamp_f32(
            &mut self.eye_icon.opacity,
            0.10,
            1.00,
            def.eye_icon.opacity,
            "eye_icon.opacity",
            &mut warnings,
        );
        clamp_u64(
            &mut self.eye_icon.hold_ms,
            50,
            500,
            "eye_icon.hold_ms",
            &mut warnings,
        );

        // Tracking
        clamp_u64(
            &mut self.tracking.lost_ms,
            200,
            2000,
            "tracking.lost_ms",
            &mut warnings,
        );
        clamp_u64(
            &mut self.tracking.auto_resume_seconds,
            0,
            5,
            "tracking.auto_resume_seconds",
            &mut warnings,
        );
        clamp_u64(
            &mut self.tracking.pause_after_seconds,
            5,
            60,
            "tracking.pause_after_seconds",
            &mut warnings,
        );
        clamp_f32(
            &mut self.tracking.glare_limit,
            0.01,
            0.30,
            def.tracking.glare_limit,
            "tracking.glare_limit",
            &mut warnings,
        );
        clamp_f32(
            &mut self.tracking.max_yaw_deg,
            15.0,
            45.0,
            def.tracking.max_yaw_deg,
            "tracking.max_yaw_deg",
            &mut warnings,
        );
        clamp_f32(
            &mut self.tracking.max_pitch_deg,
            15.0,
            40.0,
            def.tracking.max_pitch_deg,
            "tracking.max_pitch_deg",
            &mut warnings,
        );

        // Smoothing
        clamp_f32(
            &mut self.smoothing.min_cutoff,
            0.1,
            5.0,
            def.smoothing.min_cutoff,
            "smoothing.min_cutoff",
            &mut warnings,
        );
        clamp_f32(
            &mut self.smoothing.beta,
            0.0,
            0.1,
            def.smoothing.beta,
            "smoothing.beta",
            &mut warnings,
        );
        clamp_u32(
            &mut self.smoothing.dead_zone_px,
            0,
            150,
            "smoothing.dead_zone_px",
            &mut warnings,
        );

        // Scroll & legacy migration
        if let Some(legacy) = self.scroll.speed_pixels_per_second.take()
            && (self.scroll.scroll_speed - def.scroll.scroll_speed).abs() < f32::EPSILON
        {
            self.scroll.scroll_speed = legacy;
            warnings.push(format!(
                "migrated legacy scroll.speed_pixels_per_second={legacy} to scroll.scroll_speed"
            ));
        }
        clamp_f32(
            &mut self.scroll.scroll_speed,
            40.0,
            1200.0,
            def.scroll.scroll_speed,
            "scroll.scroll_speed",
            &mut warnings,
        );
        clamp_f32(
            &mut self.scroll.top_zone,
            0.10,
            0.40,
            def.scroll.top_zone,
            "scroll.top_zone",
            &mut warnings,
        );
        clamp_f32(
            &mut self.scroll.bottom_zone,
            0.60,
            0.90,
            def.scroll.bottom_zone,
            "scroll.bottom_zone",
            &mut warnings,
        );

        warnings
    }

    /// Parse TOML text defensively. On malformed TOML, falls back to defaults and returns a warning.
    pub fn from_toml_str_lossy(src: &str) -> (Self, Vec<String>) {
        let mut warnings = Vec::new();
        let mut cfg = match toml::from_str::<Self>(src) {
            Ok(parsed) => parsed,
            Err(err) => {
                // Attempt partial section-by-section recovery before total fallback.
                warnings.push(format!("invalid TOML ({err}); recovering valid sections"));
                recover_partial(src, &mut warnings)
            }
        };
        warnings.extend(cfg.sanitize());
        (cfg, warnings)
    }

    /// Load config from `path`, returning defaults if missing or malformed.
    pub fn load_or_default(path: &Path) -> (Self, Vec<String>) {
        match fs::read_to_string(path) {
            Ok(text) => Self::from_toml_str_lossy(&text),
            Err(err) if err.kind() == io::ErrorKind::NotFound => (Self::default(), Vec::new()),
            Err(err) => (
                Self::default(),
                vec![format!("failed reading {}: {err}", path.display())],
            ),
        }
    }

    /// Atomically persist config as TOML (`write temp + rename`).
    pub fn save_atomic(&self, path: &Path) -> io::Result<()> {
        let mut clean = self.clone();
        clean.sanitize();
        let body = toml::to_string_pretty(&clean)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        write_atomic(path, body.as_bytes())
    }
}

/// Recover individual valid fields/tables when one bad value breaks strict TOML deserialization.
fn recover_partial(src: &str, warnings: &mut Vec<String>) -> AppConfig {
    let mut cfg = AppConfig::default();
    let Ok(value) = toml::from_str::<toml::Value>(src) else {
        warnings.push("TOML syntax error; using default settings".to_string());
        return cfg;
    };
    let Some(root) = value.as_table() else {
        return cfg;
    };
    if let Some(t) = root.get("calibration")
        && let Ok(c) = t.clone().try_into()
    {
        cfg.calibration = c;
    }
    if let Some(t) = root.get("eye_icon")
        && let Ok(c) = t.clone().try_into()
    {
        cfg.eye_icon = c;
    }
    if let Some(t) = root.get("tracking")
        && let Ok(c) = t.clone().try_into()
    {
        cfg.tracking = c;
    }
    if let Some(t) = root.get("smoothing")
        && let Ok(c) = t.clone().try_into()
    {
        cfg.smoothing = c;
    }
    if let Some(t) = root.get("scroll")
        && let Ok(c) = t.clone().try_into()
    {
        cfg.scroll = c;
    }
    cfg
}

/// Atomically write `bytes` to `path` via a sibling `.tmp` file.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp = tmp_path(path);
    fs::write(&tmp, bytes)?;
    if path.exists() {
        // On Windows, rename fails if target exists; remove or replace.
        let _ = fs::remove_file(path);
    }
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}

fn tmp_path(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_default();
    name.push(".tmp");
    path.with_file_name(name)
}

/// Default config directory: `%APPDATA%\LazyReader` on Windows, or `./config`.
pub fn default_config_dir() -> PathBuf {
    std::env::var_os("APPDATA")
        .map(|p| PathBuf::from(p).join("LazyReader"))
        .unwrap_or_else(|| PathBuf::from("config"))
}

pub fn default_config_path() -> PathBuf {
    default_config_dir().join("config.toml")
}

/// Deterministic filename for a calibration profile keyed by monitor, resolution, and glasses mode.
pub fn calibration_profile_path(
    dir: &Path,
    monitor_id: &str,
    width: u32,
    height: u32,
    glasses: GlassesMode,
) -> PathBuf {
    let safe_mon: String = monitor_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    dir.join("profiles").join(format!(
        "cal_{safe_mon}_{width}x{height}_{}.toml",
        glasses.as_str()
    ))
}

/// Delete all saved calibration profiles in `dir/profiles`.
pub fn delete_all_calibrations(dir: &Path) -> io::Result<usize> {
    let profiles = dir.join("profiles");
    let mut removed = 0usize;
    let entries = match fs::read_dir(&profiles) {
        Ok(e) => e,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(err) => return Err(err),
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("toml") {
            fs::remove_file(&p)?;
            removed += 1;
        }
    }
    Ok(removed)
}

fn clamp_u64(v: &mut u64, min: u64, max: u64, name: &str, w: &mut Vec<String>) {
    let c = (*v).clamp(min, max);
    if c != *v {
        w.push(format!("{name}={} clamped to {c}", *v));
        *v = c;
    }
}

fn clamp_u32(v: &mut u32, min: u32, max: u32, name: &str, w: &mut Vec<String>) {
    let c = (*v).clamp(min, max);
    if c != *v {
        w.push(format!("{name}={} clamped to {c}", *v));
        *v = c;
    }
}

fn clamp_usize(v: &mut usize, min: usize, max: usize, name: &str, w: &mut Vec<String>) {
    let c = (*v).clamp(min, max);
    if c != *v {
        w.push(format!("{name}={} clamped to {c}", *v));
        *v = c;
    }
}

fn clamp_f32(v: &mut f32, min: f32, max: f32, fallback: f32, name: &str, w: &mut Vec<String>) {
    if !v.is_finite() {
        w.push(format!("{name}={} invalid; reset to {fallback}", *v));
        *v = fallback;
        return;
    }
    let c = (*v).clamp(min, max);
    if (c - *v).abs() > f32::EPSILON {
        w.push(format!("{name}={} clamped to {c}", *v));
        *v = c;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_already_sanitized() {
        let mut cfg = AppConfig::default();
        assert!(cfg.sanitize().is_empty());
        assert_eq!(cfg.calibration.grid, 5);
        assert_eq!(cfg.eye_icon.corner, Corner::BottomRight);
        assert_eq!(cfg.scroll.scroll_speed, 240.0);
    }

    #[test]
    fn bad_values_clamp_and_nan_resets_without_panicking() {
        let raw = r#"
[calibration]
grid = 9
settle_ms = 50
min_samples = 999
point_timeout_seconds = 1
good_vertical_error = 0.50

[eye_icon]
corner = "top_left"
size_px = 5
opacity = nan
hold_ms = 2000

[tracking]
lost_ms = 10
auto_resume_seconds = 99
pause_after_seconds = 2
glare_limit = 0.99
max_yaw_deg = 90.0
max_pitch_deg = 5.0

[smoothing]
min_cutoff = -1.0
beta = 5.0
dead_zone_px = 400
"#;
        let (cfg, warnings) = AppConfig::from_toml_str_lossy(raw);
        assert!(!warnings.is_empty());
        assert_eq!(cfg.calibration.grid, 5);
        assert_eq!(cfg.calibration.settle_ms, 300);
        assert_eq!(cfg.calibration.min_samples, 60);
        assert_eq!(cfg.calibration.point_timeout_seconds, 4);
        assert!((cfg.calibration.good_vertical_error - 0.10).abs() < 1e-6);
        assert_eq!(cfg.eye_icon.corner, Corner::TopLeft);
        assert_eq!(cfg.eye_icon.size_px, 24);
        assert!((cfg.eye_icon.opacity - 0.80).abs() < 1e-6);
        assert_eq!(cfg.eye_icon.hold_ms, 500);
        assert_eq!(cfg.tracking.lost_ms, 200);
        assert_eq!(cfg.tracking.auto_resume_seconds, 5);
        assert_eq!(cfg.tracking.pause_after_seconds, 5);
        assert!((cfg.tracking.glare_limit - 0.30).abs() < 1e-6);
        assert!((cfg.tracking.max_yaw_deg - 45.0).abs() < 1e-6);
        assert!((cfg.tracking.max_pitch_deg - 15.0).abs() < 1e-6);
        assert!((cfg.smoothing.min_cutoff - 0.1).abs() < 1e-6);
        assert!((cfg.smoothing.beta - 0.1).abs() < 1e-6);
        assert_eq!(cfg.smoothing.dead_zone_px, 150);
    }

    #[test]
    fn legacy_scroll_speed_and_unknown_fields_load_cleanly() {
        let raw = r#"
unknown_top = true
[scroll]
speed_pixels_per_second = 360.0
future_key = "ignored"
"#;
        let (cfg, warnings) = AppConfig::from_toml_str_lossy(raw);
        assert!((cfg.scroll.scroll_speed - 360.0).abs() < 1e-6);
        assert!(warnings.iter().any(|w| w.contains("migrated")));
        let dumped = toml::to_string(&cfg).unwrap();
        assert!(!dumped.contains("speed_pixels_per_second"));
    }

    #[test]
    fn broken_toml_syntax_falls_back_to_defaults() {
        let (cfg, warnings) = AppConfig::from_toml_str_lossy("[[[not valid toml");
        assert_eq!(cfg, AppConfig::default());
        assert!(!warnings.is_empty());
    }

    #[test]
    fn partial_recovery_preserves_valid_sections() {
        let raw = r#"
[eye_icon]
size_px = 64
corner = "top_right"

[smoothing]
min_cutoff = "oops_not_a_float"
"#;
        let (cfg, warnings) = AppConfig::from_toml_str_lossy(raw);
        assert_eq!(cfg.eye_icon.size_px, 64);
        assert_eq!(cfg.eye_icon.corner, Corner::TopRight);
        assert_eq!(cfg.smoothing, SmoothingConfig::default());
        assert!(!warnings.is_empty());
    }

    #[test]
    fn atomic_save_reload_and_delete_profiles() {
        let dir = std::env::temp_dir().join("lr_config_test_atomic");
        let _ = fs::remove_dir_all(&dir);
        let cfg_path = dir.join("config.toml");
        let mut cfg = AppConfig::default();
        cfg.eye_icon.size_px = 72;
        cfg.save_atomic(&cfg_path).unwrap();
        let (loaded, warnings) = AppConfig::load_or_default(&cfg_path);
        assert!(warnings.is_empty());
        assert_eq!(loaded.eye_icon.size_px, 72);

        let prof =
            calibration_profile_path(&dir, "DISPLAY\\1", 1920, 1080, GlassesMode::WithGlasses);
        write_atomic(&prof, b"version = 1\n").unwrap();
        assert!(prof.exists());
        assert_eq!(delete_all_calibrations(&dir).unwrap(), 1);
        assert!(!prof.exists());
        let _ = fs::remove_dir_all(&dir);
    }
}
