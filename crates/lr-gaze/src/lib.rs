//! Pure gaze logic: calibration, ridge regression, filtering, primary user lock, and eye icon states.
//! Contains zero camera, window, or clock access.

pub mod calibration;
pub mod filter;
pub mod icon_state;
pub mod lock;
pub mod ridge;
pub mod types;

pub use calibration::{
    CalibPhase, CalibView, CalibrationSession, grid_points_5x5, precision_points,
    repair_verify_points, shuffled_grid_points, verify_points,
};
pub use filter::{FilterConfig, GazeFilter};
pub use icon_state::{EyeIconMachine, IconStateConfig};
pub use lock::{LockConfig, LockUpdate, UserLock};
pub use ridge::{
    CalibrationGrade, CalibrationProfile, CompactSample, RidgeMapper, Sample, evaluate_grade,
    fit_best_mapper, measure_error,
};
pub use types::{AppState, EyeFrame, EyeIconState, Eyes, FaceBox, Lock, Quality, feat};
