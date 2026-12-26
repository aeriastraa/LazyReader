//! Core domain types shared across all Lazy Reader crates.
//! Pure data with zero camera, window, or clock dependencies.

use serde::{Deserialize, Serialize};

/// Feature indices inside the 12-element eye + head feature vector (section 3.2).
pub mod feat {
    pub const LEFT_U: usize = 0;
    pub const LEFT_V: usize = 1;
    pub const RIGHT_U: usize = 2;
    pub const RIGHT_V: usize = 3;
    pub const LEFT_OPEN: usize = 4;
    pub const RIGHT_OPEN: usize = 5;
    pub const YAW: usize = 6;
    pub const PITCH: usize = 7;
    pub const ROLL: usize = 8;
    pub const FACE_X: usize = 9;
    pub const FACE_Y: usize = 10;
    pub const EYE_DIST: usize = 11;
    pub const DIM: usize = 12;

    /// Indices usable when only the user's left eye is visible.
    pub const LEFT_ONLY_IDXS: [usize; 9] = [
        LEFT_U, LEFT_V, LEFT_OPEN, YAW, PITCH, ROLL, FACE_X, FACE_Y, EYE_DIST,
    ];
    /// Indices usable when only the user's right eye is visible.
    pub const RIGHT_ONLY_IDXS: [usize; 9] = [
        RIGHT_U, RIGHT_V, RIGHT_OPEN, YAW, PITCH, ROLL, FACE_X, FACE_Y, EYE_DIST,
    ];
    /// All indices when both eyes are usable.
    pub const BOTH_IDXS: [usize; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
}

/// Quality gate classification for a camera frame (section 5.4 & 5.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Quality {
    Good,
    NoFace,
    Covered,
    Blink,
    Glare,
    HeadTurned,
    TooSmall,
    TooDark,
}

/// Which eyes are usable in the current frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Eyes {
    Both,
    LeftOnly,
    RightOnly,
    None,
}

/// Primary user face-lock state (section 8.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Lock {
    Locked,
    Lost,
    Ambiguous,
}

/// Normalized bounding box `[0, 1]` in camera image coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FaceBox {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub score: f32,
}

impl FaceBox {
    pub fn area(self) -> f32 {
        (self.w.max(0.0)) * (self.h.max(0.0))
    }

    pub fn center(self) -> (f32, f32) {
        (self.x + self.w * 0.5, self.y + self.h * 0.5)
    }

    pub fn iou(self, other: FaceBox) -> f32 {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = (self.x + self.w).min(other.x + other.w);
        let y1 = (self.y + self.h).min(other.y + other.h);
        let inter = (x1 - x0).max(0.0) * (y1 - y0).max(0.0);
        let union = self.area() + other.area() - inter;
        if union <= 1e-9 { 0.0 } else { inter / union }
    }

    /// Relative size change `|a - b| / max(a, b)` using the geometric mean side length.
    pub fn size_delta(self, other: FaceBox) -> f32 {
        let s1 = self.area().sqrt();
        let s2 = other.area().sqrt();
        let denom = s1.max(s2);
        if denom <= 1e-9 {
            1.0
        } else {
            (s1 - s2).abs() / denom
        }
    }

    /// Normalized center distance relative to box size.
    pub fn center_dist(self, other: FaceBox) -> f32 {
        let (ax, ay) = self.center();
        let (bx, by) = other.center();
        ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt()
    }
}

/// Output of the eye detector for one camera frame (section 5.5).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeFrame {
    pub t_ms: u64,
    pub features: Option<[f32; feat::DIM]>,
    pub eyes: Eyes,
    pub quality: Quality,
    pub lock: Lock,
    pub faces_seen: u8,
}

impl EyeFrame {
    pub fn empty(t_ms: u64, quality: Quality) -> Self {
        Self {
            t_ms,
            features: None,
            eyes: Eyes::None,
            quality,
            lock: Lock::Lost,
            faces_seen: 0,
        }
    }
}

/// Top-level application state machine (section 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AppState {
    #[default]
    Idle,
    Calibrating,
    Reading,
    Paused,
    FaceLost,
}

/// The nine eye icon states (section 7, NEW-4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EyeIconState {
    Center,
    Left,
    Right,
    Up,
    Down,
    Blink,
    Lost,
    Pause,
    Stop,
}

impl EyeIconState {
    pub fn file_name(self) -> &'static str {
        match self {
            Self::Center => "eye_center.svg",
            Self::Left => "eye_left.svg",
            Self::Right => "eye_right.svg",
            Self::Up => "eye_up.svg",
            Self::Down => "eye_down.svg",
            Self::Blink => "eye_blink.svg",
            Self::Lost => "eye_lost.svg",
            Self::Pause => "eye_pause.svg",
            Self::Stop => "eye_stop.svg",
        }
    }

    pub const ALL: [EyeIconState; 9] = [
        Self::Center,
        Self::Left,
        Self::Right,
        Self::Up,
        Self::Down,
        Self::Blink,
        Self::Lost,
        Self::Pause,
        Self::Stop,
    ];
}
