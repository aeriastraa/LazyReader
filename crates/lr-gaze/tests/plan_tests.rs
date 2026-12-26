//! Pure logic test suite mapping directly to section 11 of the Lazy Reader plan.

use lr_config::{CalibrationConfig, GlassesMode};
use lr_gaze::types::{AppState, EyeFrame, EyeIconState, Eyes, FaceBox, Lock, Quality, feat};
use lr_gaze::{
    CalibPhase, CalibrationGrade, CalibrationProfile, CalibrationSession, EyeIconMachine,
    FilterConfig, GazeFilter, IconStateConfig, LockConfig, Sample, UserLock, evaluate_grade,
    fit_best_mapper, grid_points_5x5, measure_error,
};

fn synthetic_features(tx: f32, ty: f32, noise: f32) -> [f32; feat::DIM] {
    let mut f = [0.0f32; feat::DIM];
    f[feat::LEFT_U] = (tx - 0.5) * 0.4 + noise;
    f[feat::LEFT_V] = (ty - 0.5) * 0.3 - noise * 0.5;
    f[feat::RIGHT_U] = (tx - 0.5) * 0.4 - noise * 0.3;
    f[feat::RIGHT_V] = (ty - 0.5) * 0.3 + noise * 0.4;
    f[feat::LEFT_OPEN] = 0.30;
    f[feat::RIGHT_OPEN] = 0.30;
    f[feat::YAW] = (tx - 0.5) * 2.0;
    f[feat::PITCH] = (ty - 0.5) * 1.5;
    f[feat::ROLL] = 0.0;
    f[feat::FACE_X] = 0.5;
    f[feat::FACE_Y] = 0.5;
    f[feat::EYE_DIST] = 0.25;
    f
}

fn good_frame(t_ms: u64, tx: f32, ty: f32, noise: f32) -> EyeFrame {
    EyeFrame {
        t_ms,
        features: Some(synthetic_features(tx, ty, noise)),
        eyes: Eyes::Both,
        quality: Quality::Good,
        lock: Lock::Locked,
        faces_seen: 1,
    }
}

fn face(x: f32, y: f32, w: f32, h: f32) -> FaceBox {
    FaceBox {
        x,
        y,
        w,
        h,
        score: 0.95,
    }
}

// ---------- CAL tests ----------

#[test]
fn cal_01_to_04_and_14_full_5x5_flow_reaches_good() {
    let pts = grid_points_5x5();
    assert_eq!(pts.len(), 25); // CAL-14: 25 unique positions
    let mut unique = pts.clone();
    unique.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    unique.dedup();
    assert_eq!(unique.len(), 25);

    let cfg = CalibrationConfig {
        settle_ms: 500,
        min_samples: 15,
        point_timeout_seconds: 6,
        precision_step: true,
        good_vertical_error: 0.05,
        grid: 5,
    };
    let mut session = CalibrationSession::new(
        cfg,
        "DISPLAY1".into(),
        1920,
        1080,
        GlassesMode::WithoutGlasses,
        42,
    );
    let mut t = 0u64;
    let mut dot_start = 0u64;
    let mut last_phase = session.phase();
    let mut last_dot = session.view().dot;

    for _ in 0..4000 {
        let v = session.view();
        if v.phase == CalibPhase::Done || v.phase == CalibPhase::Aborted {
            break;
        }
        if v.phase != last_phase || v.dot != last_dot {
            last_phase = v.phase;
            last_dot = v.dot;
            dot_start = t;
        }
        let (tx, ty) = v.dot.unwrap_or((0.5, 0.5));
        let noise = ((t as f32) * 0.013).sin() * 0.002;
        let _ = dot_start;
        session.step(&good_frame(t, tx, ty, noise), false);
        t += 40;
    }

    assert_eq!(session.phase(), CalibPhase::Done);
    let profile = session.profile().expect("Good profile should be saved");
    assert_eq!(profile.grade, CalibrationGrade::Good);
    assert!(profile.median_err_y <= 0.05);
    assert!(profile.median_err_x <= 0.20);
    // One-eye fallback mappers should also be fitted and pass on clean synthetic data (GL-05).
    assert!(profile.left_only.as_ref().is_some_and(|m| m.passed));
    assert!(profile.right_only.as_ref().is_some_and(|m| m.passed));

    // Profile TOML roundtrip.
    let toml_text = profile.to_toml_string().unwrap();
    let loaded = CalibrationProfile::from_toml_str(&toml_text).unwrap();
    assert_eq!(loaded.version, CalibrationProfile::CURRENT_VERSION);
    assert_eq!(loaded.grade, CalibrationGrade::Good);
}

#[test]
fn cal_08_samples_only_in_first_500ms_count_as_timeout() {
    let cfg = CalibrationConfig {
        settle_ms: 500,
        min_samples: 10,
        point_timeout_seconds: 4,
        precision_step: false,
        ..Default::default()
    };
    let mut s =
        CalibrationSession::new(cfg, "M1".into(), 1920, 1080, GlassesMode::WithoutGlasses, 1);
    // Feed 20 good frames during 0..480 ms only.
    for i in 0..20 {
        let t = i * 24;
        s.step(&good_frame(t, 0.5, 0.5, 0.0), false);
    }
    // Then feed blink/empty frames past timeout (4000 ms) + retry (4000 ms).
    s.step(&EyeFrame::empty(4_200, Quality::Blink), false);
    assert_eq!(s.failed_grid_dots(), 0); // first timeout triggers retry
    s.step(&EyeFrame::empty(8_500, Quality::Blink), false);
    assert_eq!(s.failed_grid_dots(), 1); // retry exhausted counts as failure
}

#[test]
fn cal_09_esc_cancels_cleanly() {
    let mut s = CalibrationSession::new(
        CalibrationConfig::default(),
        "M1".into(),
        1920,
        1080,
        GlassesMode::WithoutGlasses,
        7,
    );
    s.step(&good_frame(0, 0.1, 0.1, 0.0), false);
    s.cancel();
    assert_eq!(s.phase(), CalibPhase::Aborted);
    assert!(s.profile().is_none());
}

#[test]
fn cal_11_noisy_precision_dot_repeats_once_only() {
    let cfg = CalibrationConfig {
        settle_ms: 300,
        min_samples: 10,
        point_timeout_seconds: 6,
        precision_step: true,
        ..Default::default()
    };
    let mut s =
        CalibrationSession::new(cfg, "M1".into(), 1920, 1080, GlassesMode::WithoutGlasses, 3);
    let mut t = 0u64;
    // Complete all 25 grid dots cleanly.
    while s.phase() == CalibPhase::Grid || s.phase() == CalibPhase::Rest {
        let (tx, ty) = s.view().dot.unwrap_or((0.5, 0.5));
        s.step(&good_frame(t, tx, ty, 0.0), false);
        t += 40;
    }
    assert_eq!(s.phase(), CalibPhase::Precision);
    let first_dot = s.view().dot;
    let mut count_same_dot = 0usize;
    let mut saw_repeat = false;
    let mut prev_fill = 0.0f32;
    for _ in 0..80 {
        if s.view().dot != first_dot {
            break;
        }
        let noise = if (t / 40).is_multiple_of(2) {
            0.25
        } else {
            -0.25
        };
        let v = s.step(&good_frame(t, 0.3, 0.15, noise), false);
        if prev_fill > 0.5 && v.fill == 0.0 && v.dot == first_dot {
            saw_repeat = true;
            count_same_dot += 1;
        }
        prev_fill = v.fill;
        t += 40;
    }
    assert!(saw_repeat, "noisy dot should trigger a repeat");
    assert_eq!(count_same_dot, 1, "noisy dot must repeat only once");
}

#[test]
fn cal_12_linear_kept_when_squared_does_not_clearly_help() {
    let mut samples = Vec::new();
    let mut gid = 1u32;
    for &gy in &[0.1f32, 0.3, 0.5, 0.7, 0.9] {
        for &gx in &[0.1f32, 0.3, 0.5, 0.7, 0.9] {
            for k in 0..5 {
                let n = (k as f32 - 2.0) * 0.001;
                samples.push(Sample {
                    group_id: gid,
                    target_x: gx,
                    target_y: gy,
                    features: synthetic_features(gx, gy, n),
                    eyes: Eyes::Both,
                });
            }
            gid += 1;
        }
    }
    let mapper = fit_best_mapper(&samples, &lr_gaze::feat::BOTH_IDXS, true).unwrap();
    assert!(
        !mapper.use_squared,
        "linear model should be kept for linear data"
    );
}

#[test]
fn cal_13_usable_grade_disables_reread_and_saves() {
    let grade = evaluate_grade(0.12, 0.08, 0.05);
    assert_eq!(grade, CalibrationGrade::Usable);
    assert!(grade.should_save());
    assert!(!grade.allow_reread());
}

#[test]
fn cal_15_six_grid_failures_abort_and_save_nothing() {
    let cfg = CalibrationConfig {
        settle_ms: 500,
        min_samples: 15,
        point_timeout_seconds: 4,
        ..Default::default()
    };
    let mut s =
        CalibrationSession::new(cfg, "M1".into(), 1920, 1080, GlassesMode::WithoutGlasses, 5);
    let mut t = 0u64;
    for _ in 0..60 {
        s.step(&EyeFrame::empty(t, Quality::NoFace), false);
        if s.phase() == CalibPhase::Aborted {
            break;
        }
        t += 4_100;
    }
    assert_eq!(s.phase(), CalibPhase::Aborted);
    assert!(s.failed_grid_dots() > 5);
    assert!(s.profile().is_none());
}

// ---------- HF-14 & BY-12 ----------

#[test]
fn hf_14_and_by_12_pause_calibration_timer_without_saving_samples() {
    let cfg = CalibrationConfig {
        settle_ms: 500,
        min_samples: 10,
        point_timeout_seconds: 4,
        ..Default::default()
    };
    let mut s =
        CalibrationSession::new(cfg, "M1".into(), 1920, 1080, GlassesMode::WithoutGlasses, 9);
    s.step(&good_frame(0, 0.5, 0.5, 0.0), false);
    // Covered for 10 seconds should NOT timeout or collect samples.
    let v = s.step(&EyeFrame::empty(10_000, Quality::Covered), false);
    assert_eq!(v.fill, 0.0);
    assert_eq!(s.failed_grid_dots(), 0);
    assert!(v.message.contains("covered"));
    // Bystander interference pauses timer and displays message.
    let v2 = s.step(&good_frame(20_000, 0.5, 0.5, 0.0), true);
    assert_eq!(v2.fill, 0.0);
    assert!(v2.message.contains("Someone else"));
}

// ---------- FIL tests ----------

#[test]
fn fil_01_still_gaze_noise_reduced() {
    let mut f = GazeFilter::new(FilterConfig {
        min_cutoff: 1.0,
        beta: 0.007,
        dead_zone_px: 0,
        screen_width_px: 1920,
        screen_height_px: 1080,
    });
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for i in 0..80 {
        let n = if i % 2 == 0 { 0.02 } else { -0.02 };
        let x = 0.5 + n;
        inputs.push(x);
        let (ox, _) = f.update(Some((x, 0.5)), Quality::Good, i * 33).unwrap();
        outputs.push(ox);
    }
    let in_var = variance(&inputs[20..]);
    let out_var = variance(&outputs[20..]);
    assert!(
        out_var < in_var * 0.5,
        "out_var={out_var} should be < in_var={in_var}"
    );
}

#[test]
fn fil_02_large_sustained_jump_reaches_target_quickly() {
    let mut f = GazeFilter::new(FilterConfig::default());
    for i in 0..10 {
        f.update(Some((0.2, 0.2)), Quality::Good, i * 33);
    }
    let mut last = (0.0, 0.0);
    for i in 10..25 {
        last = f.update(Some((0.8, 0.8)), Quality::Good, i * 33).unwrap();
    }
    assert!((last.0 - 0.8).abs() < 0.08, "got {}", last.0);
    assert!((last.1 - 0.8).abs() < 0.08, "got {}", last.1);
}

#[test]
fn fil_03_blink_holds_last_position() {
    let mut f = GazeFilter::new(FilterConfig::default());
    let held = f.update(Some((0.42, 0.63)), Quality::Good, 0).unwrap();
    let during = f.update(Some((0.99, 0.01)), Quality::Blink, 100).unwrap();
    assert_eq!(held, during);
}

// ---------- OVL tests ----------

#[test]
fn ovl_03_directions_and_ovl_05_hidden_in_calibration() {
    let mut m = EyeIconMachine::new(IconStateConfig::default());
    assert_eq!(
        m.update(AppState::Calibrating, Quality::Good, Some((0.5, 0.5)), 0),
        None
    );

    assert_eq!(
        m.update(AppState::Reading, Quality::Good, Some((0.1, 0.5)), 100),
        Some(EyeIconState::Center)
    );
    assert_eq!(
        m.update(AppState::Reading, Quality::Good, Some((0.1, 0.5)), 260),
        Some(EyeIconState::Left)
    );
    assert_eq!(
        m.update(AppState::Reading, Quality::Good, Some((0.9, 0.5)), 300),
        Some(EyeIconState::Left)
    );
    assert_eq!(
        m.update(AppState::Reading, Quality::Good, Some((0.9, 0.5)), 460),
        Some(EyeIconState::Right)
    );
    assert_eq!(
        m.update(AppState::Reading, Quality::Good, Some((0.5, 0.1)), 500),
        Some(EyeIconState::Right)
    );
    assert_eq!(
        m.update(AppState::Reading, Quality::Good, Some((0.5, 0.1)), 660),
        Some(EyeIconState::Up)
    );
    assert_eq!(
        m.update(AppState::Reading, Quality::Good, Some((0.5, 0.9)), 700),
        Some(EyeIconState::Up)
    );
    assert_eq!(
        m.update(AppState::Reading, Quality::Good, Some((0.5, 0.9)), 860),
        Some(EyeIconState::Down)
    );
}

#[test]
fn ovl_06_priority_order_and_ovl_07_hysteresis_no_flicker() {
    let mut m = EyeIconMachine::new(IconStateConfig {
        hold_ms: 150,
        blink_min_ms: 150,
        lost_ms: 500,
        mirror: false,
        margin: 0.03,
    });
    // Blink triggers after 150 ms.
    assert_eq!(
        m.update(AppState::Reading, Quality::Blink, Some((0.5, 0.5)), 0),
        Some(EyeIconState::Center)
    );
    assert_eq!(
        m.update(AppState::Reading, Quality::Blink, Some((0.5, 0.5)), 160),
        Some(EyeIconState::Blink)
    );
    // Lost triggers after 500 ms.
    m.update(AppState::Reading, Quality::NoFace, None, 200);
    assert_eq!(
        m.update(AppState::Reading, Quality::NoFace, None, 710),
        Some(EyeIconState::Lost)
    );
    // Pause overrides lost/blink; Stop overrides Pause.
    assert_eq!(
        m.update(AppState::Paused, Quality::NoFace, None, 800),
        Some(EyeIconState::Pause)
    );
    assert_eq!(
        m.update(AppState::Idle, Quality::Blink, None, 900),
        Some(EyeIconState::Stop)
    );

    // OVL-07: enter Left at 0.30, oscillate around boundary 0.33..0.35 -> stays Left (margin 0.03 -> exit > 0.36).
    let mut m2 = EyeIconMachine::new(IconStateConfig::default());
    m2.update(AppState::Reading, Quality::Good, Some((0.30, 0.5)), 0);
    assert_eq!(
        m2.update(AppState::Reading, Quality::Good, Some((0.30, 0.5)), 200),
        Some(EyeIconState::Left)
    );
    for i in 1..20 {
        let x = if i % 2 == 0 { 0.32 } else { 0.35 };
        assert_eq!(
            m2.update(
                AppState::Reading,
                Quality::Good,
                Some((x, 0.5)),
                200 + i * 200
            ),
            Some(EyeIconState::Left)
        );
    }
}

// ---------- BY tests ----------

#[test]
fn by_01_02_03_04_bystander_never_steals_lock() {
    let user = face(0.4, 0.3, 0.2, 0.3);
    let mut lock = UserLock::new(LockConfig::default());
    assert!(lock.lock_initial(&[user], 0));

    // BY-01: small second face far behind -> lock unchanged.
    let small_bg = face(0.05, 0.05, 0.08, 0.12);
    let u1 = lock.update(&[user, small_bg], 100);
    assert_eq!(u1.lock, Lock::Locked);
    assert_eq!(u1.matched_index, Some(0));

    // BY-02: larger second face elsewhere -> lock unchanged.
    let big_other = face(0.0, 0.0, 0.38, 0.55);
    let u2 = lock.update(&[big_other, user], 200);
    assert_eq!(u2.lock, Lock::Locked);
    assert_eq!(u2.matched_index, Some(1));

    // BY-03: two overlapping faces matching anchor -> Ambiguous, no scrolling.
    let overlap = face(0.42, 0.31, 0.20, 0.30);
    let u3 = lock.update(&[user, overlap], 300);
    assert_eq!(u3.lock, Lock::Ambiguous);
    assert!(!u3.allow_scroll);

    // BY-04: user leaves, another face appears elsewhere -> Lost, never switches.
    let stranger = face(0.75, 0.2, 0.2, 0.3);
    let u4 = lock.update(&[stranger], 400);
    assert_eq!(u4.lock, Lock::Lost);
    assert_eq!(u4.matched_index, None);
}

#[test]
fn by_05_06_07_08_timing_and_setup_rules() {
    let user = face(0.4, 0.3, 0.2, 0.3);
    let mut lock = UserLock::new(LockConfig::default());

    // BY-08: two faces at Start -> disabled with message.
    let (ok, msg) = lock.check_setup(&[user, face(0.1, 0.1, 0.15, 0.2)], 0);
    assert!(!ok);
    assert!(msg.unwrap().contains("More than one"));

    // Setup passes after 1 s of single face.
    assert!(!lock.check_setup(&[user], 0).0);
    assert!(lock.check_setup(&[user], 1000).0);
    assert!(lock.lock_initial(&[user], 1000));

    // BY-05: back within 3 s -> resumes immediately.
    assert_eq!(lock.update(&[], 2000).lock, Lock::Lost);
    assert_eq!(lock.update(&[user], 3500).lock, Lock::Locked);

    // BY-06: back after 5 s -> needs 1 s stability of single face.
    assert_eq!(lock.update(&[], 4000).lock, Lock::Lost);
    assert_eq!(lock.update(&[user], 8600).lock, Lock::Lost); // waiting for 1 s stable
    assert_eq!(lock.update(&[user], 9700).lock, Lock::Locked);

    // BY-07: gone > 10 s -> pauses until hotkey.
    let u_pause = lock.update(&[user], 20_500);
    assert!(u_pause.should_pause);
    assert!(!u_pause.allow_scroll);
    lock.resume_from_hotkey(21_000);
    assert_eq!(lock.update(&[user], 21_100).lock, Lock::Locked);
}

#[test]
fn measure_error_matches_expected_scale() {
    let mut samples = Vec::new();
    let mut gid = 1u32;
    for &gy in &[0.1f32, 0.5, 0.9] {
        for &gx in &[0.1f32, 0.5, 0.9] {
            for _ in 0..4 {
                samples.push(Sample {
                    group_id: gid,
                    target_x: gx,
                    target_y: gy,
                    features: synthetic_features(gx, gy, 0.0),
                    eyes: Eyes::Both,
                });
            }
            gid += 1;
        }
    }
    let m = fit_best_mapper(&samples, &lr_gaze::feat::BOTH_IDXS, false).unwrap();
    let (ex, ey) = measure_error(&m, &samples);
    assert!(ex < 0.02 && ey < 0.02, "ex={ex} ey={ey}");
}

#[test]
fn fixation_gate_rejects_glance_away_and_restart_clears_dot() {
    let cfg = CalibrationConfig {
        settle_ms: 300,
        min_samples: 10,
        point_timeout_seconds: 6,
        ..Default::default()
    };
    let mut s = CalibrationSession::new(
        cfg,
        "M1".into(),
        1920,
        1080,
        GlassesMode::WithoutGlasses,
        11,
    );
    // Start dot timer at t=0, then prime with a steady sample after settle_ms (300 ms).
    s.step(&good_frame(0, 0.5, 0.5, 0.0), false);
    let v1 = s.step(&good_frame(400, 0.5, 0.5, 0.0), false);
    assert!(
        (v1.fill - 0.1).abs() < 1e-4,
        "expected fill 0.1, got {}",
        v1.fill
    );

    // Rapid glance away (large jump in iris features) must be skipped, not counted!
    let v_jump = s.step(&good_frame(440, 0.9, 0.1, 0.15), false);
    assert!(
        (v_jump.fill - 0.1).abs() < 1e-4,
        "unstable saccade frame should not fill dot, got fill={}",
        v_jump.fill
    );
    assert!(v_jump.message.contains("steady"));

    // Restart dot (Space / Click) clears collected progress immediately.
    s.restart_current_dot(500);
    assert_eq!(s.view().fill, 0.0);
    assert!(s.view().message.contains("Restarted"));
}

#[test]
fn online_learning_adapts_offset_refits_and_detects_camera_angle_shift() {
    let mut samples = Vec::new();
    let mut gid = 1u32;
    for &gy in &[0.1f32, 0.3, 0.5, 0.7, 0.9] {
        for &gx in &[0.1f32, 0.3, 0.5, 0.7, 0.9] {
            for k in 0..4 {
                samples.push(Sample {
                    group_id: gid,
                    target_x: gx,
                    target_y: gy,
                    features: synthetic_features(gx, gy, (k as f32 - 1.5) * 0.001),
                    eyes: Eyes::Both,
                });
            }
            gid += 1;
        }
    }
    let mut both = fit_best_mapper(&samples, &lr_gaze::feat::BOTH_IDXS, false).unwrap();
    both.passed = true;
    let mut prof = CalibrationProfile {
        version: CalibrationProfile::CURRENT_VERSION,
        monitor_id: "M1".into(),
        width: 1920,
        height: 1080,
        glasses_mode: "no_glasses".into(),
        grade: CalibrationGrade::Good,
        median_err_x: 0.03,
        median_err_y: 0.02,
        open_eye_median: 0.30,
        offset_x: 0.0,
        offset_y: 0.0,
        adapt_samples: Vec::new(),
        both,
        left_only: None,
        right_only: None,
    };

    // Simulate tilting the laptop lid: pitch shifts by +12° and vertical features shift.
    let mut tilted = synthetic_features(0.5, 0.5, 0.0);
    tilted[feat::PITCH] += 12.0;
    tilted[feat::LEFT_V] += 0.08;
    tilted[feat::RIGHT_V] += 0.08;
    assert!(prof.camera_angle_shifted(&tilted));
    assert!(!prof.camera_angle_shifted(&synthetic_features(0.5, 0.5, 0.0)));

    // 1-second quick recenter fixes bias immediately.
    prof.adapt_offset(0.5, 0.5, &tilted);
    let (px, py) = prof.predict_for_eyes(&tilted, Eyes::Both).unwrap();
    assert!((px - 0.5).abs() < 0.02 && (py - 0.5).abs() < 0.02);

    // Teaching 9 labeled points triggers full ridge refit and persists in TOML.
    for (gx, gy) in [
        (0.2f32, 0.2f32),
        (0.8, 0.2),
        (0.5, 0.5),
        (0.2, 0.8),
        (0.8, 0.8),
        (0.5, 0.2),
        (0.5, 0.8),
        (0.2, 0.5),
        (0.8, 0.5),
    ] {
        let mut f = synthetic_features(gx, gy, 0.0);
        f[feat::PITCH] += 12.0;
        let _ = prof.teach_sample(gx, gy, &f, Eyes::Both);
    }
    assert_eq!(prof.adapt_samples.len(), 9);
    let text = prof.to_toml_string().unwrap();
    let loaded = CalibrationProfile::from_toml_str(&text).unwrap();
    assert_eq!(loaded.adapt_samples.len(), 9);
}

fn variance(xs: &[f32]) -> f32 {
    let mean = xs.iter().sum::<f32>() / xs.len() as f32;
    xs.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / xs.len() as f32
}
