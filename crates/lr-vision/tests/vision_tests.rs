//! Eye detector & quality gate tests (DET-01, DET-03..08) plus real ORT model smoke test.

use lr_capture::Frame;
use lr_gaze::{Eyes, Quality, feat};
use lr_vision::geometry::{
    CHIN, CropTransform, FOREHEAD, LEFT_EYE_INNER, LEFT_EYE_LOWER, LEFT_EYE_OUTER, LEFT_EYE_UPPER,
    LEFT_IRIS_CENTER, Letterbox, NOSE_TIP, RIGHT_EYE_INNER, RIGHT_EYE_LOWER, RIGHT_EYE_OUTER,
    RIGHT_EYE_UPPER, RIGHT_IRIS_CENTER, extract_features,
};
use lr_vision::ort_ffi::OrtRuntime;
use lr_vision::quality::{QualityConfig, classify_frame};
use lr_vision::{EyeDetector, find_models_dir};

fn make_landmarks(iris_dx: f32, iris_dy: f32, lid_open_px: f32, yaw_z: f32) -> Vec<f32> {
    let mut lm = vec![0.0f32; 478 * 3];
    let mut set = |idx: usize, x: f32, y: f32, z: f32| {
        lm[idx * 3] = x;
        lm[idx * 3 + 1] = y;
        lm[idx * 3 + 2] = z;
    };
    // Right eye centered around (90, 110), width 40
    set(RIGHT_EYE_OUTER, 70.0, 110.0, 0.0);
    set(RIGHT_EYE_INNER, 110.0, 110.0, 0.0);
    set(RIGHT_EYE_UPPER, 90.0, 110.0 - lid_open_px * 0.5, 0.0);
    set(RIGHT_EYE_LOWER, 90.0, 110.0 + lid_open_px * 0.5, 0.0);
    set(RIGHT_IRIS_CENTER, 90.0 + iris_dx, 110.0 + iris_dy, 0.0);
    // Left eye centered around (170, 110), width 40
    set(LEFT_EYE_INNER, 150.0, 110.0, yaw_z);
    set(LEFT_EYE_OUTER, 190.0, 110.0, yaw_z);
    set(LEFT_EYE_UPPER, 170.0, 110.0 - lid_open_px * 0.5, yaw_z);
    set(LEFT_EYE_LOWER, 170.0, 110.0 + lid_open_px * 0.5, yaw_z);
    set(LEFT_IRIS_CENTER, 170.0 + iris_dx, 110.0 + iris_dy, yaw_z);
    set(FOREHEAD, 130.0, 40.0, 0.0);
    set(CHIN, 130.0, 210.0, 0.0);
    set(NOSE_TIP, 130.0, 152.0, 0.0); // straight-ahead ratio (152-110)/(210-110) = 0.42
    lm
}

fn textured_frame(w: u32, h: u32, base: u8) -> Frame {
    let mut rgb = vec![base; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 3) as usize;
            let checker = if ((x / 4) + (y / 4)).is_multiple_of(2) {
                25i16
            } else {
                -25i16
            };
            let v = (base as i16 + checker).clamp(0, 255) as u8;
            rgb[i] = v;
            rgb[i + 1] = v;
            rgb[i + 2] = v;
        }
    }
    Frame {
        width: w,
        height: h,
        t_ms: 0,
        rgb,
    }
}

#[test]
fn det_03_iris_movement_shifts_u_and_v_consistently() {
    let frame = textured_frame(640, 480, 128);
    let crop = CropTransform {
        cx: 320.0,
        cy: 240.0,
        side_px: 256.0,
        angle_rad: 0.0,
    };
    let (f0, _, _, _, _) = extract_features(&make_landmarks(0.0, 0.0, 12.0, 0.0), crop, &frame);
    let (fr, _, _, _, _) = extract_features(&make_landmarks(6.0, 0.0, 12.0, 0.0), crop, &frame);
    let (fl, _, _, _, _) = extract_features(&make_landmarks(-6.0, 0.0, 12.0, 0.0), crop, &frame);
    let (fd, _, _, _, _) = extract_features(&make_landmarks(0.0, 4.0, 12.0, 0.0), crop, &frame);
    let (fu, _, _, _, _) = extract_features(&make_landmarks(0.0, -4.0, 12.0, 0.0), crop, &frame);

    assert!(fr[feat::LEFT_U] > f0[feat::LEFT_U] && fr[feat::RIGHT_U] > f0[feat::RIGHT_U]);
    assert!(fl[feat::LEFT_U] < f0[feat::LEFT_U] && fl[feat::RIGHT_U] < f0[feat::RIGHT_U]);
    assert!(fd[feat::LEFT_V] > f0[feat::LEFT_V] && fd[feat::RIGHT_V] > f0[feat::RIGHT_V]);
    assert!(fu[feat::LEFT_V] < f0[feat::LEFT_V] && fu[feat::RIGHT_V] < f0[feat::RIGHT_V]);
}

#[test]
fn det_04_scale_invariance_when_head_moves_closer() {
    let frame = textured_frame(640, 480, 128);
    let far = CropTransform {
        cx: 320.0,
        cy: 240.0,
        side_px: 200.0,
        angle_rad: 0.0,
    };
    let near = CropTransform {
        cx: 320.0,
        cy: 240.0,
        side_px: 340.0,
        angle_rad: 0.0,
    };
    let lm = make_landmarks(5.0, -2.0, 11.0, 0.0);
    let (ff, _, _, _, _) = extract_features(&lm, far, &frame);
    let (fn_, _, _, _, _) = extract_features(&lm, near, &frame);
    for idx in [
        feat::LEFT_U,
        feat::LEFT_V,
        feat::RIGHT_U,
        feat::RIGHT_V,
        feat::LEFT_OPEN,
        feat::RIGHT_OPEN,
    ] {
        assert!((ff[idx] - fn_[idx]).abs() < 1e-4, "idx={idx}");
    }
}

#[test]
fn det_05_06_07_08_quality_gate_labels() {
    let frame = textured_frame(640, 480, 128);
    let crop = CropTransform {
        cx: 320.0,
        cy: 240.0,
        side_px: 256.0,
        angle_rad: 0.0,
    };
    let cfg = QualityConfig::default();

    // DET-05: closed eyes -> Blink
    let (f_blink, l, r, yaw, pitch) =
        extract_features(&make_landmarks(0.0, 0.0, 2.0, 0.0), crop, &frame);
    assert_eq!(
        classify_frame(&cfg, 0.99, l, r, yaw, pitch, &f_blink, None).0,
        Quality::Blink
    );

    // DET-06: head turned -> HeadTurned
    let (f_turn, l, r, _, _) = extract_features(&make_landmarks(0.0, 0.0, 12.0, 0.0), crop, &frame);
    assert_eq!(
        classify_frame(&cfg, 0.99, l, r, 38.0, 0.0, &f_turn, None).0,
        Quality::HeadTurned
    );

    // DET-07: glare over right eye -> Glare with LeftOnly still reported
    let mut glare_frame = textured_frame(640, 480, 128);
    for y in 210..255 {
        for x in 265..305 {
            let i = (y * 640 + x) * 3;
            glare_frame.rgb[i] = 255;
            glare_frame.rgb[i + 1] = 255;
            glare_frame.rgb[i + 2] = 255;
        }
    }
    let (f_gl, lg, rg, y0, p0) =
        extract_features(&make_landmarks(0.0, 0.0, 12.0, 0.0), crop, &glare_frame);
    assert_eq!(
        classify_frame(&cfg, 0.99, lg, rg, y0, p0, &f_gl, None),
        (Quality::Glare, Eyes::LeftOnly)
    );

    // DET-08: dim room -> TooDark; tiny eye -> TooSmall
    let dark = textured_frame(640, 480, 18);
    let (fd, ld, rd, yd, pd) = extract_features(&make_landmarks(0.0, 0.0, 12.0, 0.0), crop, &dark);
    assert_eq!(
        classify_frame(&cfg, 0.99, ld, rd, yd, pd, &fd, None).0,
        Quality::TooDark
    );

    let tiny_crop = CropTransform {
        cx: 320.0,
        cy: 240.0,
        side_px: 80.0,
        angle_rad: 0.0,
    };
    let (fs, ls, rs, ys, ps) =
        extract_features(&make_landmarks(0.0, 0.0, 12.0, 0.0), tiny_crop, &frame);
    assert_eq!(
        classify_frame(&cfg, 0.99, ls, rs, ys, ps, &fs, None).0,
        Quality::TooSmall
    );
}

#[test]
fn det_01_empty_scene_with_real_onnx_models() {
    let dll = OrtRuntime::find_dll().expect("onnxruntime.dll should be available locally");
    let models_dir = find_models_dir().expect("assets/models should contain both ONNX models");
    let rt = OrtRuntime::load(&dll).expect("load ORT runtime");
    let mut det = EyeDetector::load(
        &rt,
        &models_dir.join("face_detector.onnx"),
        &models_dir.join("face_landmarks.onnx"),
        QualityConfig::default(),
    )
    .expect("load ONNX sessions");

    let empty = Frame::solid(640, 480, 0, 140, 140, 140);
    let faces = det.detect_faces(&empty).expect("run face detector");
    assert!(
        faces.is_empty(),
        "empty wall frame should yield no faces, got {faces:?}"
    );
}

#[test]
fn mirrored_eye_keypoints_never_flip_crop_upside_down() {
    let normal = CropTransform::from_eyes((200.0, 150.0), (280.0, 150.0), 240.0, 180.0, 180.0);
    let swapped = CropTransform::from_eyes((280.0, 150.0), (200.0, 150.0), 240.0, 180.0, 180.0);
    assert!(normal.angle_rad.abs() < 1e-4);
    assert!(
        swapped.angle_rad.abs() < 1e-4,
        "swapped eyes must stay upright, got {}",
        swapped.angle_rad
    );

    let lb = Letterbox::for_frame(1280, 720);
    let (cx, cy) = lb.unmap_point(0.5, 0.5);
    assert!((cx - 0.5).abs() < 1e-4 && (cy - 0.5).abs() < 1e-4);
    let (_, top_y) = lb.unmap_point(0.5, lb.pad_y);
    assert!(top_y.abs() < 1e-4);

    // Horizontally mirrored eye corners must still produce smaller v when looking UP and larger v when looking DOWN.
    let frame = textured_frame(640, 480, 128);
    let crop = CropTransform {
        cx: 320.0,
        cy: 240.0,
        side_px: 256.0,
        angle_rad: 0.0,
    };
    let mut lm_up = make_landmarks(0.0, -5.0, 12.0, 0.0);
    let mut lm_dn = make_landmarks(0.0, 5.0, 12.0, 0.0);
    // Mirror x around crop center 128.0.
    for i in 0..478 {
        lm_up[i * 3] = 256.0 - lm_up[i * 3];
        lm_dn[i * 3] = 256.0 - lm_dn[i * 3];
    }
    let (f_up, _, _, _, _) = extract_features(&lm_up, crop, &frame);
    let (f_dn, _, _, _, _) = extract_features(&lm_dn, crop, &frame);
    assert!(
        f_up[feat::LEFT_V] < f_dn[feat::LEFT_V] && f_up[feat::RIGHT_V] < f_dn[feat::RIGHT_V],
        "mirrored eye vertical axis flipped! up=({}, {}) down=({}, {})",
        f_up[feat::LEFT_V],
        f_up[feat::RIGHT_V],
        f_dn[feat::LEFT_V],
        f_dn[feat::RIGHT_V]
    );
}
