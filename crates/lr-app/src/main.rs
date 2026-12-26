//! Lazy Reader main entry point: main dashboard UI, tray app, global hotkey (Ctrl+Alt+L),
//! state machine, worker thread (latest-frame-only), real & demo calibration/test,
//! and `--self-test` RAM probe.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod main_ui;
mod mem;
mod windows_ui;

use lr_capture::mf_camera::MediaFoundationCamera;
use lr_capture::{Frame, FrameSource};
use lr_config::{
    AppConfig, GlassesMode, calibration_profile_path, default_config_dir, default_config_path,
    delete_all_calibrations, write_atomic,
};
use lr_gaze::{
    AppState, CalibPhase, CalibrationProfile, CalibrationSession, EyeFrame, EyeIconMachine,
    EyeIconState, Eyes, FilterConfig, GazeFilter, IconStateConfig, Lock, LockConfig, Quality,
    UserLock, feat,
};
use lr_overlay::IconAtlas;
use lr_overlay::win::{EyeOverlay, GazeDotOverlay, WM_TRAY_ICON};
use lr_scroll::{ScrollController, send_wheel_scroll};
use lr_vision::ort_ffi::OrtRuntime;
use lr_vision::quality::QualityConfig;
use lr_vision::{DebugSnapshot, EyeDetector, find_models_dir};
use main_ui::{
    DASHBOARD_STATE, MainWindow, WM_APP_UI_CALIBRATE, WM_APP_UI_DEBUG, WM_APP_UI_DEMO_CALIB,
    WM_APP_UI_PAUSE, WM_APP_UI_SETTINGS, WM_APP_UI_START_STOP, WM_APP_UI_TEST_SCREEN,
    WM_APP_UI_TOGGLE_CAMERA, WM_APP_UI_TOGGLE_DOT, WM_APP_UI_TOGGLE_GLASSES,
    WM_APP_UI_TOGGLE_SCROLL_UP,
};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, POINT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    MOD_ALT, MOD_CONTROL, RegisterHotKey, UnregisterHotKey,
};
use windows::Win32::UI::WindowsAndMessaging::{
    AppendMenuW, CreatePopupMenu, CreateWindowExW, DefWindowProcW, DestroyMenu, DispatchMessageW,
    GetCursorPos, GetMessageW, GetSystemMetrics, KillTimer, MF_STRING, MSG, PostQuitMessage,
    RegisterClassW, SM_CXSCREEN, SM_CYSCREEN, SetForegroundWindow, SetTimer, TPM_BOTTOMALIGN,
    TPM_LEFTALIGN, TrackPopupMenu, TranslateMessage, WM_COMMAND, WM_DESTROY, WM_HOTKEY,
    WM_RBUTTONUP, WM_TIMER, WNDCLASSW,
};
use windows::core::w;
use windows_ui::{
    CALIB_STATE, CalibWindow, DEBUG_STATE, DebugWindow, SettingsWindow, WM_APP_CALIB_ESC,
    WM_APP_CALIB_OPEN_TEST, WM_APP_CALIB_RESTART_DOT, WM_APP_SETTINGS_APPLY,
    WM_APP_SETTINGS_DELETE_CAL, WM_APP_SETTINGS_RESET, WM_APP_TEST_TEACH, set_owner,
};

const HOTKEY_TOGGLE_ID: i32 = 1;
const HOTKEY_RECENTER_ID: i32 = 2;
const TIMER_TICK_ID: usize = 1;
const TIMER_TICK_MS: u32 = 33; // ~30 Hz UI update

// Tray menu IDs.
const MENU_SHOW_UI: usize = 1000;
const MENU_START_STOP: usize = 1001;
const MENU_PAUSE_RESUME: usize = 1002;
const MENU_RECALIBRATE: usize = 1003;
const MENU_TEST_SCREEN: usize = 1004;
const MENU_GLASSES_NO: usize = 1005;
const MENU_GLASSES_YES: usize = 1006;
const MENU_SETTINGS: usize = 1007;
const MENU_DEBUG: usize = 1008;
const MENU_EXIT: usize = 1009;
const MENU_TOGGLE_DOT: usize = 1010;
const MENU_RECENTER: usize = 1011;

struct WorkerPacket {
    eye_frame: EyeFrame,
    snapshot: DebugSnapshot,
    debug_rgb: Option<Vec<u8>>,
    width: u32,
    height: u32,
    error: Option<String>,
}

struct SharedState {
    latest: Option<WorkerPacket>,
    camera_requested: bool,
    debug_active: bool,
    lock_reset_req: bool,
    hotkey_resume_req: bool,
    quality_cfg: QualityConfig,
    lock_cfg: LockConfig,
}

static SHARED: LazyLock<Mutex<SharedState>> = LazyLock::new(|| {
    Mutex::new(SharedState {
        latest: None,
        camera_requested: false,
        debug_active: false,
        lock_reset_req: false,
        hotkey_resume_req: false,
        quality_cfg: QualityConfig::default(),
        lock_cfg: LockConfig::default(),
    })
});

struct AppRuntime {
    cfg: AppConfig,
    cfg_path: std::path::PathBuf,
    cfg_dir: std::path::PathBuf,
    screen_w: u32,
    screen_h: u32,
    state: AppState,
    profile: Option<CalibrationProfile>,
    calib_session: Option<CalibrationSession>,
    calib_is_demo: bool,
    showing_calib_result: bool,
    last_camera_status: String,
    last_quality: Quality,
    last_diagnostics: String,
    last_gaze_info: String,
    last_features: Option<[f32; feat::DIM]>,
    last_eyes: Eyes,
    angle_shifted: bool,
    last_icon_state: EyeIconState,
    preview_active: bool,
    filter: GazeFilter,
    icon_machine: EyeIconMachine,
    scroll: ScrollController,
    ui_atlas: IconAtlas,
    overlay: EyeOverlay,
    gaze_dot: GazeDotOverlay,
    main_win: MainWindow,
    calib_win: CalibWindow,
    debug_win: DebugWindow,
    settings_win: SettingsWindow,
    epoch: Instant,
    test_screen_open: bool,
    last_cfg_check: Instant,
    last_dash_paint: Instant,
    last_cfg_mtime: Option<std::time::SystemTime>,
    stop_flag: Arc<AtomicBool>,
}

thread_local! {
    static APP: RefCell<Option<AppRuntime>> = const { RefCell::new(None) };
}

fn find_icons_dir() -> Option<std::path::PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        for dir in exe.ancestors().take(5) {
            candidates.push(dir.join("assets").join("icons"));
        }
    }
    candidates.push(std::path::PathBuf::from("assets/icons"));
    candidates.push(std::path::PathBuf::from("../../assets/icons"));
    candidates.into_iter().find(|p| p.exists())
}

#[cfg(all(windows, not(debug_assertions)))]
fn attach_parent_console() {
    const ATTACH_PARENT_PROCESS: u32 = u32::MAX;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AttachConsole(dw_process_id: u32) -> i32;
    }
    unsafe {
        let _ = AttachConsole(ATTACH_PARENT_PROCESS);
    }
}

#[cfg(not(all(windows, not(debug_assertions))))]
fn attach_parent_console() {}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--self-test") {
        attach_parent_console();
        let code = run_self_test();
        std::process::exit(code);
    }
    if args.iter().any(|a| a == "--probe-camera") {
        attach_parent_console();
        let code = run_probe_camera();
        std::process::exit(code);
    }

    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }

    let cfg_dir = default_config_dir();
    let cfg_path = default_config_path();
    let (cfg, warnings) = AppConfig::load_or_default(&cfg_path);
    for w in warnings {
        eprintln!("[config] {w}");
    }

    let screen_w = unsafe { GetSystemMetrics(SM_CXSCREEN).max(640) as u32 };
    let screen_h = unsafe { GetSystemMetrics(SM_CYSCREEN).max(480) as u32 };

    let prof_path = calibration_profile_path(
        &cfg_dir,
        "PRIMARY",
        screen_w,
        screen_h,
        cfg.scroll.glasses_mode,
    );
    let profile = std::fs::read_to_string(&prof_path)
        .ok()
        .and_then(|s| CalibrationProfile::from_toml_str(&s).ok());

    {
        let mut sh = SHARED.lock().unwrap();
        sh.quality_cfg = QualityConfig {
            glare_limit: cfg.tracking.glare_limit,
            max_yaw_deg: cfg.tracking.max_yaw_deg,
            max_pitch_deg: cfg.tracking.max_pitch_deg,
            open_eye_median: profile.as_ref().map(|p| p.open_eye_median).unwrap_or(0.28),
            ..Default::default()
        };
        sh.lock_cfg = LockConfig {
            auto_resume_ms: cfg.tracking.auto_resume_seconds * 1000,
            pause_after_ms: cfg.tracking.pause_after_seconds * 1000,
            ..Default::default()
        };
    }

    let hinst: HINSTANCE = unsafe { GetModuleHandleW(None).unwrap().into() };
    let owner_class = w!("LazyReaderOwnerWnd");
    let wc = WNDCLASSW {
        lpfnWndProc: Some(owner_wndproc),
        hInstance: hinst,
        lpszClassName: owner_class,
        ..Default::default()
    };
    unsafe {
        let _ = RegisterClassW(&wc);
    }
    let owner = unsafe {
        CreateWindowExW(
            Default::default(),
            owner_class,
            w!("LazyReader"),
            Default::default(),
            0,
            0,
            0,
            0,
            None,
            None,
            Some(hinst),
            None,
        )
        .expect("create owner window")
    };
    set_owner(owner);

    unsafe {
        let _ = RegisterHotKey(Some(owner), HOTKEY_TOGGLE_ID, MOD_CONTROL | MOD_ALT, 0x4C);
        let _ = RegisterHotKey(Some(owner), HOTKEY_RECENTER_ID, MOD_CONTROL | MOD_ALT, 0x4B);
        let _ = SetTimer(Some(owner), TIMER_TICK_ID, TIMER_TICK_MS, None);
    }

    let icons_dir = find_icons_dir();
    let ui_atlas = IconAtlas::load(48, icons_dir.as_deref());
    let overlay =
        EyeOverlay::new(owner, cfg.eye_icon.clone(), icons_dir.as_deref()).expect("overlay");
    let gaze_dot = GazeDotOverlay::new().expect("gaze dot");
    let main_win = MainWindow::create(hinst, owner).expect("main window");
    let calib_win = CalibWindow::create(hinst).expect("calib window");
    let debug_win = DebugWindow::create(hinst).expect("debug window");
    let settings_win = SettingsWindow::create(hinst, &cfg).expect("settings window");

    let stop_flag = Arc::new(AtomicBool::new(false));
    let worker_stop = stop_flag.clone();
    std::thread::spawn(move || vision_worker(worker_stop));

    let last_cfg_mtime = std::fs::metadata(&cfg_path).and_then(|m| m.modified()).ok();
    let filter = GazeFilter::new(FilterConfig {
        min_cutoff: cfg.smoothing.min_cutoff,
        beta: cfg.smoothing.beta,
        dead_zone_px: cfg.smoothing.dead_zone_px,
        screen_width_px: screen_w,
        screen_height_px: screen_h,
    });
    let icon_machine = EyeIconMachine::new(IconStateConfig {
        hold_ms: cfg.eye_icon.hold_ms,
        lost_ms: cfg.tracking.lost_ms,
        mirror: cfg.eye_icon.mirror,
        ..Default::default()
    });
    let scroll = ScrollController::new(cfg.scroll.clone());

    APP.with(|cell| {
        let mut rt = AppRuntime {
            cfg,
            cfg_path,
            cfg_dir,
            screen_w,
            screen_h,
            state: AppState::Idle,
            profile,
            calib_session: None,
            calib_is_demo: false,
            showing_calib_result: false,
            last_camera_status: "Closed (idle)".into(),
            last_quality: Quality::NoFace,
            last_diagnostics: String::new(),
            last_gaze_info: String::new(),
            last_features: None,
            last_eyes: Eyes::None,
            angle_shifted: false,
            last_icon_state: EyeIconState::Stop,
            preview_active: false,
            filter,
            icon_machine,
            scroll,
            ui_atlas,
            overlay,
            gaze_dot,
            main_win,
            calib_win,
            debug_win,
            settings_win,
            epoch: Instant::now(),
            test_screen_open: false,
            last_cfg_check: Instant::now(),
            last_dash_paint: Instant::now() - Duration::from_secs(1),
            last_cfg_mtime,
            stop_flag,
        };
        update_dashboard(&mut rt, None, mem::current_memory().working_set_mb);
        rt.main_win.show();
        *cell.borrow_mut() = Some(rt);
    });

    if args.iter().any(|a| a == "--settings") {
        APP.with(|cell| {
            if let Some(app) = cell.borrow().as_ref() {
                app.settings_win.show();
            }
        });
    }
    if args.iter().any(|a| a == "--debug") {
        SHARED.lock().unwrap().debug_active = true;
        APP.with(|cell| {
            if let Some(app) = cell.borrow().as_ref() {
                app.debug_win.show();
            }
        });
    }
    if args.iter().any(|a| a == "--calibrate") {
        APP.with(|cell| {
            if let Some(app) = cell.borrow_mut().as_mut() {
                start_calibration(app, false);
            }
        });
    }
    if args.iter().any(|a| a == "--demo-calibrate") {
        APP.with(|cell| {
            if let Some(app) = cell.borrow_mut().as_mut() {
                start_calibration(app, true);
            }
        });
    }
    if args.iter().any(|a| a == "--test-bands") {
        APP.with(|cell| {
            if let Some(app) = cell.borrow_mut().as_mut() {
                open_test_screen(app);
            }
        });
    }

    let mut msg = MSG::default();
    unsafe {
        while GetMessageW(&mut msg, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        let _ = KillTimer(Some(owner), TIMER_TICK_ID);
        let _ = UnregisterHotKey(Some(owner), HOTKEY_TOGGLE_ID);
        let _ = UnregisterHotKey(Some(owner), HOTKEY_RECENTER_ID);
    }

    APP.with(|cell| {
        if let Some(app) = cell.borrow_mut().take() {
            app.stop_flag.store(true, Ordering::Relaxed);
        }
    });
}

fn run_self_test() -> i32 {
    let m0 = mem::current_memory();
    let atlas = IconAtlas::load(48, find_icons_dir().as_deref());
    println!("icons loaded: 9 (size {}px)", atlas.size());

    let Some(dll) = OrtRuntime::find_dll() else {
        eprintln!("SELF-TEST FAIL: onnxruntime.dll not found");
        return 2;
    };
    let Some(models_dir) = find_models_dir() else {
        eprintln!("SELF-TEST FAIL: assets/models not found");
        return 3;
    };

    let rt = match OrtRuntime::load(&dll) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("SELF-TEST FAIL: OrtRuntime::load: {e}");
            return 4;
        }
    };
    let mut det = match EyeDetector::load(
        &rt,
        &models_dir.join("face_detector.onnx"),
        &models_dir.join("face_landmarks.onnx"),
        QualityConfig::default(),
    ) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("SELF-TEST FAIL: EyeDetector::load: {e}");
            return 5;
        }
    };

    let frame = Frame::solid(640, 480, 0, 140, 140, 140);
    let t0 = Instant::now();
    for _ in 0..20 {
        let _ = det.detect_faces(&frame).expect("detect_faces");
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let m1 = mem::current_memory();

    println!(
        "ORT={} | 20x detect_faces={:.1}ms ({:.2}ms/frame)",
        rt.version,
        elapsed_ms,
        elapsed_ms / 20.0
    );
    println!(
        "RAM baseline={:.2}MB | active_ws={:.2}MB | peak_ws={:.2}MB | private={:.2}MB",
        m0.working_set_mb, m1.working_set_mb, m1.peak_working_set_mb, m1.private_page_mb
    );
    if m1.working_set_mb < 100.0 {
        println!("PASS: RAM usage ({:.2} MB) < 100 MB", m1.working_set_mb);
        0
    } else {
        eprintln!("FAIL: RAM usage ({:.2} MB) >= 100 MB", m1.working_set_mb);
        1
    }
}

fn run_probe_camera() -> i32 {
    let Some(dll) = OrtRuntime::find_dll() else {
        eprintln!("onnxruntime.dll not found");
        return 2;
    };
    let Some(models_dir) = find_models_dir() else {
        eprintln!("assets/models not found");
        return 3;
    };
    let rt = match OrtRuntime::load(&dll) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("ORT load error: {e}");
            return 4;
        }
    };
    let mut det = match EyeDetector::load(
        &rt,
        &models_dir.join("face_detector.onnx"),
        &models_dir.join("face_landmarks.onnx"),
        QualityConfig::default(),
    ) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Detector load error: {e}");
            return 5;
        }
    };
    let mut cam = match MediaFoundationCamera::open_default() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Camera open error: {e}");
            return 6;
        }
    };
    let mut lock = UserLock::new(LockConfig::default());
    println!("Opened camera {:?}", cam.resolution());
    for i in 0..12 {
        match cam.read_latest() {
            Ok(Some(frame)) => {
                let (mean, std) = frame.luma_mean_std();
                if lock.anchor().is_none()
                    && let Ok(faces) = det.detect_faces(&frame)
                    && faces.len() == 1
                {
                    lock.lock_initial(&faces, frame.t_ms);
                }
                match det.process(&frame, &mut lock, 30.0) {
                    Ok((ef, snap)) => println!(
                        "[{i:02}] {}x{} luma={mean:.1}±{std:.1} faces={} q={:?} eyes={:?} {}",
                        frame.width,
                        frame.height,
                        ef.faces_seen,
                        ef.quality,
                        ef.eyes,
                        snap.diagnostics
                    ),
                    Err(e) => println!("[{i:02}] process error: {e}"),
                }
            }
            Ok(None) => println!("[{i:02}] no frame"),
            Err(e) => {
                println!("[{i:02}] read error: {e}");
                break;
            }
        }
        std::thread::sleep(Duration::from_millis(80));
    }
    0
}

fn set_worker_status(msg: &str) {
    let mut sh = SHARED.lock().unwrap();
    sh.latest = Some(WorkerPacket {
        eye_frame: EyeFrame::empty(0, Quality::NoFace),
        snapshot: DebugSnapshot {
            frame_width: 0,
            frame_height: 0,
            faces: Vec::new(),
            locked_box: None,
            eye_points: Vec::new(),
            quality: Quality::NoFace,
            eyes: Eyes::None,
            lock: Lock::Lost,
            fps: 0.0,
            diagnostics: msg.to_string(),
        },
        debug_rgb: None,
        width: 0,
        height: 0,
        error: Some(msg.to_string()),
    });
}

fn vision_worker(stop: Arc<AtomicBool>) {
    let mut camera: Option<MediaFoundationCamera> = None;
    let mut rt_and_models_loaded = false;
    let mut model_error: Option<String> = None;
    let mut detector: Option<EyeDetector<'static>> = None;
    let mut user_lock = UserLock::new(LockConfig::default());
    let mut fps_ema = 0.0f32;
    let mut last_frame_at: Option<Instant> = None;

    while !stop.load(Ordering::Relaxed) {
        let (want_cam, want_dbg, reset_lock, hotkey_resume, qcfg, lcfg) = {
            let mut sh = SHARED.lock().unwrap();
            let rl = sh.lock_reset_req;
            let hr = sh.hotkey_resume_req;
            sh.lock_reset_req = false;
            sh.hotkey_resume_req = false;
            (
                sh.camera_requested,
                sh.debug_active,
                rl,
                hr,
                sh.quality_cfg,
                sh.lock_cfg,
            )
        };

        user_lock.update_config(lcfg);
        if reset_lock {
            user_lock.reset();
        }
        if hotkey_resume {
            let now_ms = last_frame_at
                .map(|t| t.elapsed().as_millis() as u64)
                .unwrap_or(0);
            user_lock.resume_from_hotkey(now_ms);
        }

        if !want_cam && !want_dbg {
            if camera.is_some() {
                camera = None;
            }
            std::thread::sleep(Duration::from_millis(80));
            continue;
        }

        if camera.is_none() {
            set_worker_status("Opening camera device...");
            match MediaFoundationCamera::open_default() {
                Ok(cam) => {
                    let info = cam.format_info();
                    set_worker_status(&format!("Camera opened ({info}), waiting for frame..."));
                    camera = Some(cam);
                }
                Err(err) => {
                    set_worker_status(&err.to_string());
                    std::thread::sleep(Duration::from_millis(500));
                    continue;
                }
            }
        }

        if !rt_and_models_loaded {
            rt_and_models_loaded = true;
            match (OrtRuntime::find_dll(), find_models_dir()) {
                (Some(dll), Some(mdir)) => match OrtRuntime::load(&dll) {
                    Ok(rt) => {
                        let leaked: &'static OrtRuntime = Box::leak(Box::new(rt));
                        match EyeDetector::load(
                            leaked,
                            &mdir.join("face_detector.onnx"),
                            &mdir.join("face_landmarks.onnx"),
                            qcfg,
                        ) {
                            Ok(det) => {
                                detector = Some(det);
                                model_error = None;
                            }
                            Err(e) => {
                                let msg = format!("Model load error: {e}");
                                model_error = Some(msg.clone());
                                set_worker_status(&msg);
                            }
                        }
                    }
                    Err(e) => {
                        let msg = format!("ORT load error: {e}");
                        model_error = Some(msg.clone());
                        set_worker_status(&msg);
                    }
                },
                (None, _) => {
                    let msg = "onnxruntime.dll not found".to_string();
                    model_error = Some(msg.clone());
                    set_worker_status(&msg);
                }
                (_, None) => {
                    let msg = "assets/models/*.onnx not found".to_string();
                    model_error = Some(msg.clone());
                    set_worker_status(&msg);
                }
            }
        }

        let Some(cam) = camera.as_mut() else {
            continue;
        };
        match cam.read_latest() {
            Ok(Some(frame)) => {
                let now = Instant::now();
                if let Some(prev) = last_frame_at {
                    let dt = now.duration_since(prev).as_secs_f32().max(0.001);
                    let inst = 1.0 / dt;
                    fps_ema = if fps_ema == 0.0 {
                        inst
                    } else {
                        fps_ema * 0.85 + inst * 0.15
                    };
                }
                last_frame_at = Some(now);

                let (ef, snap) = if let Some(det) = detector.as_mut() {
                    det.quality_cfg = qcfg;
                    if user_lock.anchor().is_none()
                        && let Ok(faces) = det.detect_faces(&frame)
                        && faces.len() == 1
                    {
                        user_lock.lock_initial(&faces, frame.t_ms);
                    }
                    det.process(&frame, &mut user_lock, fps_ema)
                        .unwrap_or_else(|_| {
                            (
                                EyeFrame::empty(frame.t_ms, Quality::NoFace),
                                DebugSnapshot {
                                    frame_width: frame.width,
                                    frame_height: frame.height,
                                    faces: Vec::new(),
                                    locked_box: None,
                                    eye_points: Vec::new(),
                                    quality: Quality::NoFace,
                                    eyes: Eyes::None,
                                    lock: Lock::Lost,
                                    fps: fps_ema,
                                    diagnostics: "Detector error".into(),
                                },
                            )
                        })
                } else {
                    (
                        EyeFrame::empty(frame.t_ms, Quality::NoFace),
                        DebugSnapshot {
                            frame_width: frame.width,
                            frame_height: frame.height,
                            faces: Vec::new(),
                            locked_box: None,
                            eye_points: Vec::new(),
                            quality: Quality::NoFace,
                            eyes: Eyes::None,
                            lock: Lock::Lost,
                            fps: fps_ema,
                            diagnostics: model_error
                                .clone()
                                .unwrap_or_else(|| "ONNX models not loaded".into()),
                        },
                    )
                };

                // Include RGB preview for MainWindow dashboard or Debug View (latest-frame-only).
                let mut sh = SHARED.lock().unwrap();
                sh.latest = Some(WorkerPacket {
                    eye_frame: ef,
                    snapshot: snap,
                    debug_rgb: Some(frame.rgb),
                    width: frame.width,
                    height: frame.height,
                    error: None,
                });
            }
            Ok(None) => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                set_worker_status(&format!("Camera read error: {e}"));
                camera = None;
                std::thread::sleep(Duration::from_millis(400));
            }
        }
    }
}

fn start_calibration(app: &mut AppRuntime, demo: bool) {
    app.test_screen_open = false;
    app.showing_calib_result = false;
    app.calib_is_demo = demo;
    app.state = AppState::Calibrating;
    let seed = app.epoch.elapsed().as_nanos() as u64;
    let sess = CalibrationSession::new(
        app.cfg.calibration.clone(),
        "PRIMARY".into(),
        app.screen_w,
        app.screen_h,
        app.cfg.scroll.glasses_mode,
        seed,
    );
    let initial_view = sess.view();
    app.calib_session = Some(sess);

    {
        let mut cs = CALIB_STATE.lock().unwrap();
        cs.test_mode = false;
        cs.demo_mode = demo;
        cs.result_summary = None;
        cs.view = Some(initial_view);
        cs.screen_w = app.screen_w;
        cs.screen_h = app.screen_h;
        cs.top_zone = app.cfg.scroll.top_zone;
        cs.bottom_zone = app.cfg.scroll.bottom_zone;
        cs.setup_message = if demo {
            "Move the mouse pointer to each glowing dot (or hold still) to complete calibration."
                .into()
        } else {
            "Connecting to camera... Click Close (Esc) to cancel.".into()
        };
    }

    if !demo {
        let mut sh = SHARED.lock().unwrap();
        sh.camera_requested = true;
        sh.lock_reset_req = true;
        app.last_camera_status = "Opening camera...".into();
    }
    app.overlay.set_state(None); // OVL-05: hide floating icon while calibrating
    app.calib_win.show();
    app.calib_win.redraw();
}

fn open_test_screen(app: &mut AppRuntime) {
    app.showing_calib_result = false;
    app.calib_session = None;
    app.test_screen_open = true;

    let has_real_profile = app.profile.is_some();
    let use_demo_mouse = !has_real_profile || app.last_camera_status.contains("No camera");
    {
        let mut cs = CALIB_STATE.lock().unwrap();
        cs.test_mode = true;
        cs.test_demo_mouse = use_demo_mouse;
        cs.result_summary = None;
        cs.test_feedback.clear();
        cs.top_zone = app.cfg.scroll.top_zone;
        cs.bottom_zone = app.cfg.scroll.bottom_zone;
        cs.test_gaze_x = 0.5;
        cs.test_gaze_y = 0.5;
    }
    if !use_demo_mouse {
        SHARED.lock().unwrap().camera_requested = true;
    }
    app.calib_win.show();
    app.calib_win.redraw();
}

fn synthetic_demo_frame(t_ms: u64, mx: f32, my: f32) -> EyeFrame {
    let mut f = [0.0f32; feat::DIM];
    let n = ((t_ms as f32) * 0.017).sin() * 0.002;
    f[feat::LEFT_U] = (mx - 0.5) * 0.40 + n;
    f[feat::LEFT_V] = (my - 0.5) * 0.30 - n * 0.5;
    f[feat::RIGHT_U] = (mx - 0.5) * 0.40 - n * 0.4;
    f[feat::RIGHT_V] = (my - 0.5) * 0.30 + n * 0.3;
    f[feat::LEFT_OPEN] = 0.30;
    f[feat::RIGHT_OPEN] = 0.30;
    f[feat::YAW] = (mx - 0.5) * 2.0;
    f[feat::PITCH] = (my - 0.5) * 1.5;
    f[feat::FACE_X] = 0.5;
    f[feat::FACE_Y] = 0.5;
    f[feat::EYE_DIST] = 0.25;
    EyeFrame {
        t_ms,
        features: Some(f),
        eyes: Eyes::Both,
        quality: Quality::Good,
        lock: Lock::Locked,
        faces_seen: 1,
    }
}

fn apply_config_live(app: &mut AppRuntime) {
    let icons_dir = find_icons_dir();
    app.overlay
        .apply_config(app.cfg.eye_icon.clone(), icons_dir.as_deref());
    app.filter.update_config(FilterConfig {
        min_cutoff: app.cfg.smoothing.min_cutoff,
        beta: app.cfg.smoothing.beta,
        dead_zone_px: app.cfg.smoothing.dead_zone_px,
        screen_width_px: app.screen_w,
        screen_height_px: app.screen_h,
    });
    app.icon_machine.update_config(IconStateConfig {
        hold_ms: app.cfg.eye_icon.hold_ms,
        lost_ms: app.cfg.tracking.lost_ms,
        mirror: app.cfg.eye_icon.mirror,
        ..Default::default()
    });
    app.scroll.update_config(app.cfg.scroll.clone());
    let mut cs = CALIB_STATE.lock().unwrap();
    cs.top_zone = app.cfg.scroll.top_zone;
    cs.bottom_zone = app.cfg.scroll.bottom_zone;
    drop(cs);
    let mut sh = SHARED.lock().unwrap();
    sh.quality_cfg.glare_limit = app.cfg.tracking.glare_limit;
    sh.quality_cfg.max_yaw_deg = app.cfg.tracking.max_yaw_deg;
    sh.quality_cfg.max_pitch_deg = app.cfg.tracking.max_pitch_deg;
    sh.lock_cfg.auto_resume_ms = app.cfg.tracking.auto_resume_seconds * 1000;
    sh.lock_cfg.pause_after_ms = app.cfg.tracking.pause_after_seconds * 1000;
}

fn tick(app: &mut AppRuntime) {
    if app.last_cfg_check.elapsed() >= Duration::from_millis(500) {
        app.last_cfg_check = Instant::now();
        let mtime = std::fs::metadata(&app.cfg_path)
            .and_then(|m| m.modified())
            .ok();
        if mtime.is_some() && mtime != app.last_cfg_mtime {
            app.last_cfg_mtime = mtime;
            let (cfg, warnings) = AppConfig::load_or_default(&app.cfg_path);
            for w in warnings {
                eprintln!("[config reload] {w}");
            }
            app.cfg = cfg;
            app.settings_win.load_from(&app.cfg);
            apply_config_live(app);
        }
    }

    let now_ms = app.epoch.elapsed().as_millis() as u64;
    let packet = SHARED.lock().unwrap().latest.take();
    let ram_mb = mem::current_memory().working_set_mb;

    let mut cur_quality = app.last_quality;
    let mut filtered_gaze: Option<(f32, f32)> = app.filter.last();

    // Handle Demo 5x5 Calibration (driven by mouse position so users without a camera can test!).
    if app.state == AppState::Calibrating && app.calib_is_demo && !app.showing_calib_result {
        let (mx, my) = CALIB_STATE.lock().unwrap().mouse_norm;
        if let Some(sess) = app.calib_session.as_mut() {
            let dot = sess.view().dot.unwrap_or((0.5, 0.5));
            let near = ((mx - dot.0).powi(2) + (my - dot.1).powi(2)).sqrt() < 0.14;
            let ef = if near {
                synthetic_demo_frame(now_ms, dot.0, dot.1)
            } else {
                // Gently auto-advance tip while waiting for mouse.
                EyeFrame::empty(now_ms, Quality::NoFace)
            };
            let view = sess.step(&ef, false);
            handle_calib_view(app, view);
        }
    }

    // Handle demo mouse test band preview updating the floating eye icon too.
    if app.test_screen_open {
        let (demo_mouse, gx, gy) = {
            let cs = CALIB_STATE.lock().unwrap();
            (cs.test_demo_mouse, cs.test_gaze_x, cs.test_gaze_y)
        };
        if demo_mouse {
            filtered_gaze = Some((gx, gy));
            cur_quality = Quality::Good;
        }
    }

    if let Some(ref pkt) = packet {
        if let Some(ref err) = pkt.error {
            app.last_camera_status = err.clone();
        } else {
            app.last_camera_status = format!(
                "Live ({}×{} @ {:.0} fps)",
                pkt.width, pkt.height, pkt.snapshot.fps
            );
        }
        cur_quality = pkt.eye_frame.quality;
        app.last_quality = cur_quality;
        app.last_diagnostics = pkt.snapshot.diagnostics.clone();
        if pkt.eye_frame.quality == Quality::Good
            && let Some(f) = pkt.eye_frame.features
        {
            app.last_features = Some(f);
            app.last_eyes = pkt.eye_frame.eyes;
            app.angle_shifted = app
                .profile
                .as_ref()
                .map(|p| p.camera_angle_shifted(&f))
                .unwrap_or(false);
        }
        let cur_lock = pkt.eye_frame.lock;

        if app.state == AppState::Calibrating && !app.calib_is_demo && !app.showing_calib_result {
            {
                let mut cs = CALIB_STATE.lock().unwrap();
                cs.setup_message = if let Some(ref err) = pkt.error {
                    format!("{err} — Close (Esc) and use 'Demo 5×5 (Mouse, No Camera)' to test.")
                } else {
                    let hint = match pkt.eye_frame.quality {
                        Quality::Good => "Filling dot...",
                        Quality::NoFace => "No face seen — center your face in view",
                        Quality::Blink => "Keep eyes open while looking at the dot",
                        Quality::HeadTurned => "Turn head straight toward the screen",
                        Quality::TooDark => "Room is too dark — turn on more light",
                        Quality::TooSmall => "Move a little closer to the camera",
                        Quality::Glare => "Glare on glasses — tilt screen or glasses slightly",
                        Quality::Covered => "Face or eyes appear covered",
                    };
                    format!("{hint}\n{}", pkt.snapshot.diagnostics)
                };
            }
            if let Some(sess) = app.calib_session.as_mut() {
                let interfering = pkt.eye_frame.faces_seen > 1;
                let view = sess.step(&pkt.eye_frame, interfering);
                handle_calib_view(app, view);
            } else {
                app.calib_win.redraw();
            }
        } else if (matches!(app.state, AppState::Reading | AppState::FaceLost)
            || app.test_screen_open)
            && !CALIB_STATE.lock().unwrap().test_demo_mouse
        {
            let raw_gaze = match (app.profile.as_ref(), pkt.eye_frame.features.as_ref()) {
                (Some(prof), Some(feats)) => prof.predict_for_eyes(feats, pkt.eye_frame.eyes),
                _ => None,
            };
            filtered_gaze = app.filter.update(raw_gaze, cur_quality, now_ms);

            if app.test_screen_open {
                let mut cs = CALIB_STATE.lock().unwrap();
                cs.test_mode = true;
                if let Some((gx, gy)) = filtered_gaze {
                    cs.test_gaze_x = gx;
                    cs.test_gaze_y = gy;
                }
                drop(cs);
                app.calib_win.redraw();
            } else {
                let allow_reread = app.cfg.scroll.allow_scroll_up;
                let delta = app.scroll.step(
                    app.state,
                    cur_lock,
                    cur_quality,
                    allow_reread,
                    filtered_gaze,
                    now_ms,
                );
                if let Some((gx, gy)) = filtered_gaze {
                    let zone = if cur_lock != Lock::Locked {
                        "LOCK LOST".to_string()
                    } else if cur_quality != Quality::Good {
                        format!("HOLD: {cur_quality:?}")
                    } else if gy >= app.cfg.scroll.bottom_zone {
                        "SCROLL DOWN".to_string()
                    } else if gy <= app.cfg.scroll.top_zone {
                        if allow_reread {
                            "SCROLL UP".to_string()
                        } else {
                            "UP (reread off: Usable)".to_string()
                        }
                    } else {
                        "READING".to_string()
                    };
                    app.last_gaze_info = format!("gaze=({gx:.2}, {gy:.2}) [{zone}] wheel={delta}");
                }
                if delta != 0 {
                    send_wheel_scroll(delta);
                }
            }
        }

        if SHARED.lock().unwrap().debug_active {
            let mut ds = DEBUG_STATE.lock().unwrap();
            if let Some(ref rgb) = pkt.debug_rgb {
                ds.rgb = rgb.clone();
                ds.width = pkt.width;
                ds.height = pkt.height;
            }
            ds.snapshot = Some(pkt.snapshot.clone());
            ds.ram_mb = ram_mb;
            ds.status = pkt.error.clone().unwrap_or_default();
            drop(ds);
            app.debug_win.redraw();
        }
    }

    let icon_state = app
        .icon_machine
        .update(app.state, cur_quality, filtered_gaze, now_ms);
    if let Some(s) = icon_state {
        app.last_icon_state = s;
    }
    app.overlay.set_state(icon_state);

    // Show live click-through gaze dot when enabled during Reading (or live Preview with profile).
    let dot_pos = if app.cfg.eye_icon.show_gaze_dot
        && !app.test_screen_open
        && matches!(app.state, AppState::Reading)
        && !matches!(cur_quality, Quality::NoFace | Quality::Covered)
    {
        filtered_gaze.map(|(gx, gy)| {
            let x = (gx.clamp(0.0, 1.0) * (app.screen_w.saturating_sub(1)) as f32).round() as i32;
            let y = (gy.clamp(0.0, 1.0) * (app.screen_h.saturating_sub(1)) as f32).round() as i32;
            (x, y)
        })
    } else {
        None
    };
    app.gaze_dot.update(dot_pos);
    if SHARED.lock().unwrap().debug_active {
        DEBUG_STATE.lock().unwrap().icon_state = icon_state;
    }

    if app.last_dash_paint.elapsed() >= Duration::from_millis(120) {
        app.last_dash_paint = Instant::now();
        update_dashboard(app, packet.as_ref(), ram_mb);
    }
}

fn handle_calib_view(app: &mut AppRuntime, view: lr_gaze::CalibView) {
    let done = view.phase == CalibPhase::Done;
    let aborted = view.phase == CalibPhase::Aborted;
    let grade = view.result_grade;
    {
        let mut cs = CALIB_STATE.lock().unwrap();
        cs.test_mode = false;
        cs.view = Some(view);
    }
    if done {
        let mut ex = 0.0f32;
        let mut ey = 0.0f32;
        if let Some(sess) = app.calib_session.as_mut()
            && let Some(prof) = sess.take_profile()
        {
            ex = prof.median_err_x;
            ey = prof.median_err_y;
            if !app.calib_is_demo {
                let ppath = calibration_profile_path(
                    &app.cfg_dir,
                    "PRIMARY",
                    app.screen_w,
                    app.screen_h,
                    app.cfg.scroll.glasses_mode,
                );
                if let Ok(text) = prof.to_toml_string() {
                    let _ = write_atomic(&ppath, text.as_bytes());
                }
                SHARED.lock().unwrap().quality_cfg.open_eye_median = prof.open_eye_median;
                app.profile = Some(prof);
            }
        }
        if let Some(g) = grade {
            let mut cs = CALIB_STATE.lock().unwrap();
            cs.result_summary = Some((g, ex, ey, app.calib_is_demo));
            app.showing_calib_result = true;
        }
        app.calib_session = None;
        app.state = AppState::Idle;
        SHARED.lock().unwrap().camera_requested = false;
        app.last_camera_status = "Closed (idle)".into();
    } else if aborted {
        app.calib_session = None;
        app.showing_calib_result = false;
        app.calib_win.hide();
        app.state = AppState::Idle;
        SHARED.lock().unwrap().camera_requested = false;
        app.last_camera_status = "Closed (idle)".into();
    }
    app.calib_win.redraw();
}

fn update_dashboard(app: &mut AppRuntime, pkt: Option<&WorkerPacket>, ram_mb: f64) {
    let cam_open = app.preview_active
        || SHARED.lock().unwrap().camera_requested
        || SHARED.lock().unwrap().debug_active;
    let mut ds = DASHBOARD_STATE.lock().unwrap();
    ds.app_state = app.state;
    ds.icon_state = app.last_icon_state;
    ds.icon_bmp = Some(app.ui_atlas.get(app.last_icon_state).clone());
    ds.ram_mb = ram_mb;
    ds.camera_open = cam_open;
    ds.show_gaze_dot = app.cfg.eye_icon.show_gaze_dot;
    ds.allow_scroll_up = app.cfg.scroll.allow_scroll_up;
    ds.camera_status = app.last_camera_status.clone();
    ds.glasses_mode = app.cfg.scroll.glasses_mode;
    if let Some(ref p) = app.profile {
        ds.profile_grade = Some(p.grade);
        ds.profile_summary = format!(
            "{:?} ({:.1}% V / {:.1}% H{})",
            p.grade,
            p.median_err_y * 100.0,
            p.median_err_x * 100.0,
            if p.grade.allow_reread() {
                ""
            } else {
                ", reread off"
            }
        );
    } else {
        ds.profile_grade = None;
        ds.profile_summary = "Not calibrated yet".into();
    }
    ds.quality_label = if cam_open && !app.last_diagnostics.is_empty() {
        format!("{:?} • Icon: {:?}", app.last_quality, app.last_icon_state)
    } else {
        match app.state {
            AppState::Idle => format!("Icon: {:?}", app.last_icon_state),
            _ => format!("{:?} • Icon: {:?}", app.last_quality, app.last_icon_state),
        }
    };
    if let Some(p) = pkt {
        if let Some(ref rgb) = p.debug_rgb {
            ds.preview_rgb = rgb.clone();
            ds.preview_w = p.width;
            ds.preview_h = p.height;
        }
        ds.vision_snap = Some(p.snapshot.clone());
    } else if !cam_open {
        ds.preview_w = 0;
        ds.preview_h = 0;
        ds.vision_snap = None;
    }
    ds.status_banner = if app.last_camera_status.contains("No camera") {
        "No webcam detected — click 'Test Calibration Bands' or 'Demo 5×5 (Mouse, No Camera)' to try the UI."
            .into()
    } else if app.state == AppState::Reading && app.angle_shifted {
        "Camera angle shifted! Look at center & press Ctrl+Alt+K to adapt (or click-teach in Test Bands)."
            .into()
    } else if app.state == AppState::Reading && !app.last_gaze_info.is_empty() {
        app.last_gaze_info.clone()
    } else if cam_open && !app.last_diagnostics.is_empty() {
        app.last_diagnostics.clone()
    } else if !cam_open && app.state == AppState::Idle {
        "Click 'Open Camera Preview' to check your face & eye tracking before calibrating.".into()
    } else {
        "Ctrl+Alt+L: Pause/Resume  •  Ctrl+Alt+K: Recenter to camera angle  •  No images saved."
            .into()
    };
    drop(ds);
    app.main_win.refresh();
}

fn show_tray_menu(hwnd: HWND, app: &AppRuntime) {
    unsafe {
        let Ok(menu) = CreatePopupMenu() else {
            return;
        };
        let _ = AppendMenuW(menu, MF_STRING, MENU_SHOW_UI, w!("Open Lazy Reader"));
        let start_label = if app.state == AppState::Idle {
            w!("Start Reading")
        } else {
            w!("Stop Reading")
        };
        let pause_label = if app.state == AppState::Paused {
            w!("Resume (Ctrl+Alt+L)")
        } else {
            w!("Pause (Ctrl+Alt+L)")
        };
        let _ = AppendMenuW(menu, MF_STRING, MENU_START_STOP, start_label);
        let _ = AppendMenuW(menu, MF_STRING, MENU_PAUSE_RESUME, pause_label);
        let _ = AppendMenuW(menu, MF_STRING, MENU_RECALIBRATE, w!("Recalibrate (5x5)"));
        let _ = AppendMenuW(
            menu,
            MF_STRING,
            MENU_RECENTER,
            w!("Recenter Angle (Ctrl+Alt+K)"),
        );
        let _ = AppendMenuW(menu, MF_STRING, MENU_TEST_SCREEN, w!("Test Bands"));
        let _ = AppendMenuW(
            menu,
            MF_STRING,
            MENU_TOGGLE_DOT,
            if app.cfg.eye_icon.show_gaze_dot {
                w!("Live Gaze Dot [on]")
            } else {
                w!("Live Gaze Dot [off]")
            },
        );
        let _ = AppendMenuW(
            menu,
            MF_STRING,
            MENU_GLASSES_NO,
            if app.cfg.scroll.glasses_mode == GlassesMode::WithoutGlasses {
                w!("Profile: Without glasses [active]")
            } else {
                w!("Profile: Without glasses")
            },
        );
        let _ = AppendMenuW(
            menu,
            MF_STRING,
            MENU_GLASSES_YES,
            if app.cfg.scroll.glasses_mode == GlassesMode::WithGlasses {
                w!("Profile: With glasses [active]")
            } else {
                w!("Profile: With glasses")
            },
        );
        let _ = AppendMenuW(menu, MF_STRING, MENU_SETTINGS, w!("Settings..."));
        let _ = AppendMenuW(menu, MF_STRING, MENU_DEBUG, w!("Debug View"));
        let _ = AppendMenuW(menu, MF_STRING, MENU_EXIT, w!("Exit"));

        let mut pt = POINT::default();
        let _ = GetCursorPos(&mut pt);
        let _ = SetForegroundWindow(hwnd);
        let _ = TrackPopupMenu(
            menu,
            TPM_LEFTALIGN | TPM_BOTTOMALIGN,
            pt.x,
            pt.y,
            None,
            hwnd,
            None,
        );
        let _ = DestroyMenu(menu);
    }
}

fn recenter_current_angle(app: &mut AppRuntime) {
    let Some(feats) = app.last_features else {
        app.last_gaze_info = "Cannot recenter yet — no valid eye frame seen.".into();
        return;
    };
    let Some(prof) = app.profile.as_mut() else {
        app.last_gaze_info = "No calibration profile yet — run 5×5 Calibration first.".into();
        return;
    };
    prof.adapt_offset(0.5, 0.5, &feats);
    app.angle_shifted = false;
    let ppath = calibration_profile_path(
        &app.cfg_dir,
        "PRIMARY",
        app.screen_w,
        app.screen_h,
        app.cfg.scroll.glasses_mode,
    );
    if let Ok(text) = prof.to_toml_string() {
        let _ = write_atomic(&ppath, text.as_bytes());
    }
    app.last_gaze_info = format!(
        "Adapted to camera angle! offset=({:+.2}, {:+.2}) saved.",
        prof.offset_x, prof.offset_y
    );
    app.filter.reset();
    update_dashboard(app, None, mem::current_memory().working_set_mb);
}

fn teach_at_point(app: &mut AppRuntime, tx: f32, ty: f32) {
    let Some(feats) = app.last_features else {
        CALIB_STATE.lock().unwrap().test_feedback =
            "No live eye frame yet — look steadily at the spot with good light, then click.".into();
        app.calib_win.redraw();
        return;
    };
    let Some(prof) = app.profile.as_mut() else {
        return;
    };
    let before = prof.predict_for_eyes(&feats, app.last_eyes);
    let err_before = before
        .map(|(bx, by)| ((bx - tx).powi(2) + (by - ty).powi(2)).sqrt() * 100.0)
        .unwrap_or(0.0);

    let refit = prof.teach_sample(tx, ty, &feats, app.last_eyes);
    let after = prof.predict_for_eyes(&feats, app.last_eyes);
    let err_after = after
        .map(|(ax, ay)| ((ax - tx).powi(2) + (ay - ty).powi(2)).sqrt() * 100.0)
        .unwrap_or(0.0);
    let total = prof.adapt_samples.len();
    let taught = prof
        .adapt_samples
        .iter()
        .filter(|s| s.group_id >= 10_000)
        .count();

    app.angle_shifted = false;
    let ppath = calibration_profile_path(
        &app.cfg_dir,
        "PRIMARY",
        app.screen_w,
        app.screen_h,
        app.cfg.scroll.glasses_mode,
    );
    if let Ok(text) = prof.to_toml_string() {
        let _ = write_atomic(&ppath, text.as_bytes());
    }
    {
        let mut cs = CALIB_STATE.lock().unwrap();
        if let Some((ax, ay)) = after {
            cs.test_gaze_x = ax;
            cs.test_gaze_y = ay;
        }
        cs.test_feedback = format!(
            "Learned ({:.0}%, {:.0}%) • err {:.0}%→{:.0}% • {} ({taught} taught / {total} total) • Esc when done",
            tx * 100.0,
            ty * 100.0,
            err_before,
            err_after,
            if refit {
                "refitted 4× weight"
            } else {
                "offset adapted"
            }
        );
    }
    app.filter.reset();
    app.calib_win.redraw();
}

fn toggle_glasses(app: &mut AppRuntime, mode: GlassesMode) {
    app.cfg.scroll.glasses_mode = mode;
    let _ = app.cfg.save_atomic(&app.cfg_path);
    let ppath = calibration_profile_path(&app.cfg_dir, "PRIMARY", app.screen_w, app.screen_h, mode);
    app.profile = std::fs::read_to_string(&ppath)
        .ok()
        .and_then(|s| CalibrationProfile::from_toml_str(&s).ok());
    if let Some(ref p) = app.profile {
        SHARED.lock().unwrap().quality_cfg.open_eye_median = p.open_eye_median;
    }
    app.settings_win.load_from(&app.cfg);
    update_dashboard(app, None, mem::current_memory().working_set_mb);
}

unsafe extern "system" fn owner_wndproc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_TIMER => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    tick(app);
                }
            });
            LRESULT(0)
        }
        WM_HOTKEY if wparam.0 == HOTKEY_RECENTER_ID as usize => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    recenter_current_angle(app);
                }
            });
            LRESULT(0)
        }
        WM_HOTKEY | WM_APP_UI_PAUSE => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    match app.state {
                        AppState::Reading | AppState::FaceLost => app.state = AppState::Paused,
                        AppState::Paused => {
                            app.state = AppState::Reading;
                            SHARED.lock().unwrap().hotkey_resume_req = true;
                        }
                        _ => {}
                    }
                }
            });
            LRESULT(0)
        }
        WM_APP_UI_START_STOP => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    if app.state == AppState::Idle {
                        if app.profile.is_some() {
                            app.state = AppState::Reading;
                            SHARED.lock().unwrap().camera_requested = true;
                            app.last_camera_status = "Opening camera...".into();
                        } else {
                            start_calibration(app, false);
                        }
                    } else {
                        app.state = AppState::Idle;
                        app.calib_session = None;
                        app.calib_win.hide();
                        SHARED.lock().unwrap().camera_requested = false;
                        app.last_camera_status = "Closed (idle)".into();
                    }
                }
            });
            LRESULT(0)
        }
        WM_APP_UI_CALIBRATE => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    start_calibration(app, false);
                }
            });
            LRESULT(0)
        }
        WM_APP_UI_DEMO_CALIB => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    start_calibration(app, true);
                }
            });
            LRESULT(0)
        }
        WM_APP_UI_TEST_SCREEN | WM_APP_CALIB_OPEN_TEST => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    open_test_screen(app);
                }
            });
            LRESULT(0)
        }
        WM_APP_UI_TOGGLE_CAMERA => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    app.preview_active = !app.preview_active;
                    let mut sh = SHARED.lock().unwrap();
                    if app.preview_active {
                        sh.camera_requested = true;
                        sh.lock_reset_req = true;
                        app.last_camera_status = "Opening camera...".into();
                    } else if app.state == AppState::Idle {
                        sh.camera_requested = false;
                        app.last_camera_status = "Closed (idle)".into();
                        app.last_diagnostics.clear();
                    }
                    drop(sh);
                    update_dashboard(app, None, mem::current_memory().working_set_mb);
                }
            });
            LRESULT(0)
        }
        WM_APP_UI_TOGGLE_DOT => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    app.cfg.eye_icon.show_gaze_dot = !app.cfg.eye_icon.show_gaze_dot;
                    let _ = app.cfg.save_atomic(&app.cfg_path);
                    if !app.cfg.eye_icon.show_gaze_dot {
                        app.gaze_dot.update(None);
                    }
                    app.settings_win.load_from(&app.cfg);
                    update_dashboard(app, None, mem::current_memory().working_set_mb);
                }
            });
            LRESULT(0)
        }
        WM_APP_UI_TOGGLE_SCROLL_UP => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    app.cfg.scroll.allow_scroll_up = !app.cfg.scroll.allow_scroll_up;
                    let _ = app.cfg.save_atomic(&app.cfg_path);
                    app.settings_win.load_from(&app.cfg);
                    update_dashboard(app, None, mem::current_memory().working_set_mb);
                }
            });
            LRESULT(0)
        }
        WM_APP_UI_TOGGLE_GLASSES => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    let next = match app.cfg.scroll.glasses_mode {
                        GlassesMode::WithoutGlasses => GlassesMode::WithGlasses,
                        GlassesMode::WithGlasses => GlassesMode::WithoutGlasses,
                    };
                    toggle_glasses(app, next);
                }
            });
            LRESULT(0)
        }
        WM_APP_UI_SETTINGS => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow().as_ref() {
                    app.settings_win.show();
                }
            });
            LRESULT(0)
        }
        WM_APP_UI_DEBUG => {
            SHARED.lock().unwrap().debug_active = true;
            APP.with(|cell| {
                if let Some(app) = cell.borrow().as_ref() {
                    app.debug_win.show();
                }
            });
            LRESULT(0)
        }
        WM_APP_CALIB_RESTART_DOT => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut()
                    && app.state == AppState::Calibrating
                    && let Some(sess) = app.calib_session.as_mut()
                {
                    let now_ms = app.epoch.elapsed().as_millis() as u64;
                    sess.restart_current_dot(now_ms);
                    CALIB_STATE.lock().unwrap().view = Some(sess.view());
                    app.calib_win.redraw();
                }
            });
            LRESULT(0)
        }
        WM_APP_TEST_TEACH => {
            let tx = (wparam.0 as f32) / 10_000.0;
            let ty = (lparam.0 as f32) / 10_000.0;
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    teach_at_point(app, tx, ty);
                }
            });
            LRESULT(0)
        }
        WM_APP_CALIB_ESC => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    if app.test_screen_open || app.showing_calib_result {
                        app.test_screen_open = false;
                        app.showing_calib_result = false;
                        CALIB_STATE.lock().unwrap().result_summary = None;
                        app.calib_win.hide();
                        if app.state == AppState::Idle && !app.preview_active {
                            SHARED.lock().unwrap().camera_requested = false;
                            app.last_camera_status = "Closed (idle)".into();
                        }
                    } else if let Some(sess) = app.calib_session.as_mut() {
                        sess.cancel();
                        app.calib_session = None;
                        app.calib_win.hide();
                        app.state = AppState::Idle;
                        if !app.preview_active {
                            SHARED.lock().unwrap().camera_requested = false;
                            app.last_camera_status = "Closed (idle)".into();
                        }
                    }
                    app.main_win.show();
                }
            });
            LRESULT(0)
        }
        WM_APP_SETTINGS_APPLY => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    app.settings_win.read_into(&mut app.cfg);
                    match app.cfg.save_atomic(&app.cfg_path) {
                        Ok(()) => {
                            apply_config_live(app);
                            app.settings_win.set_status("Saved and applied live.");
                        }
                        Err(e) => app.settings_win.set_status(&format!("Save error: {e}")),
                    }
                }
            });
            LRESULT(0)
        }
        WM_APP_SETTINGS_RESET => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    app.cfg = AppConfig::default();
                    let _ = app.cfg.save_atomic(&app.cfg_path);
                    app.settings_win.load_from(&app.cfg);
                    apply_config_live(app);
                    app.settings_win.set_status("Defaults restored.");
                }
            });
            LRESULT(0)
        }
        WM_APP_SETTINGS_DELETE_CAL => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    let n = delete_all_calibrations(&app.cfg_dir).unwrap_or(0);
                    app.profile = None;
                    app.settings_win
                        .set_status(&format!("Deleted {n} calibration profile(s)."));
                    update_dashboard(app, None, mem::current_memory().working_set_mb);
                }
            });
            LRESULT(0)
        }
        WM_TRAY_ICON if (lparam.0 as u32) == WM_RBUTTONUP => {
            APP.with(|cell| {
                if let Some(app) = cell.borrow().as_ref() {
                    show_tray_menu(hwnd, app);
                }
            });
            LRESULT(0)
        }
        WM_COMMAND => {
            let id = wparam.0 & 0xFFFF;
            let mut should_quit = false;
            APP.with(|cell| {
                if let Some(app) = cell.borrow_mut().as_mut() {
                    match id {
                        MENU_SHOW_UI => app.main_win.show(),
                        MENU_START_STOP => {
                            if app.state == AppState::Idle {
                                if app.profile.is_some() {
                                    app.state = AppState::Reading;
                                    SHARED.lock().unwrap().camera_requested = true;
                                } else {
                                    start_calibration(app, false);
                                }
                            } else {
                                app.state = AppState::Idle;
                                app.calib_session = None;
                                app.calib_win.hide();
                                SHARED.lock().unwrap().camera_requested = false;
                            }
                        }
                        MENU_PAUSE_RESUME => match app.state {
                            AppState::Reading | AppState::FaceLost => app.state = AppState::Paused,
                            AppState::Paused => {
                                app.state = AppState::Reading;
                                SHARED.lock().unwrap().hotkey_resume_req = true;
                            }
                            _ => {}
                        },
                        MENU_RECALIBRATE => start_calibration(app, false),
                        MENU_RECENTER => recenter_current_angle(app),
                        MENU_TEST_SCREEN => open_test_screen(app),
                        MENU_TOGGLE_DOT => {
                            app.cfg.eye_icon.show_gaze_dot = !app.cfg.eye_icon.show_gaze_dot;
                            let _ = app.cfg.save_atomic(&app.cfg_path);
                            if !app.cfg.eye_icon.show_gaze_dot {
                                app.gaze_dot.update(None);
                            }
                            app.settings_win.load_from(&app.cfg);
                            update_dashboard(app, None, mem::current_memory().working_set_mb);
                        }
                        MENU_GLASSES_NO => toggle_glasses(app, GlassesMode::WithoutGlasses),
                        MENU_GLASSES_YES => toggle_glasses(app, GlassesMode::WithGlasses),
                        MENU_SETTINGS => app.settings_win.show(),
                        MENU_DEBUG => {
                            SHARED.lock().unwrap().debug_active = true;
                            app.debug_win.show();
                        }
                        MENU_EXIT => should_quit = true,
                        _ => {}
                    }
                }
            });
            if should_quit {
                unsafe { PostQuitMessage(0) };
            }
            LRESULT(0)
        }
        WM_DESTROY => {
            unsafe { PostQuitMessage(0) };
            LRESULT(0)
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}
