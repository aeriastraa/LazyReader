//! Main control dashboard window for Lazy Reader (native Win32, ~1 MB RAM).
//! Palette mirrors the uploaded SVG eye icons:
//! - Deep navy #14213D, amber #FFB000, clean surface #F7F8FA / #FFFFFF, subtle border #D8DDE6.

use lr_config::GlassesMode;
use lr_gaze::{AppState, CalibrationGrade, EyeIconState};
use lr_overlay::IconBitmap;
use lr_vision::DebugSnapshot;
use std::sync::{LazyLock, Mutex};
use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BeginPaint, CreateFontW, CreatePen, CreateSolidBrush,
    DIB_RGB_COLORS, DT_CENTER, DT_LEFT, DT_SINGLELINE, DT_VCENTER, DT_WORDBREAK, DeleteObject,
    DrawTextW, Ellipse, EndPaint, FONT_CHARSET, FONT_CLIP_PRECISION, FONT_OUTPUT_PRECISION,
    FONT_QUALITY, FillRect, GetStockObject, InvalidateRect, NULL_BRUSH, PAINTSTRUCT, PS_SOLID,
    Rectangle, RoundRect, SRCCOPY, SelectObject, SetBkMode, SetTextColor, StretchDIBits,
    TRANSPARENT,
};
use windows::Win32::UI::WindowsAndMessaging::{
    BS_OWNERDRAW, CreateWindowExW, DefWindowProcW, DestroyWindow, GetClientRect, GetSystemMetrics,
    RegisterClassW, SM_CXSCREEN, SM_CYSCREEN, SW_HIDE, SW_SHOW, ShowWindow, WINDOW_STYLE,
    WNDCLASSW, WS_CAPTION, WS_CHILD, WS_MINIMIZEBOX, WS_OVERLAPPED, WS_SYSMENU, WS_TABSTOP,
    WS_VISIBLE,
};

#[repr(C)]
struct DrawItemStruct {
    ctl_type: u32,
    ctl_id: u32,
    item_id: u32,
    item_action: u32,
    item_state: u32,
    hwnd_item: HWND,
    hdc: windows::Win32::Graphics::Gdi::HDC,
    rc_item: RECT,
    item_data: usize,
}
use windows::core::{PCWSTR, w};

// Messages posted from MainWindow to the owner window.
pub const WM_APP_UI_START_STOP: u32 = 0x8000 + 301;
pub const WM_APP_UI_PAUSE: u32 = 0x8000 + 302;
pub const WM_APP_UI_CALIBRATE: u32 = 0x8000 + 303;
pub const WM_APP_UI_DEMO_CALIB: u32 = 0x8000 + 304;
pub const WM_APP_UI_TEST_SCREEN: u32 = 0x8000 + 305;
pub const WM_APP_UI_SETTINGS: u32 = 0x8000 + 306;
pub const WM_APP_UI_DEBUG: u32 = 0x8000 + 307;
pub const WM_APP_UI_TOGGLE_GLASSES: u32 = 0x8000 + 308;
pub const WM_APP_UI_TOGGLE_CAMERA: u32 = 0x8000 + 309;
pub const WM_APP_UI_TOGGLE_DOT: u32 = 0x8000 + 310;
pub const WM_APP_UI_TOGGLE_SCROLL_UP: u32 = 0x8000 + 311;

const ID_BTN_CALIBRATE: i32 = 201;
const ID_BTN_START_STOP: i32 = 202;
const ID_BTN_PAUSE: i32 = 203;
const ID_BTN_TEST: i32 = 204;
const ID_BTN_DEMO_CALIB: i32 = 205;
const ID_BTN_GLASSES: i32 = 206;
const ID_BTN_SETTINGS: i32 = 207;
const ID_BTN_DEBUG: i32 = 208;
const ID_BTN_CAMERA: i32 = 209;
const ID_BTN_DOT: i32 = 210;
const ID_BTN_SCROLL_UP: i32 = 211;

/// Snapshot painted on the MainWindow dashboard.
pub struct DashboardSnapshot {
    pub app_state: AppState,
    pub icon_state: EyeIconState,
    pub icon_bmp: Option<IconBitmap>,
    pub ram_mb: f64,
    pub camera_status: String,
    pub profile_summary: String,
    pub profile_grade: Option<CalibrationGrade>,
    pub glasses_mode: GlassesMode,
    pub quality_label: String,
    pub camera_open: bool,
    pub show_gaze_dot: bool,
    pub allow_scroll_up: bool,
    pub preview_rgb: Vec<u8>,
    pub preview_w: u32,
    pub preview_h: u32,
    pub vision_snap: Option<DebugSnapshot>,
    pub status_banner: String,
}

impl Default for DashboardSnapshot {
    fn default() -> Self {
        Self {
            app_state: AppState::Idle,
            icon_state: EyeIconState::Stop,
            icon_bmp: None,
            ram_mb: 0.0,
            camera_status: "Closed (idle)".into(),
            profile_summary: "Not calibrated yet".into(),
            profile_grade: None,
            glasses_mode: GlassesMode::WithoutGlasses,
            quality_label: "—".into(),
            camera_open: false,
            show_gaze_dot: true,
            allow_scroll_up: true,
            preview_rgb: Vec::new(),
            preview_w: 0,
            preview_h: 0,
            vision_snap: None,
            status_banner: "Click Run 5×5 Calibration or Test Calibration to begin.".into(),
        }
    }
}

pub static DASHBOARD_STATE: LazyLock<Mutex<DashboardSnapshot>> =
    LazyLock::new(|| Mutex::new(DashboardSnapshot::default()));
static DASH_OWNER: LazyLock<Mutex<usize>> = LazyLock::new(|| Mutex::new(0));

// BGR color helper from RGB hex.
const fn rgb(r: u8, g: u8, b: u8) -> COLORREF {
    COLORREF((b as u32) << 16 | (g as u32) << 8 | r as u32)
}

const C_NAVY: COLORREF = rgb(0x14, 0x21, 0x3D);
const C_NAVY_SOFT: COLORREF = rgb(0x1F, 0x30, 0x56);
const C_AMBER: COLORREF = rgb(0xFF, 0xB0, 0x00);
const C_AMBER_HOVER: COLORREF = rgb(0xE8, 0x9E, 0x00);
const C_BG: COLORREF = rgb(0xF5, 0xF7, 0xFA);
const C_CARD: COLORREF = rgb(0xFF, 0xFF, 0xFF);
const C_BORDER: COLORREF = rgb(0xD8, 0xDE, 0xE8);
const C_TEXT: COLORREF = rgb(0x14, 0x21, 0x3D);
const C_MUTED: COLORREF = rgb(0x5A, 0x67, 0x7D);
const C_DARK_CANVAS: COLORREF = rgb(0x12, 0x15, 0x1C);
const C_GREEN: COLORREF = rgb(0x2E, 0x7D, 0x32);
const C_ORANGE: COLORREF = rgb(0xED, 0x6C, 0x02);
const C_RED: COLORREF = rgb(0xC6, 0x28, 0x28);

pub struct MainWindow {
    hwnd: HWND,
    btn_calibrate: HWND,
    btn_start_stop: HWND,
    btn_pause: HWND,
    btn_camera: HWND,
    btn_dot: HWND,
    btn_scroll_up: HWND,
    btn_glasses: HWND,
}

impl MainWindow {
    pub fn create(hinst: HINSTANCE, owner: HWND) -> Result<Self, String> {
        *DASH_OWNER.lock().unwrap() = owner.0 as usize;
        unsafe {
            let class = w!("LazyReaderMainWnd");
            let wc = WNDCLASSW {
                lpfnWndProc: Some(main_wndproc),
                hInstance: hinst,
                lpszClassName: class,
                ..Default::default()
            };
            let _ = RegisterClassW(&wc);

            let win_w = 820;
            let win_h = 540;
            let sx = GetSystemMetrics(SM_CXSCREEN);
            let sy = GetSystemMetrics(SM_CYSCREEN);
            let x = ((sx - win_w) / 2).max(40);
            let y = ((sy - win_h) / 2).max(40);

            let hwnd = CreateWindowExW(
                Default::default(),
                class,
                w!("Lazy Reader"),
                WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX,
                x,
                y,
                win_w,
                win_h,
                None,
                None,
                Some(hinst),
                None,
            )
            .map_err(|e| format!("main window: {e}"))?;

            let mk_btn = |id: i32, text: &str, bx: i32, by: i32, bw: i32, bh: i32| {
                let wt = to_wide(text);
                CreateWindowExW(
                    Default::default(),
                    w!("BUTTON"),
                    PCWSTR(wt.as_ptr()),
                    WS_CHILD | WS_VISIBLE | WS_TABSTOP | WINDOW_STYLE(BS_OWNERDRAW as u32),
                    bx,
                    by,
                    bw,
                    bh,
                    Some(hwnd),
                    Some(windows::Win32::UI::WindowsAndMessaging::HMENU(id as *mut _)),
                    Some(hinst),
                    None,
                )
            };

            let rx = 508;
            let bw = 264;
            let btn_calibrate =
                mk_btn(ID_BTN_CALIBRATE, "Run 5×5 Calibration", rx, 106, bw, 40).unwrap();
            let btn_start_stop =
                mk_btn(ID_BTN_START_STOP, "Start Reading", rx, 152, bw, 36).unwrap();
            let btn_pause = mk_btn(ID_BTN_PAUSE, "Pause (Ctrl+Alt+L)", rx, 194, bw, 32).unwrap();
            let btn_camera = mk_btn(ID_BTN_CAMERA, "Open Camera Preview", rx, 232, bw, 32).unwrap();
            let _ = mk_btn(ID_BTN_TEST, "Test Calibration Bands", rx, 270, bw, 32).unwrap();
            let btn_dot = mk_btn(ID_BTN_DOT, "Live Dot: ON", rx, 308, 127, 32).unwrap();
            let btn_scroll_up =
                mk_btn(ID_BTN_SCROLL_UP, "Scroll Up: ON", rx + 137, 308, 127, 32).unwrap();
            let _ = mk_btn(
                ID_BTN_DEMO_CALIB,
                "Demo 5×5 (Mouse, No Camera)",
                rx,
                346,
                bw,
                30,
            )
            .unwrap();
            let btn_glasses =
                mk_btn(ID_BTN_GLASSES, "Profile: Without glasses", rx, 382, bw, 30).unwrap();
            let _ = mk_btn(ID_BTN_SETTINGS, "Settings", rx, 418, 127, 34).unwrap();
            let _ = mk_btn(ID_BTN_DEBUG, "Debug View", rx + 137, 418, 127, 34).unwrap();

            Ok(Self {
                hwnd,
                btn_calibrate,
                btn_start_stop,
                btn_pause,
                btn_camera,
                btn_dot,
                btn_scroll_up,
                btn_glasses,
            })
        }
    }

    pub fn show(&self) {
        unsafe {
            let _ = ShowWindow(self.hwnd, SW_SHOW);
            let _ = InvalidateRect(Some(self.hwnd), None, false);
        }
    }

    pub fn refresh(&self) {
        let (start_txt, pause_txt, cam_txt, dot_txt, up_txt, glasses_txt) = {
            let s = DASHBOARD_STATE.lock().unwrap();
            let st = if s.app_state == AppState::Idle {
                "Start Reading"
            } else {
                "Stop Reading"
            };
            let pt = if s.app_state == AppState::Paused {
                "Resume (Ctrl+Alt+L)"
            } else {
                "Pause (Ctrl+Alt+L)"
            };
            let ct = if s.camera_open {
                "Close Camera Preview"
            } else {
                "Open Camera Preview"
            };
            let dt = if s.show_gaze_dot {
                "Live Dot: ON"
            } else {
                "Live Dot: OFF"
            };
            let ut = if s.allow_scroll_up {
                "Scroll Up: ON"
            } else {
                "Scroll Up: OFF"
            };
            let gt = match s.glasses_mode {
                GlassesMode::WithoutGlasses => "Profile: Without glasses",
                GlassesMode::WithGlasses => "Profile: With glasses",
            };
            (st, pt, ct, dt, ut, gt)
        };
        unsafe {
            let _ = windows::Win32::UI::WindowsAndMessaging::SetWindowTextW(
                self.btn_start_stop,
                PCWSTR(to_wide(start_txt).as_ptr()),
            );
            let _ = windows::Win32::UI::WindowsAndMessaging::SetWindowTextW(
                self.btn_pause,
                PCWSTR(to_wide(pause_txt).as_ptr()),
            );
            let _ = windows::Win32::UI::WindowsAndMessaging::SetWindowTextW(
                self.btn_camera,
                PCWSTR(to_wide(cam_txt).as_ptr()),
            );
            let _ = windows::Win32::UI::WindowsAndMessaging::SetWindowTextW(
                self.btn_dot,
                PCWSTR(to_wide(dot_txt).as_ptr()),
            );
            let _ = windows::Win32::UI::WindowsAndMessaging::SetWindowTextW(
                self.btn_scroll_up,
                PCWSTR(to_wide(up_txt).as_ptr()),
            );
            let _ = windows::Win32::UI::WindowsAndMessaging::SetWindowTextW(
                self.btn_glasses,
                PCWSTR(to_wide(glasses_txt).as_ptr()),
            );
            for b in [
                self.btn_calibrate,
                self.btn_start_stop,
                self.btn_pause,
                self.btn_camera,
                self.btn_dot,
                self.btn_scroll_up,
                self.btn_glasses,
            ] {
                let _ = InvalidateRect(Some(b), None, false);
            }
            let _ = InvalidateRect(Some(self.hwnd), None, false);
        }
    }
}

impl Drop for MainWindow {
    fn drop(&mut self) {
        unsafe {
            let _ = DestroyWindow(self.hwnd);
        }
    }
}

unsafe extern "system" fn main_wndproc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    const WM_PAINT: u32 = 0x000F;
    const WM_COMMAND: u32 = 0x0111;
    const WM_DRAWITEM: u32 = 0x002B;
    const WM_CLOSE: u32 = 0x0010;
    const WM_ERASEBKGND: u32 = 0x0014;

    match msg {
        WM_ERASEBKGND => LRESULT(1),
        WM_CLOSE => unsafe {
            // Closing dashboard exits cleanly when idle? Hide to tray if Reading, otherwise quit.
            let app_state = DASHBOARD_STATE.lock().unwrap().app_state;
            if app_state == AppState::Idle {
                let owner = HWND(*DASH_OWNER.lock().unwrap() as *mut _);
                if !owner.0.is_null() {
                    let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(
                        Some(owner),
                        windows::Win32::UI::WindowsAndMessaging::WM_DESTROY,
                        WPARAM(0),
                        LPARAM(0),
                    );
                }
            } else {
                let _ = ShowWindow(hwnd, SW_HIDE);
            }
            LRESULT(0)
        },
        WM_COMMAND => {
            let id = (wparam.0 & 0xFFFF) as i32;
            let mapped = match id {
                ID_BTN_CALIBRATE => Some(WM_APP_UI_CALIBRATE),
                ID_BTN_START_STOP => Some(WM_APP_UI_START_STOP),
                ID_BTN_PAUSE => Some(WM_APP_UI_PAUSE),
                ID_BTN_TEST => Some(WM_APP_UI_TEST_SCREEN),
                ID_BTN_DEMO_CALIB => Some(WM_APP_UI_DEMO_CALIB),
                ID_BTN_CAMERA => Some(WM_APP_UI_TOGGLE_CAMERA),
                ID_BTN_DOT => Some(WM_APP_UI_TOGGLE_DOT),
                ID_BTN_SCROLL_UP => Some(WM_APP_UI_TOGGLE_SCROLL_UP),
                ID_BTN_GLASSES => Some(WM_APP_UI_TOGGLE_GLASSES),
                ID_BTN_SETTINGS => Some(WM_APP_UI_SETTINGS),
                ID_BTN_DEBUG => Some(WM_APP_UI_DEBUG),
                _ => None,
            };
            if let Some(m) = mapped {
                let owner = HWND(*DASH_OWNER.lock().unwrap() as *mut _);
                if !owner.0.is_null() {
                    unsafe {
                        let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(
                            Some(owner),
                            m,
                            WPARAM(0),
                            LPARAM(0),
                        );
                    }
                }
            }
            LRESULT(0)
        }
        WM_DRAWITEM => unsafe {
            let dis = &*(lparam.0 as *const DrawItemStruct);
            paint_button(dis);
            LRESULT(1)
        },
        WM_PAINT => unsafe {
            let mut ps = PAINTSTRUCT::default();
            let hdc = BeginPaint(hwnd, &mut ps);
            paint_dashboard(hwnd, hdc);
            let _ = EndPaint(hwnd, &ps);
            LRESULT(0)
        },
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

unsafe fn paint_button(dis: &DrawItemStruct) {
    unsafe {
        let id = dis.ctl_id as i32;
        let selected = (dis.item_state & 1) != 0;
        let (dot_on, up_on) = {
            let s = DASHBOARD_STATE.lock().unwrap();
            (s.show_gaze_dot, s.allow_scroll_up)
        };
        let (bg_col, border_col, fg_col, weight) = match id {
            ID_BTN_CALIBRATE => (
                if selected { C_AMBER_HOVER } else { C_AMBER },
                C_AMBER_HOVER,
                C_NAVY,
                700,
            ),
            ID_BTN_START_STOP => (
                if selected { C_NAVY_SOFT } else { C_NAVY },
                C_NAVY,
                rgb(255, 255, 255),
                600,
            ),
            ID_BTN_DOT if dot_on => (rgb(0xFF, 0xF3, 0xCD), C_AMBER_HOVER, C_NAVY, 600),
            ID_BTN_SCROLL_UP if up_on => (rgb(0xE8, 0xF5, 0xE9), C_GREEN, C_GREEN, 600),
            ID_BTN_TEST => (
                if selected {
                    rgb(0xE8, 0xEE, 0xF7)
                } else {
                    rgb(0xEE, 0xF2, 0xF8)
                },
                rgb(0xB8, 0xC4, 0xD6),
                C_NAVY,
                600,
            ),
            _ => (
                if selected {
                    rgb(0xEB, 0xEF, 0xF5)
                } else {
                    C_CARD
                },
                C_BORDER,
                C_TEXT,
                500,
            ),
        };

        let rc = dis.rc_item;
        let back_br = CreateSolidBrush(C_CARD);
        FillRect(dis.hdc, &rc, back_br);
        let _ = DeleteObject(back_br.into());

        let br = CreateSolidBrush(bg_col);
        let pen = CreatePen(PS_SOLID, 1, border_col);
        let old_br = SelectObject(dis.hdc, br.into());
        let old_pen = SelectObject(dis.hdc, pen.into());
        let _ = RoundRect(dis.hdc, rc.left, rc.top, rc.right, rc.bottom, 8, 8);
        SelectObject(dis.hdc, old_br);
        SelectObject(dis.hdc, old_pen);
        let _ = DeleteObject(br.into());
        let _ = DeleteObject(pen.into());

        let mut buf = [0u16; 128];
        let len = windows::Win32::UI::WindowsAndMessaging::GetWindowTextW(dis.hwnd_item, &mut buf)
            as usize;
        let font = make_font(15, weight);
        let old_f = SelectObject(dis.hdc, font.into());
        let _ = SetBkMode(dis.hdc, TRANSPARENT);
        let _ = SetTextColor(dis.hdc, fg_col);
        let mut tr = rc;
        let _ = DrawTextW(
            dis.hdc,
            &mut buf[..len],
            &mut tr,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
        SelectObject(dis.hdc, old_f);
        let _ = DeleteObject(font.into());
    }
}

unsafe fn paint_dashboard(hwnd: HWND, hdc: windows::Win32::Graphics::Gdi::HDC) {
    unsafe {
        let mut rc = RECT::default();
        let _ = GetClientRect(hwnd, &mut rc);
        let bg = CreateSolidBrush(C_BG);
        FillRect(hdc, &rc, bg);
        let _ = DeleteObject(bg.into());

        let snap = DASHBOARD_STATE.lock().unwrap();

        // Header bar (deep navy).
        let hdr = RECT {
            left: 0,
            top: 0,
            right: rc.right,
            bottom: 72,
        };
        let hdr_br = CreateSolidBrush(C_NAVY);
        FillRect(hdc, &hdr, hdr_br);
        let _ = DeleteObject(hdr_br.into());

        // Header eye icon bitmap composited over deep navy (no black square corners).
        if let Some(ref bmp) = snap.icon_bmp {
            let nb = ((C_NAVY.0 >> 16) & 0xFF) as f32;
            let ng = ((C_NAVY.0 >> 8) & 0xFF) as f32;
            let nr = (C_NAVY.0 & 0xFF) as f32;
            let mut comp = Vec::with_capacity(bmp.bgra.len());
            for p in bmp.bgra.as_chunks::<4>().0 {
                let inv_a = 1.0 - (p[3] as f32 / 255.0);
                comp.push((p[0] as f32 + nb * inv_a).round().clamp(0.0, 255.0) as u8);
                comp.push((p[1] as f32 + ng * inv_a).round().clamp(0.0, 255.0) as u8);
                comp.push((p[2] as f32 + nr * inv_a).round().clamp(0.0, 255.0) as u8);
                comp.push(255);
            }
            let bi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: bmp.size as i32,
                    biHeight: -(bmp.size as i32),
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let _ = StretchDIBits(
                hdc,
                22,
                16,
                40,
                40,
                0,
                0,
                bmp.size as i32,
                bmp.size as i32,
                Some(comp.as_ptr().cast()),
                &bi,
                DIB_RGB_COLORS,
                SRCCOPY,
            );
        }

        let _ = SetBkMode(hdc, TRANSPARENT);
        let f_title = make_font(22, 700);
        let old_f = SelectObject(hdc, f_title.into());
        let _ = SetTextColor(hdc, rgb(255, 255, 255));
        let mut tr_t = RECT {
            left: 74,
            top: 13,
            right: 380,
            bottom: 42,
        };
        let _ = DrawTextW(
            hdc,
            &mut to_wide("Lazy Reader"),
            &mut tr_t,
            DT_LEFT | DT_SINGLELINE | DT_VCENTER,
        );
        SelectObject(hdc, old_f);
        let _ = DeleteObject(f_title.into());

        let f_sub = make_font(12, 400);
        let old_f = SelectObject(hdc, f_sub.into());
        let _ = SetTextColor(hdc, rgb(0xC5, 0xCE, 0xE0));
        let mut tr_s = RECT {
            left: 74,
            top: 40,
            right: 420,
            bottom: 58,
        };
        let _ = DrawTextW(
            hdc,
            &mut to_wide("Local eye-tracking scroll control  •  No images saved"),
            &mut tr_s,
            DT_LEFT | DT_SINGLELINE | DT_VCENTER,
        );
        SelectObject(hdc, old_f);
        let _ = DeleteObject(f_sub.into());

        // Right-aligned state pill + live RAM readout.
        let (pill_txt, pill_col) = match snap.app_state {
            AppState::Idle => ("IDLE", rgb(0x64, 0x74, 0x8B)),
            AppState::Calibrating => ("CALIBRATING", C_AMBER),
            AppState::Reading => ("READING", C_GREEN),
            AppState::Paused => ("PAUSED", C_ORANGE),
            AppState::FaceLost => ("FACE LOST", C_RED),
        };
        let pill_br = CreateSolidBrush(pill_col);
        let pill_pen = CreatePen(PS_SOLID, 1, pill_col);
        let old_br = SelectObject(hdc, pill_br.into());
        let old_p = SelectObject(hdc, pill_pen.into());
        let _ = RoundRect(hdc, rc.right - 148, 16, rc.right - 22, 40, 12, 12);
        SelectObject(hdc, old_br);
        SelectObject(hdc, old_p);
        let _ = DeleteObject(pill_br.into());
        let _ = DeleteObject(pill_pen.into());

        let f_pill = make_font(11, 700);
        let old_f = SelectObject(hdc, f_pill.into());
        let _ = SetTextColor(
            hdc,
            if snap.app_state == AppState::Calibrating {
                C_NAVY
            } else {
                rgb(255, 255, 255)
            },
        );
        let mut tr_p = RECT {
            left: rc.right - 148,
            top: 16,
            right: rc.right - 22,
            bottom: 40,
        };
        let _ = DrawTextW(
            hdc,
            &mut to_wide(pill_txt),
            &mut tr_p,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
        SelectObject(hdc, old_f);
        let _ = DeleteObject(f_pill.into());

        let ram_txt = format!("RAM: {:.1} MB / 100 MB", snap.ram_mb);
        let f_ram = make_font(12, 600);
        let old_f = SelectObject(hdc, f_ram.into());
        let _ = SetTextColor(
            hdc,
            if snap.ram_mb < 100.0 {
                rgb(0xA5, 0xD6, 0xA7)
            } else {
                rgb(0xEF, 0x9A, 0x9A)
            },
        );
        let mut tr_r = RECT {
            left: rc.right - 200,
            top: 43,
            right: rc.right - 22,
            bottom: 62,
        };
        let _ = DrawTextW(
            hdc,
            &mut to_wide(&ram_txt),
            &mut tr_r,
            DT_CENTER | DT_SINGLELINE | DT_VCENTER,
        );
        SelectObject(hdc, old_f);
        let _ = DeleteObject(f_ram.into());

        // Left card (Camera Preview + Metrics).
        draw_card(hdc, 20, 92, 456, 466);
        let prev_rc = RECT {
            left: 36,
            top: 112,
            right: 440,
            bottom: 356,
        };
        let prev_bg = CreateSolidBrush(C_DARK_CANVAS);
        FillRect(hdc, &prev_rc, prev_bg);
        let _ = DeleteObject(prev_bg.into());

        if snap.preview_w > 0
            && snap.preview_h > 0
            && snap.preview_rgb.len() >= (snap.preview_w * snap.preview_h * 3) as usize
        {
            let mut bgra = Vec::with_capacity((snap.preview_w * snap.preview_h * 4) as usize);
            for px in snap.preview_rgb.as_chunks::<3>().0 {
                bgra.push(px[2]);
                bgra.push(px[1]);
                bgra.push(px[0]);
                bgra.push(255);
            }
            let bi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: snap.preview_w as i32,
                    biHeight: -(snap.preview_h as i32),
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let _ = StretchDIBits(
                hdc,
                prev_rc.left,
                prev_rc.top,
                prev_rc.right - prev_rc.left,
                prev_rc.bottom - prev_rc.top,
                0,
                0,
                snap.preview_w as i32,
                snap.preview_h as i32,
                Some(bgra.as_ptr().cast()),
                &bi,
                DIB_RGB_COLORS,
                SRCCOPY,
            );
            if let Some(ref vs) = snap.vision_snap {
                let pw = (prev_rc.right - prev_rc.left) as f32;
                let ph = (prev_rc.bottom - prev_rc.top) as f32;
                let old_b = SelectObject(hdc, GetStockObject(NULL_BRUSH));
                if let Some(lb) = vs.locked_box {
                    let pen = CreatePen(PS_SOLID, 2, rgb(0x4C, 0xAF, 0x50));
                    let old_p = SelectObject(hdc, pen.into());
                    let _ = Rectangle(
                        hdc,
                        prev_rc.left + (lb.x * pw) as i32,
                        prev_rc.top + (lb.y * ph) as i32,
                        prev_rc.left + ((lb.x + lb.w) * pw) as i32,
                        prev_rc.top + ((lb.y + lb.h) * ph) as i32,
                    );
                    SelectObject(hdc, old_p);
                    let _ = DeleteObject(pen.into());
                }
                let ebr = CreateSolidBrush(C_AMBER);
                SelectObject(hdc, ebr.into());
                let sx = pw / snap.preview_w.max(1) as f32;
                let sy = ph / snap.preview_h.max(1) as f32;
                for &(ex, ey) in &vs.eye_points {
                    let px = prev_rc.left + (ex * sx) as i32;
                    let py = prev_rc.top + (ey * sy) as i32;
                    let _ = Ellipse(hdc, px - 2, py - 2, px + 2, py + 2);
                }
                SelectObject(hdc, old_b);
                let _ = DeleteObject(ebr.into());
            }
        } else {
            let f_msg = make_font(14, 500);
            let old_f = SelectObject(hdc, f_msg.into());
            let _ = SetTextColor(hdc, rgb(0xB8, 0xC2, 0xD4));
            let mut mrc = RECT {
                left: prev_rc.left + 20,
                top: prev_rc.top + 80,
                right: prev_rc.right - 20,
                bottom: prev_rc.bottom - 20,
            };
            let _ = DrawTextW(
                hdc,
                &mut to_wide(&snap.camera_status),
                &mut mrc,
                DT_CENTER | DT_WORDBREAK,
            );
            SelectObject(hdc, old_f);
            let _ = DeleteObject(f_msg.into());
        }

        // Status rows below preview.
        let rows = [
            ("Camera", snap.camera_status.as_str(), C_TEXT),
            (
                "Calibration",
                snap.profile_summary.as_str(),
                match snap.profile_grade {
                    Some(CalibrationGrade::Good) => C_GREEN,
                    Some(CalibrationGrade::Usable) => C_ORANGE,
                    Some(CalibrationGrade::Failed) => C_RED,
                    None => C_MUTED,
                },
            ),
            ("Eye / Quality", snap.quality_label.as_str(), C_TEXT),
        ];
        for (i, (label, val, col)) in rows.iter().enumerate() {
            let y = 370 + i as i32 * 28;
            let f_l = make_font(13, 600);
            let old_f = SelectObject(hdc, f_l.into());
            let _ = SetTextColor(hdc, C_MUTED);
            let mut lrc = RECT {
                left: 36,
                top: y,
                right: 140,
                bottom: y + 22,
            };
            let _ = DrawTextW(
                hdc,
                &mut to_wide(label),
                &mut lrc,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE,
            );
            SelectObject(hdc, old_f);
            let _ = DeleteObject(f_l.into());

            let f_v = make_font(13, 600);
            let old_f = SelectObject(hdc, f_v.into());
            let _ = SetTextColor(hdc, *col);
            let mut vrc = RECT {
                left: 144,
                top: y,
                right: 440,
                bottom: y + 22,
            };
            let _ = DrawTextW(
                hdc,
                &mut to_wide(val),
                &mut vrc,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE,
            );
            SelectObject(hdc, old_f);
            let _ = DeleteObject(f_v.into());
        }

        // Right controls card container.
        draw_card(hdc, 492, 92, 788, 466);

        // Bottom banner.
        let f_ban = make_font(13, 500);
        let old_f = SelectObject(hdc, f_ban.into());
        let _ = SetTextColor(hdc, C_MUTED);
        let mut brc = RECT {
            left: 22,
            top: 472,
            right: rc.right - 22,
            bottom: 496,
        };
        let _ = DrawTextW(
            hdc,
            &mut to_wide(&snap.status_banner),
            &mut brc,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE,
        );
        SelectObject(hdc, old_f);
        let _ = DeleteObject(f_ban.into());
    }
}

unsafe fn draw_card(hdc: windows::Win32::Graphics::Gdi::HDC, x0: i32, y0: i32, x1: i32, y1: i32) {
    unsafe {
        let br = CreateSolidBrush(C_CARD);
        let pen = CreatePen(PS_SOLID, 1, C_BORDER);
        let old_b = SelectObject(hdc, br.into());
        let old_p = SelectObject(hdc, pen.into());
        let _ = RoundRect(hdc, x0, y0, x1, y1, 10, 10);
        SelectObject(hdc, old_b);
        SelectObject(hdc, old_p);
        let _ = DeleteObject(br.into());
        let _ = DeleteObject(pen.into());
    }
}

unsafe fn make_font(height: i32, weight: i32) -> windows::Win32::Graphics::Gdi::HFONT {
    unsafe {
        CreateFontW(
            -height,
            0,
            0,
            0,
            weight,
            0,
            0,
            0,
            FONT_CHARSET(0),
            FONT_OUTPUT_PRECISION(0),
            FONT_CLIP_PRECISION(0),
            FONT_QUALITY(5), // CLEARTYPE_QUALITY
            0,
            w!("Segoe UI"),
        )
    }
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}
