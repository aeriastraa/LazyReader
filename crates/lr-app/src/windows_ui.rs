//! Native Win32 windows for Calibration (5x5 + demo + result + test bands),
//! Settings (section 9 live controls), and Developer Debug View (in-memory only).

use lr_config::{AppConfig, Corner, GlassesMode};
use lr_gaze::{CalibPhase, CalibView, CalibrationGrade, EyeIconState, grid_points_5x5};
use lr_vision::DebugSnapshot;
use std::sync::{LazyLock, Mutex};
use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BeginPaint, CreateFontW, CreatePen, CreateSolidBrush,
    DIB_RGB_COLORS, DT_CENTER, DT_SINGLELINE, DT_VCENTER, DT_WORDBREAK, DeleteObject, DrawTextW,
    Ellipse, EndPaint, FONT_CHARSET, FONT_CLIP_PRECISION, FONT_OUTPUT_PRECISION, FONT_QUALITY,
    FillRect, GetStockObject, InvalidateRect, NULL_BRUSH, PAINTSTRUCT, PS_SOLID, Rectangle,
    RoundRect, SRCCOPY, SelectObject, SetBkMode, SetTextColor, StretchDIBits, TRANSPARENT,
};
use windows::Win32::UI::WindowsAndMessaging::{
    BM_GETCHECK, BM_SETCHECK, BS_AUTOCHECKBOX, CB_ADDSTRING, CB_GETCURSEL, CB_SETCURSEL,
    CBS_DROPDOWNLIST, CreateWindowExW, DefWindowProcW, DestroyWindow, ES_AUTOHSCROLL,
    GetClientRect, GetSystemMetrics, GetWindowTextW, HWND_TOPMOST, RegisterClassW, SM_CXSCREEN,
    SM_CYSCREEN, SW_HIDE, SW_SHOW, SendMessageW, SetWindowPos, SetWindowTextW, ShowWindow,
    WINDOW_STYLE, WNDCLASSW, WS_BORDER, WS_CAPTION, WS_CHILD, WS_EX_TOPMOST, WS_OVERLAPPED,
    WS_POPUP, WS_SYSMENU, WS_TABSTOP, WS_VISIBLE,
};
use windows::core::{PCWSTR, w};

#[derive(Default)]
pub struct CalibRenderState {
    pub view: Option<CalibView>,
    pub demo_mode: bool,
    pub test_mode: bool,
    pub test_demo_mouse: bool,
    pub test_gaze_x: f32,
    pub test_gaze_y: f32,
    pub top_zone: f32,
    pub bottom_zone: f32,
    pub setup_message: String,
    pub test_feedback: String,
    pub result_summary: Option<(CalibrationGrade, f32, f32, bool)>, // (grade, err_x, err_y, is_demo)
    pub mouse_norm: (f32, f32),
    pub screen_w: u32,
    pub screen_h: u32,
}

#[derive(Default)]
pub struct DebugRenderState {
    pub rgb: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub snapshot: Option<DebugSnapshot>,
    pub ram_mb: f64,
    pub icon_state: Option<EyeIconState>,
    pub status: String,
}

pub static CALIB_STATE: LazyLock<Mutex<CalibRenderState>> =
    LazyLock::new(|| Mutex::new(CalibRenderState::default()));
pub static DEBUG_STATE: LazyLock<Mutex<DebugRenderState>> =
    LazyLock::new(|| Mutex::new(DebugRenderState::default()));

pub const WM_APP_CALIB_ESC: u32 = 0x8000 + 201;
pub const WM_APP_SETTINGS_APPLY: u32 = 0x8000 + 202;
pub const WM_APP_SETTINGS_RESET: u32 = 0x8000 + 203;
pub const WM_APP_SETTINGS_DELETE_CAL: u32 = 0x8000 + 204;
pub const WM_APP_CALIB_OPEN_TEST: u32 = 0x8000 + 205;
pub const WM_APP_CALIB_RESTART_DOT: u32 = 0x8000 + 206;
pub const WM_APP_TEST_TEACH: u32 = 0x8000 + 207;

// Control IDs for calibration window.
const ID_CAL_CLOSE: i32 = 301;
const ID_CAL_TEST: i32 = 302;

// Control IDs for settings window.
const ID_CHK_FLOATING: i32 = 101;
const ID_CHK_MIRROR: i32 = 102;
const ID_CMB_CORNER: i32 = 103;
const ID_EDT_SIZE: i32 = 104;
const ID_EDT_OPACITY: i32 = 105;
const ID_EDT_SPEED: i32 = 106;
const ID_CMB_GLASSES: i32 = 107;
const ID_BTN_APPLY: i32 = 108;
const ID_BTN_RESET: i32 = 109;
const ID_BTN_DELETE_CAL: i32 = 110;
const ID_LBL_STATUS: i32 = 111;
const ID_CHK_GAZE_DOT: i32 = 112;
const ID_CHK_SCROLL_UP: i32 = 113;

static OWNER_HWND: LazyLock<Mutex<usize>> = LazyLock::new(|| Mutex::new(0));

pub fn set_owner(hwnd: HWND) {
    *OWNER_HWND.lock().unwrap() = hwnd.0 as usize;
}

fn get_owner() -> HWND {
    HWND(*OWNER_HWND.lock().unwrap() as *mut _)
}

/// Full-screen calibration / result / test-band overlay window.
pub struct CalibWindow {
    hwnd: HWND,
    btn_test: HWND,
}

impl CalibWindow {
    pub fn create(hinst: HINSTANCE) -> Result<Self, String> {
        unsafe {
            let class = w!("LazyReaderCalibWnd");
            let wc = WNDCLASSW {
                lpfnWndProc: Some(calib_wndproc),
                hInstance: hinst,
                lpszClassName: class,
                ..Default::default()
            };
            let _ = RegisterClassW(&wc);
            let w_px = GetSystemMetrics(SM_CXSCREEN);
            let h_px = GetSystemMetrics(SM_CYSCREEN);
            let hwnd = CreateWindowExW(
                WS_EX_TOPMOST,
                class,
                w!("Lazy Reader Calibration"),
                WS_POPUP,
                0,
                0,
                w_px,
                h_px,
                None,
                None,
                Some(hinst),
                None,
            )
            .map_err(|e| format!("calib window: {e}"))?;

            let _ = CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Close (Esc)"),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                w_px - 140,
                18,
                120,
                34,
                Some(hwnd),
                Some(windows::Win32::UI::WindowsAndMessaging::HMENU(
                    ID_CAL_CLOSE as *mut _,
                )),
                Some(hinst),
                None,
            );
            let btn_test = CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Open Test Screen"),
                WS_CHILD | WS_TABSTOP,
                w_px / 2 - 90,
                h_px / 2 + 95,
                180,
                40,
                Some(hwnd),
                Some(windows::Win32::UI::WindowsAndMessaging::HMENU(
                    ID_CAL_TEST as *mut _,
                )),
                Some(hinst),
                None,
            )
            .unwrap();

            Ok(Self { hwnd, btn_test })
        }
    }

    pub fn show(&self) {
        unsafe {
            let w_px = GetSystemMetrics(SM_CXSCREEN);
            let h_px = GetSystemMetrics(SM_CYSCREEN);
            let _ = SetWindowPos(
                self.hwnd,
                Some(HWND_TOPMOST),
                0,
                0,
                w_px,
                h_px,
                Default::default(),
            );
            let _ = ShowWindow(self.hwnd, SW_SHOW);
            let _ = InvalidateRect(Some(self.hwnd), None, true);
        }
    }

    pub fn hide(&self) {
        unsafe {
            let _ = ShowWindow(self.btn_test, SW_HIDE);
            let _ = ShowWindow(self.hwnd, SW_HIDE);
        }
    }

    pub fn redraw(&self) {
        let show_test_btn = CALIB_STATE.lock().unwrap().result_summary.is_some();
        unsafe {
            let _ = ShowWindow(self.btn_test, if show_test_btn { SW_SHOW } else { SW_HIDE });
            let _ = InvalidateRect(Some(self.hwnd), None, false);
        }
    }
}

impl Drop for CalibWindow {
    fn drop(&mut self) {
        unsafe {
            let _ = DestroyWindow(self.hwnd);
        }
    }
}

unsafe extern "system" fn calib_wndproc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    const WM_PAINT: u32 = 0x000F;
    const WM_KEYDOWN: u32 = 0x0100;
    const WM_LBUTTONDOWN: u32 = 0x0201;
    const WM_MOUSEMOVE: u32 = 0x0200;
    const WM_COMMAND: u32 = 0x0111;
    const WM_ERASEBKGND: u32 = 0x0014;
    const VK_ESCAPE: usize = 0x1B;
    const VK_SPACE: usize = 0x20;

    match msg {
        WM_ERASEBKGND => LRESULT(1),
        WM_MOUSEMOVE => {
            let mx = (lparam.0 & 0xFFFF) as i16 as f32;
            let my = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
            let mut rc = RECT::default();
            unsafe {
                let _ = GetClientRect(hwnd, &mut rc);
            }
            let w = (rc.right - rc.left).max(1) as f32;
            let h = (rc.bottom - rc.top).max(1) as f32;
            let nx = (mx / w).clamp(0.0, 1.0);
            let ny = (my / h).clamp(0.0, 1.0);
            let mut st = CALIB_STATE.lock().unwrap();
            st.mouse_norm = (nx, ny);
            if st.test_mode && st.test_demo_mouse {
                st.test_gaze_x = nx;
                st.test_gaze_y = ny;
                drop(st);
                unsafe {
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
            }
            LRESULT(0)
        }
        WM_COMMAND => {
            let id = (wparam.0 & 0xFFFF) as i32;
            let owner = get_owner();
            if !owner.0.is_null() {
                let out_msg = match id {
                    ID_CAL_CLOSE => Some(WM_APP_CALIB_ESC),
                    ID_CAL_TEST => Some(WM_APP_CALIB_OPEN_TEST),
                    _ => None,
                };
                if let Some(m) = out_msg {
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
        WM_LBUTTONDOWN => {
            let owner = get_owner();
            let (in_active_calib, in_live_test) = {
                let st = CALIB_STATE.lock().unwrap();
                (
                    !st.test_mode && st.result_summary.is_none(),
                    st.test_mode && !st.test_demo_mouse,
                )
            };
            if !owner.0.is_null() {
                if in_active_calib {
                    unsafe {
                        let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(
                            Some(owner),
                            WM_APP_CALIB_RESTART_DOT,
                            WPARAM(0),
                            LPARAM(0),
                        );
                    }
                } else if in_live_test {
                    let mx = (lparam.0 & 0xFFFF) as i16 as f32;
                    let my = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
                    let mut rc = RECT::default();
                    unsafe {
                        let _ = GetClientRect(hwnd, &mut rc);
                    }
                    let w = (rc.right - rc.left).max(1) as f32;
                    let h = (rc.bottom - rc.top).max(1) as f32;
                    let nx = ((mx / w).clamp(0.0, 1.0) * 10_000.0).round() as usize;
                    let ny = ((my / h).clamp(0.0, 1.0) * 10_000.0).round() as isize;
                    unsafe {
                        let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(
                            Some(owner),
                            WM_APP_TEST_TEACH,
                            WPARAM(nx),
                            LPARAM(ny),
                        );
                    }
                }
            }
            LRESULT(0)
        }
        WM_KEYDOWN if wparam.0 == VK_SPACE => {
            let owner = get_owner();
            let in_active_calib = {
                let st = CALIB_STATE.lock().unwrap();
                !st.test_mode && st.result_summary.is_none()
            };
            if in_active_calib && !owner.0.is_null() {
                unsafe {
                    let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(
                        Some(owner),
                        WM_APP_CALIB_RESTART_DOT,
                        WPARAM(0),
                        LPARAM(0),
                    );
                }
            }
            LRESULT(0)
        }
        WM_KEYDOWN if wparam.0 == VK_ESCAPE => {
            unsafe {
                let owner = get_owner();
                if !owner.0.is_null() {
                    let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(
                        Some(owner),
                        WM_APP_CALIB_ESC,
                        WPARAM(0),
                        LPARAM(0),
                    );
                }
            }
            LRESULT(0)
        }
        WM_PAINT => unsafe {
            let mut ps = PAINTSTRUCT::default();
            let hdc = BeginPaint(hwnd, &mut ps);
            paint_calib(hwnd, hdc);
            let _ = EndPaint(hwnd, &ps);
            LRESULT(0)
        },
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

unsafe fn paint_calib(hwnd: HWND, hdc: windows::Win32::Graphics::Gdi::HDC) {
    unsafe {
        let mut rc = RECT::default();
        let _ = GetClientRect(hwnd, &mut rc);
        let bg = CreateSolidBrush(COLORREF(0x001C_1512)); // #12151C
        FillRect(hdc, &rc, bg);
        let _ = DeleteObject(bg.into());

        let _ = SetBkMode(hdc, TRANSPARENT);
        let _ = SetTextColor(hdc, COLORREF(0x00F4_F2EE));

        let state = CALIB_STATE.lock().unwrap();
        let width = (rc.right - rc.left) as f32;
        let height = (rc.bottom - rc.top) as f32;

        if state.test_mode {
            let top_y = (state.top_zone.clamp(0.10, 0.40) * height) as i32;
            let bot_y = (state.bottom_zone.clamp(0.60, 0.90) * height) as i32;
            let gy = state.test_gaze_y.clamp(0.0, 1.0);
            let gx = state.test_gaze_x.clamp(0.0, 1.0);

            let active_band = if gy <= state.top_zone {
                0
            } else if gy >= state.bottom_zone {
                2
            } else {
                1
            };

            let bands = [
                (
                    0,
                    top_y,
                    "TOP ZONE — Scroll Up / Reread",
                    COLORREF(0x0024_341E),
                ),
                (
                    top_y,
                    bot_y,
                    "MIDDLE ZONE — Reading (No Scroll)",
                    COLORREF(0x002E_281D),
                ),
                (
                    bot_y,
                    rc.bottom,
                    "BOTTOM ZONE — Scroll Down",
                    COLORREF(0x001E_2C3E),
                ),
            ];
            for (i, (y0, y1, title, hi_col)) in bands.iter().enumerate() {
                let brc = RECT {
                    left: 0,
                    top: *y0,
                    right: rc.right,
                    bottom: *y1,
                };
                if i == active_band {
                    let b = CreateSolidBrush(*hi_col);
                    FillRect(hdc, &brc, b);
                    let _ = DeleteObject(b.into());
                }
                let line_pen = CreatePen(PS_SOLID, 1, COLORREF(0x0046_3C34));
                let op = SelectObject(hdc, line_pen.into());
                let _ = Rectangle(hdc, 0, *y0, rc.right, *y1);
                SelectObject(hdc, op);
                let _ = DeleteObject(line_pen.into());

                let f = ui_font(20, if i == active_band { 700 } else { 400 });
                let of = SelectObject(hdc, f.into());
                let _ = SetTextColor(
                    hdc,
                    if i == active_band {
                        COLORREF(0x0000_B0FF)
                    } else {
                        COLORREF(0x00A0_A8B6)
                    },
                );
                let mut tr = brc;
                let _ = DrawTextW(
                    hdc,
                    &mut to_wide(title),
                    &mut tr,
                    DT_CENTER | DT_VCENTER | DT_SINGLELINE,
                );
                SelectObject(hdc, of);
                let _ = DeleteObject(f.into());
            }

            // Draw live gaze indicator circle.
            let px = (gx * width) as i32;
            let py = (gy * height) as i32;
            let br = CreateSolidBrush(COLORREF(0x0000_B0FF));
            let pen = CreatePen(PS_SOLID, 3, COLORREF(0x00FF_FFFF));
            let ob = SelectObject(hdc, br.into());
            let op = SelectObject(hdc, pen.into());
            let _ = Ellipse(hdc, px - 14, py - 14, px + 14, py + 14);
            SelectObject(hdc, ob);
            SelectObject(hdc, op);
            let _ = DeleteObject(br.into());
            let _ = DeleteObject(pen.into());

            let src_label = if state.test_demo_mouse {
                "TEST BANDS  [DEMO — move mouse to simulate gaze]  •  Press Esc or Close to exit"
                    .to_string()
            } else if !state.test_feedback.is_empty() {
                state.test_feedback.clone()
            } else {
                "TEST BANDS  [LIVE]  •  Look at any spot & CLICK to teach the model  •  Esc to exit"
                    .to_string()
            };
            let f_top = ui_font(16, 600);
            let of = SelectObject(hdc, f_top.into());
            let _ = SetTextColor(hdc, COLORREF(0x00FF_FFFF));
            let mut hrc = RECT {
                left: 24,
                top: 18,
                right: rc.right - 160,
                bottom: 52,
            };
            let _ = DrawTextW(
                hdc,
                &mut to_wide(&src_label),
                &mut hrc,
                DT_CENTER | DT_VCENTER | DT_SINGLELINE,
            );
            SelectObject(hdc, of);
            let _ = DeleteObject(f_top.into());
            return;
        }

        // Result screen after calibration completes!
        if let Some((grade, err_x, err_y, is_demo)) = state.result_summary {
            let (badge, col, note) = match grade {
                CalibrationGrade::Good => (
                    "CALIBRATION PASSED — GOOD",
                    COLORREF(0x0050_AF4C),
                    "All scrolling zones enabled (scroll down and scroll up / reread).",
                ),
                CalibrationGrade::Usable => (
                    "CALIBRATION SAVED — USABLE",
                    COLORREF(0x0002_6CED),
                    "Vertical error exceeded Good threshold. Scroll-up (reread) disabled.",
                ),
                CalibrationGrade::Failed => (
                    "CALIBRATION FAILED",
                    COLORREF(0x0028_28C6),
                    "Check lighting, glare, and camera distance, then retry.",
                ),
            };
            let card_rc = RECT {
                left: (width as i32) / 2 - 260,
                top: (height as i32) / 2 - 140,
                right: (width as i32) / 2 + 260,
                bottom: (height as i32) / 2 + 160,
            };
            let cb = CreateSolidBrush(COLORREF(0x0026_1F1B));
            let cp = CreatePen(PS_SOLID, 2, col);
            let ob = SelectObject(hdc, cb.into());
            let op = SelectObject(hdc, cp.into());
            let _ = RoundRect(
                hdc,
                card_rc.left,
                card_rc.top,
                card_rc.right,
                card_rc.bottom,
                16,
                16,
            );
            SelectObject(hdc, ob);
            SelectObject(hdc, op);
            let _ = DeleteObject(cb.into());
            let _ = DeleteObject(cp.into());

            let f1 = ui_font(22, 700);
            let of = SelectObject(hdc, f1.into());
            let _ = SetTextColor(hdc, col);
            let mut r1 = RECT {
                left: card_rc.left + 20,
                top: card_rc.top + 30,
                right: card_rc.right - 20,
                bottom: card_rc.top + 70,
            };
            let _ = DrawTextW(
                hdc,
                &mut to_wide(badge),
                &mut r1,
                DT_CENTER | DT_SINGLELINE | DT_VCENTER,
            );
            SelectObject(hdc, of);
            let _ = DeleteObject(f1.into());

            let px_x = err_x * state.screen_w.max(1) as f32;
            let px_y = err_y * state.screen_h.max(1) as f32;
            let metrics = format!(
                "Median error:  {:.1}% vertical (±{:.0} px)   •   {:.1}% horizontal (±{:.0} px){}",
                err_y * 100.0,
                px_y,
                err_x * 100.0,
                px_x,
                if is_demo {
                    "\n[DEMO MODE — profile NOT saved over real webcam calibration]"
                } else {
                    ""
                }
            );
            let f2 = ui_font(15, 500);
            let of = SelectObject(hdc, f2.into());
            let _ = SetTextColor(hdc, COLORREF(0x00F4_F2EE));
            let mut r2 = RECT {
                left: card_rc.left + 24,
                top: card_rc.top + 86,
                right: card_rc.right - 24,
                bottom: card_rc.top + 148,
            };
            let _ = DrawTextW(
                hdc,
                &mut to_wide(&metrics),
                &mut r2,
                DT_CENTER | DT_WORDBREAK,
            );

            let mut r3 = RECT {
                left: card_rc.left + 24,
                top: card_rc.top + 154,
                right: card_rc.right - 24,
                bottom: card_rc.top + 210,
            };
            let _ = SetTextColor(hdc, COLORREF(0x00B8_C2D4));
            let _ = DrawTextW(hdc, &mut to_wide(note), &mut r3, DT_CENTER | DT_WORDBREAK);
            SelectObject(hdc, of);
            let _ = DeleteObject(f2.into());
            return;
        }

        // Active 5x5 Calibration view.
        if let Some(ref view) = state.view {
            // Subtle background guide showing the 25 grid zones.
            if view.phase == CalibPhase::Grid {
                let gbr = CreateSolidBrush(COLORREF(0x0033_2B26));
                let old_br = SelectObject(hdc, gbr.into());
                for (gx, gy) in grid_points_5x5() {
                    let px = (gx * width) as i32;
                    let py = (gy * height) as i32;
                    let _ = Ellipse(hdc, px - 5, py - 5, px + 5, py + 5);
                }
                SelectObject(hdc, old_br);
                let _ = DeleteObject(gbr.into());
            }

            if let Some((dx, dy)) = view.dot {
                let cx = (dx * width) as i32;
                let cy = (dy * height) as i32;
                let r_outer = 26;
                let r_in = (6.0 + 16.0 * view.fill.clamp(0.0, 1.0)) as i32;
                let ring_col = if view.fill > 0.0 || state.demo_mode {
                    COLORREF(0x0000_B0FF)
                } else {
                    COLORREF(0x0060_6880)
                };
                let ring_pen = CreatePen(PS_SOLID, 4, ring_col);
                let old_pen = SelectObject(hdc, ring_pen.into());
                let old_br = SelectObject(hdc, GetStockObject(NULL_BRUSH));
                let _ = Ellipse(hdc, cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer);

                let dot_br = CreateSolidBrush(COLORREF(0x0000_B0FF));
                SelectObject(hdc, dot_br.into());
                let _ = Ellipse(hdc, cx - r_in, cy - r_in, cx + r_in, cy + r_in);
                SelectObject(hdc, old_br);
                SelectObject(hdc, old_pen);
                let _ = DeleteObject(dot_br.into());
                let _ = DeleteObject(ring_pen.into());

                let pct = format!("{:.0}%", view.fill.clamp(0.0, 1.0) * 100.0);
                let fp = ui_font(12, 700);
                let ofp = SelectObject(hdc, fp.into());
                let _ = SetTextColor(hdc, COLORREF(0x00B8_C2D4));
                let mut prc = RECT {
                    left: cx - 32,
                    top: cy + r_outer + 4,
                    right: cx + 32,
                    bottom: cy + r_outer + 22,
                };
                let _ = DrawTextW(
                    hdc,
                    &mut to_wide(&pct),
                    &mut prc,
                    DT_CENTER | DT_SINGLELINE | DT_VCENTER,
                );
                SelectObject(hdc, ofp);
                let _ = DeleteObject(fp.into());
                let _ = SetTextColor(hdc, COLORREF(0x00F4_F2EE));
            }

            let phase_name = match view.phase {
                CalibPhase::Grid => "5×5 Grid",
                CalibPhase::Rest => "Eye Rest",
                CalibPhase::Precision => "Precision",
                CalibPhase::HeadRound => "Head Round",
                CalibPhase::Verify => "Verify",
                CalibPhase::Repair => "Repair",
                CalibPhase::RepairVerify => "Re-verify",
                CalibPhase::Done => "Complete",
                CalibPhase::Aborted => "Stopped",
            };
            let demo_tag = if state.demo_mode {
                " [DEMO — move mouse onto each glowing dot]"
            } else {
                ""
            };
            let status = format!(
                "{phase_name} ({}/{}){demo_tag}\n{}\nSpace/Click to restart dot  •  {}",
                view.step_index, view.step_total, view.message, state.setup_message
            );
            let f = ui_font(19, 600);
            let of = SelectObject(hdc, f.into());
            let mut tr = RECT {
                left: 80,
                top: (height * 0.78) as i32,
                right: rc.right - 80,
                bottom: rc.bottom - 20,
            };
            let _ = DrawTextW(
                hdc,
                &mut to_wide(&status),
                &mut tr,
                DT_CENTER | DT_WORDBREAK,
            );
            SelectObject(hdc, of);
            let _ = DeleteObject(f.into());
        } else {
            let f = ui_font(20, 600);
            let of = SelectObject(hdc, f.into());
            let mut tr = rc;
            let _ = DrawTextW(
                hdc,
                &mut to_wide(&state.setup_message),
                &mut tr,
                DT_CENTER | DT_VCENTER | DT_WORDBREAK,
            );
            SelectObject(hdc, of);
            let _ = DeleteObject(f.into());
        }
    }
}

/// Developer-only debug window displaying camera frame + boxes + landmarks + FPS + RAM MB.
pub struct DebugWindow {
    hwnd: HWND,
}

impl DebugWindow {
    pub fn create(hinst: HINSTANCE) -> Result<Self, String> {
        unsafe {
            let class = w!("LazyReaderDebugWnd");
            let wc = WNDCLASSW {
                lpfnWndProc: Some(debug_wndproc),
                hInstance: hinst,
                lpszClassName: class,
                ..Default::default()
            };
            let _ = RegisterClassW(&wc);
            let hwnd = CreateWindowExW(
                Default::default(),
                class,
                w!("Lazy Reader — Debug View (in-memory only)"),
                WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU,
                100,
                100,
                680,
                560,
                None,
                None,
                Some(hinst),
                None,
            )
            .map_err(|e| format!("debug window: {e}"))?;
            Ok(Self { hwnd })
        }
    }

    pub fn show(&self) {
        unsafe {
            let _ = ShowWindow(self.hwnd, SW_SHOW);
        }
    }

    pub fn redraw(&self) {
        unsafe {
            let _ = InvalidateRect(Some(self.hwnd), None, false);
        }
    }
}

impl Drop for DebugWindow {
    fn drop(&mut self) {
        unsafe {
            let _ = DestroyWindow(self.hwnd);
        }
    }
}

unsafe extern "system" fn debug_wndproc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    const WM_PAINT: u32 = 0x000F;
    const WM_CLOSE: u32 = 0x0010;

    match msg {
        WM_CLOSE => unsafe {
            let _ = ShowWindow(hwnd, SW_HIDE);
            LRESULT(0)
        },
        WM_PAINT => unsafe {
            let mut ps = PAINTSTRUCT::default();
            let hdc = BeginPaint(hwnd, &mut ps);
            let mut rc = RECT::default();
            let _ = GetClientRect(hwnd, &mut rc);
            let bg = CreateSolidBrush(COLORREF(0x0018_1614));
            FillRect(hdc, &rc, bg);
            let _ = DeleteObject(bg.into());

            let dbg = DEBUG_STATE.lock().unwrap();
            let view_w = (rc.right - 20).max(1);
            let view_h = (rc.bottom - 60).max(1);

            if dbg.width > 0
                && dbg.height > 0
                && dbg.rgb.len() >= (dbg.width * dbg.height * 3) as usize
            {
                let mut bgra = Vec::with_capacity((dbg.width * dbg.height * 4) as usize);
                for px in dbg.rgb.as_chunks::<3>().0 {
                    bgra.push(px[2]);
                    bgra.push(px[1]);
                    bgra.push(px[0]);
                    bgra.push(255);
                }
                let bi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: dbg.width as i32,
                        biHeight: -(dbg.height as i32),
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB.0,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let _ = StretchDIBits(
                    hdc,
                    10,
                    10,
                    view_w,
                    view_h,
                    0,
                    0,
                    dbg.width as i32,
                    dbg.height as i32,
                    Some(bgra.as_ptr().cast()),
                    &bi,
                    DIB_RGB_COLORS,
                    SRCCOPY,
                );

                if let Some(ref snap) = dbg.snapshot {
                    let old_br = SelectObject(hdc, GetStockObject(NULL_BRUSH));
                    let other_pen = CreatePen(PS_SOLID, 2, COLORREF(0x0080_8080));
                    let old_pen = SelectObject(hdc, other_pen.into());
                    for f in &snap.faces {
                        let x0 = 10 + (f.x * view_w as f32) as i32;
                        let y0 = 10 + (f.y * view_h as f32) as i32;
                        let x1 = 10 + ((f.x + f.w) * view_w as f32) as i32;
                        let y1 = 10 + ((f.y + f.h) * view_h as f32) as i32;
                        let _ = Rectangle(hdc, x0, y0, x1, y1);
                    }
                    if let Some(lb) = snap.locked_box {
                        let lock_pen = CreatePen(PS_SOLID, 3, COLORREF(0x0040_D040));
                        SelectObject(hdc, lock_pen.into());
                        let x0 = 10 + (lb.x * view_w as f32) as i32;
                        let y0 = 10 + (lb.y * view_h as f32) as i32;
                        let x1 = 10 + ((lb.x + lb.w) * view_w as f32) as i32;
                        let y1 = 10 + ((lb.y + lb.h) * view_h as f32) as i32;
                        let _ = Rectangle(hdc, x0, y0, x1, y1);
                        let _ = DeleteObject(lock_pen.into());
                    }
                    let eye_br = CreateSolidBrush(COLORREF(0x0000_B0FF));
                    SelectObject(hdc, eye_br.into());
                    let sx = view_w as f32 / dbg.width.max(1) as f32;
                    let sy = view_h as f32 / dbg.height.max(1) as f32;
                    for &(ex, ey) in &snap.eye_points {
                        let px = 10 + (ex * sx) as i32;
                        let py = 10 + (ey * sy) as i32;
                        let _ = Ellipse(hdc, px - 3, py - 3, px + 3, py + 3);
                    }
                    SelectObject(hdc, old_pen);
                    SelectObject(hdc, old_br);
                    let _ = DeleteObject(other_pen.into());
                    let _ = DeleteObject(eye_br.into());
                }
            }

            let info = if let Some(ref snap) = dbg.snapshot {
                format!(
                    "RAM: {:.1} MB | FPS: {:.1} | {}",
                    dbg.ram_mb, snap.fps, snap.diagnostics
                )
            } else {
                format!("RAM: {:.1} MB | {}", dbg.ram_mb, dbg.status)
            };
            let f = ui_font(13, 500);
            let of = SelectObject(hdc, f.into());
            let _ = SetBkMode(hdc, TRANSPARENT);
            let _ = SetTextColor(hdc, COLORREF(0x00EE_EEEE));
            let mut tr = RECT {
                left: 10,
                top: rc.bottom - 42,
                right: rc.right - 10,
                bottom: rc.bottom - 8,
            };
            let _ = DrawTextW(
                hdc,
                &mut to_wide(&info),
                &mut tr,
                DT_SINGLELINE | DT_VCENTER,
            );
            SelectObject(hdc, of);
            let _ = DeleteObject(f.into());
            let _ = EndPaint(hwnd, &ps);
            LRESULT(0)
        },
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

/// Native Win32 settings window (~1 MB RAM, crisp Segoe UI typography).
pub struct SettingsWindow {
    hwnd: HWND,
    chk_floating: HWND,
    chk_mirror: HWND,
    chk_gaze_dot: HWND,
    chk_scroll_up: HWND,
    cmb_corner: HWND,
    edt_size: HWND,
    edt_opacity: HWND,
    edt_speed: HWND,
    cmb_glasses: HWND,
    lbl_status: HWND,
}

impl SettingsWindow {
    pub fn create(hinst: HINSTANCE, cfg: &AppConfig) -> Result<Self, String> {
        const WM_SETFONT: u32 = 0x0030;
        unsafe {
            let class = w!("LazyReaderSettingsWnd");
            let wc = WNDCLASSW {
                lpfnWndProc: Some(settings_wndproc),
                hInstance: hinst,
                lpszClassName: class,
                ..Default::default()
            };
            let _ = RegisterClassW(&wc);
            let hwnd = CreateWindowExW(
                Default::default(),
                class,
                w!("Lazy Reader — Settings"),
                WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU,
                160,
                160,
                410,
                438,
                None,
                None,
                Some(hinst),
                None,
            )
            .map_err(|e| format!("settings window: {e}"))?;

            let font = ui_font(14, 400);
            let apply_font = |h: HWND| {
                let _ = SendMessageW(
                    h,
                    WM_SETFONT,
                    Some(WPARAM(font.0 as usize)),
                    Some(LPARAM(1)),
                );
            };

            let mk_lbl = |text: &str, y: i32| {
                let wt = to_wide(text);
                if let Ok(h) = CreateWindowExW(
                    Default::default(),
                    w!("STATIC"),
                    PCWSTR(wt.as_ptr()),
                    WS_CHILD | WS_VISIBLE,
                    22,
                    y,
                    175,
                    22,
                    Some(hwnd),
                    None,
                    Some(hinst),
                    None,
                ) {
                    apply_font(h);
                }
            };
            let mk_edt = |id: i32, y: i32, val: &str| {
                let wv = to_wide(val);
                let h = CreateWindowExW(
                    Default::default(),
                    w!("EDIT"),
                    PCWSTR(wv.as_ptr()),
                    WS_CHILD
                        | WS_VISIBLE
                        | WS_BORDER
                        | WS_TABSTOP
                        | WINDOW_STYLE(ES_AUTOHSCROLL as u32),
                    206,
                    y - 2,
                    164,
                    24,
                    Some(hwnd),
                    Some(windows::Win32::UI::WindowsAndMessaging::HMENU(id as *mut _)),
                    Some(hinst),
                    None,
                )
                .unwrap();
                apply_font(h);
                h
            };

            let chk_floating = CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Show floating eye icon"),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | WINDOW_STYLE(BS_AUTOCHECKBOX as u32),
                22,
                18,
                220,
                24,
                Some(hwnd),
                Some(windows::Win32::UI::WindowsAndMessaging::HMENU(
                    ID_CHK_FLOATING as *mut _,
                )),
                Some(hinst),
                None,
            )
            .unwrap();
            apply_font(chk_floating);

            let chk_mirror = CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Mirror left / right"),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | WINDOW_STYLE(BS_AUTOCHECKBOX as u32),
                22,
                46,
                220,
                24,
                Some(hwnd),
                Some(windows::Win32::UI::WindowsAndMessaging::HMENU(
                    ID_CHK_MIRROR as *mut _,
                )),
                Some(hinst),
                None,
            )
            .unwrap();
            apply_font(chk_mirror);

            let chk_gaze_dot = CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Show live gaze dot on screen"),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | WINDOW_STYLE(BS_AUTOCHECKBOX as u32),
                22,
                74,
                260,
                24,
                Some(hwnd),
                Some(windows::Win32::UI::WindowsAndMessaging::HMENU(
                    ID_CHK_GAZE_DOT as *mut _,
                )),
                Some(hinst),
                None,
            )
            .unwrap();
            apply_font(chk_gaze_dot);

            let chk_scroll_up = CreateWindowExW(
                Default::default(),
                w!("BUTTON"),
                w!("Allow scroll up (reread top zone)"),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | WINDOW_STYLE(BS_AUTOCHECKBOX as u32),
                22,
                102,
                280,
                24,
                Some(hwnd),
                Some(windows::Win32::UI::WindowsAndMessaging::HMENU(
                    ID_CHK_SCROLL_UP as *mut _,
                )),
                Some(hinst),
                None,
            )
            .unwrap();
            apply_font(chk_scroll_up);

            mk_lbl("Icon corner:", 140);
            let cmb_corner = CreateWindowExW(
                Default::default(),
                w!("COMBOBOX"),
                PCWSTR::null(),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | WINDOW_STYLE(CBS_DROPDOWNLIST as u32),
                206,
                136,
                164,
                140,
                Some(hwnd),
                Some(windows::Win32::UI::WindowsAndMessaging::HMENU(
                    ID_CMB_CORNER as *mut _,
                )),
                Some(hinst),
                None,
            )
            .unwrap();
            apply_font(cmb_corner);
            for label in ["Top Left", "Top Right", "Bottom Left", "Bottom Right"] {
                let lw = to_wide(label);
                let _ = SendMessageW(
                    cmb_corner,
                    CB_ADDSTRING,
                    Some(WPARAM(0)),
                    Some(LPARAM(lw.as_ptr() as isize)),
                );
            }

            mk_lbl("Icon size px (24..128):", 174);
            let edt_size = mk_edt(ID_EDT_SIZE, 174, &cfg.eye_icon.size_px.to_string());
            mk_lbl("Opacity (0.10..1.00):", 208);
            let edt_opacity = mk_edt(ID_EDT_OPACITY, 208, &format!("{:.2}", cfg.eye_icon.opacity));
            mk_lbl("Scroll speed:", 242);
            let edt_speed = mk_edt(
                ID_EDT_SPEED,
                242,
                &format!("{:.0}", cfg.scroll.scroll_speed),
            );

            mk_lbl("Glasses profile:", 276);
            let cmb_glasses = CreateWindowExW(
                Default::default(),
                w!("COMBOBOX"),
                PCWSTR::null(),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | WINDOW_STYLE(CBS_DROPDOWNLIST as u32),
                206,
                272,
                164,
                100,
                Some(hwnd),
                Some(windows::Win32::UI::WindowsAndMessaging::HMENU(
                    ID_CMB_GLASSES as *mut _,
                )),
                Some(hinst),
                None,
            )
            .unwrap();
            apply_font(cmb_glasses);
            for label in ["Without glasses", "With glasses"] {
                let lw = to_wide(label);
                let _ = SendMessageW(
                    cmb_glasses,
                    CB_ADDSTRING,
                    Some(WPARAM(0)),
                    Some(LPARAM(lw.as_ptr() as isize)),
                );
            }

            for (id, label, x, w_) in [
                (ID_BTN_APPLY, "Apply & Save", 22, 108),
                (ID_BTN_RESET, "Reset defaults", 138, 108),
                (ID_BTN_DELETE_CAL, "Delete calibration", 254, 118),
            ] {
                let lw = to_wide(label);
                if let Ok(b) = CreateWindowExW(
                    Default::default(),
                    w!("BUTTON"),
                    PCWSTR(lw.as_ptr()),
                    WS_CHILD | WS_VISIBLE | WS_TABSTOP,
                    x,
                    316,
                    w_,
                    32,
                    Some(hwnd),
                    Some(windows::Win32::UI::WindowsAndMessaging::HMENU(id as *mut _)),
                    Some(hinst),
                    None,
                ) {
                    apply_font(b);
                }
            }

            let lbl_status = CreateWindowExW(
                Default::default(),
                w!("STATIC"),
                w!("Ready."),
                WS_CHILD | WS_VISIBLE,
                22,
                360,
                350,
                28,
                Some(hwnd),
                Some(windows::Win32::UI::WindowsAndMessaging::HMENU(
                    ID_LBL_STATUS as *mut _,
                )),
                Some(hinst),
                None,
            )
            .unwrap();
            apply_font(lbl_status);

            let this = Self {
                hwnd,
                chk_floating,
                chk_mirror,
                chk_gaze_dot,
                chk_scroll_up,
                cmb_corner,
                edt_size,
                edt_opacity,
                edt_speed,
                cmb_glasses,
                lbl_status,
            };
            this.load_from(cfg);
            Ok(this)
        }
    }

    pub fn load_from(&self, cfg: &AppConfig) {
        unsafe {
            let _ = SendMessageW(
                self.chk_floating,
                BM_SETCHECK,
                Some(WPARAM(usize::from(cfg.eye_icon.floating))),
                Some(LPARAM(0)),
            );
            let _ = SendMessageW(
                self.chk_mirror,
                BM_SETCHECK,
                Some(WPARAM(usize::from(cfg.eye_icon.mirror))),
                Some(LPARAM(0)),
            );
            let _ = SendMessageW(
                self.chk_gaze_dot,
                BM_SETCHECK,
                Some(WPARAM(usize::from(cfg.eye_icon.show_gaze_dot))),
                Some(LPARAM(0)),
            );
            let _ = SendMessageW(
                self.chk_scroll_up,
                BM_SETCHECK,
                Some(WPARAM(usize::from(cfg.scroll.allow_scroll_up))),
                Some(LPARAM(0)),
            );
            let c_idx = match cfg.eye_icon.corner {
                Corner::TopLeft => 0,
                Corner::TopRight => 1,
                Corner::BottomLeft => 2,
                Corner::BottomRight => 3,
            };
            let _ = SendMessageW(
                self.cmb_corner,
                CB_SETCURSEL,
                Some(WPARAM(c_idx)),
                Some(LPARAM(0)),
            );
            let g_idx = match cfg.scroll.glasses_mode {
                GlassesMode::WithoutGlasses => 0,
                GlassesMode::WithGlasses => 1,
            };
            let _ = SendMessageW(
                self.cmb_glasses,
                CB_SETCURSEL,
                Some(WPARAM(g_idx)),
                Some(LPARAM(0)),
            );
            let _ = SetWindowTextW(
                self.edt_size,
                PCWSTR(to_wide(&cfg.eye_icon.size_px.to_string()).as_ptr()),
            );
            let _ = SetWindowTextW(
                self.edt_opacity,
                PCWSTR(to_wide(&format!("{:.2}", cfg.eye_icon.opacity)).as_ptr()),
            );
            let _ = SetWindowTextW(
                self.edt_speed,
                PCWSTR(to_wide(&format!("{:.0}", cfg.scroll.scroll_speed)).as_ptr()),
            );
        }
    }

    pub fn read_into(&self, cfg: &mut AppConfig) {
        unsafe {
            cfg.eye_icon.floating = SendMessageW(
                self.chk_floating,
                BM_GETCHECK,
                Some(WPARAM(0)),
                Some(LPARAM(0)),
            )
            .0 != 0;
            cfg.eye_icon.mirror = SendMessageW(
                self.chk_mirror,
                BM_GETCHECK,
                Some(WPARAM(0)),
                Some(LPARAM(0)),
            )
            .0 != 0;
            cfg.eye_icon.show_gaze_dot = SendMessageW(
                self.chk_gaze_dot,
                BM_GETCHECK,
                Some(WPARAM(0)),
                Some(LPARAM(0)),
            )
            .0 != 0;
            cfg.scroll.allow_scroll_up = SendMessageW(
                self.chk_scroll_up,
                BM_GETCHECK,
                Some(WPARAM(0)),
                Some(LPARAM(0)),
            )
            .0 != 0;
            let ci = SendMessageW(
                self.cmb_corner,
                CB_GETCURSEL,
                Some(WPARAM(0)),
                Some(LPARAM(0)),
            )
            .0;
            cfg.eye_icon.corner = match ci {
                0 => Corner::TopLeft,
                1 => Corner::TopRight,
                2 => Corner::BottomLeft,
                _ => Corner::BottomRight,
            };
            let gi = SendMessageW(
                self.cmb_glasses,
                CB_GETCURSEL,
                Some(WPARAM(0)),
                Some(LPARAM(0)),
            )
            .0;
            cfg.scroll.glasses_mode = if gi == 1 {
                GlassesMode::WithGlasses
            } else {
                GlassesMode::WithoutGlasses
            };
            if let Ok(v) = get_text(self.edt_size).trim().parse::<u32>() {
                cfg.eye_icon.size_px = v;
            }
            if let Ok(v) = get_text(self.edt_opacity).trim().parse::<f32>() {
                cfg.eye_icon.opacity = v;
            }
            if let Ok(v) = get_text(self.edt_speed).trim().parse::<f32>() {
                cfg.scroll.scroll_speed = v;
            }
            let _ = cfg.sanitize();
        }
    }

    pub fn set_status(&self, msg: &str) {
        unsafe {
            let wmsg = to_wide(msg);
            let _ = SetWindowTextW(self.lbl_status, PCWSTR(wmsg.as_ptr()));
        }
    }

    pub fn show(&self) {
        unsafe {
            let _ = ShowWindow(self.hwnd, SW_SHOW);
        }
    }
}

impl Drop for SettingsWindow {
    fn drop(&mut self) {
        unsafe {
            let _ = DestroyWindow(self.hwnd);
        }
    }
}

unsafe extern "system" fn settings_wndproc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    const WM_COMMAND: u32 = 0x0111;
    const WM_CLOSE: u32 = 0x0010;
    match msg {
        WM_CLOSE => unsafe {
            let _ = ShowWindow(hwnd, SW_HIDE);
            LRESULT(0)
        },
        WM_COMMAND => {
            let id = (wparam.0 & 0xFFFF) as i32;
            let owner = get_owner();
            let app_msg = match id {
                ID_BTN_APPLY => Some(WM_APP_SETTINGS_APPLY),
                ID_BTN_RESET => Some(WM_APP_SETTINGS_RESET),
                ID_BTN_DELETE_CAL => Some(WM_APP_SETTINGS_DELETE_CAL),
                _ => None,
            };
            if let Some(m) = app_msg
                && !owner.0.is_null()
            {
                unsafe {
                    let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(
                        Some(owner),
                        m,
                        WPARAM(0),
                        LPARAM(0),
                    );
                }
            }
            LRESULT(0)
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

unsafe fn ui_font(height: i32, weight: i32) -> windows::Win32::Graphics::Gdi::HFONT {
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
            FONT_QUALITY(5),
            0,
            w!("Segoe UI"),
        )
    }
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn get_text(hwnd: HWND) -> String {
    let mut buf = [0u16; 128];
    let len = unsafe { GetWindowTextW(hwnd, &mut buf) } as usize;
    String::from_utf16_lossy(&buf[..len])
}
