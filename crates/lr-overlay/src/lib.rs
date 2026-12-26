//! Click-through floating eye icon window and Windows system tray icon.
//! Window flags match section 7 exactly:
//! `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE`.

pub mod svg;

use lr_config::{Corner, EyeIconConfig};
use lr_gaze::EyeIconState;
pub use svg::{IconAtlas, IconBitmap, render_svg_icon};

#[cfg(windows)]
pub mod win {
    use super::{Corner, EyeIconConfig, EyeIconState, IconAtlas, IconBitmap};
    use std::path::Path;
    use std::ptr;
    use windows::Win32::Foundation::{
        COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, POINT, SIZE, WPARAM,
    };
    use windows::Win32::Graphics::Gdi::{
        AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION,
        CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC,
        ReleaseDC, SelectObject,
    };
    use windows::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows::Win32::UI::Shell::{
        NIF_ICON, NIF_MESSAGE, NIF_TIP, NIM_ADD, NIM_DELETE, NIM_MODIFY, NOTIFYICONDATAW,
        Shell_NotifyIconW,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateIconIndirect, CreateWindowExW, DefWindowProcW, DestroyIcon, DestroyWindow, HICON,
        HWND_TOPMOST, ICONINFO, RegisterClassW, SPI_GETWORKAREA, SW_HIDE, SW_SHOWNOACTIVATE,
        SWP_NOACTIVATE, SWP_NOSIZE, SetWindowPos, ShowWindow, SystemParametersInfoW, ULW_ALPHA,
        UpdateLayeredWindow, WNDCLASSW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW,
        WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
    };
    use windows::core::{PCWSTR, w};

    pub const WM_TRAY_ICON: u32 = 0x8000 + 101;
    const TRAY_UID: u32 = 1;

    /// Click-through, non-activating topmost eye icon overlay + tray icon manager.
    pub struct EyeOverlay {
        hwnd: HWND,
        tray_owner: HWND,
        atlas: IconAtlas,
        cfg: EyeIconConfig,
        current_state: EyeIconState,
        tray_icon: Option<HICON>,
        visible: bool,
    }

    impl EyeOverlay {
        pub fn new(
            tray_owner: HWND,
            cfg: EyeIconConfig,
            icons_dir: Option<&Path>,
        ) -> Result<Self, String> {
            unsafe {
                let hinst: HINSTANCE = GetModuleHandleW(None)
                    .map_err(|e| format!("GetModuleHandleW: {e}"))?
                    .into();
                let class_name = w!("LazyReaderEyeOverlay");
                let wc = WNDCLASSW {
                    lpfnWndProc: Some(overlay_wndproc),
                    hInstance: hinst,
                    lpszClassName: class_name,
                    ..Default::default()
                };
                let _ = RegisterClassW(&wc);

                let ex_style = WS_EX_LAYERED
                    | WS_EX_TRANSPARENT
                    | WS_EX_TOPMOST
                    | WS_EX_TOOLWINDOW
                    | WS_EX_NOACTIVATE;

                let hwnd = CreateWindowExW(
                    ex_style,
                    class_name,
                    w!("LazyReaderEye"),
                    WS_POPUP,
                    0,
                    0,
                    cfg.size_px as i32,
                    cfg.size_px as i32,
                    None,
                    None,
                    Some(hinst),
                    None,
                )
                .map_err(|e| format!("CreateWindowExW overlay: {e}"))?;

                let atlas = IconAtlas::load(cfg.size_px, icons_dir);
                let mut this = Self {
                    hwnd,
                    tray_owner,
                    atlas,
                    cfg,
                    current_state: EyeIconState::Stop,
                    tray_icon: None,
                    visible: false,
                };
                this.install_tray_icon();
                this.set_state(Some(EyeIconState::Stop));
                Ok(this)
            }
        }

        pub fn apply_config(&mut self, cfg: EyeIconConfig, icons_dir: Option<&Path>) {
            let size_changed = cfg.size_px != self.cfg.size_px;
            self.cfg = cfg;
            if size_changed {
                self.atlas = IconAtlas::load(self.cfg.size_px, icons_dir);
            }
            if self.visible || self.cfg.floating {
                self.render_floating(self.current_state);
            }
        }

        /// Update both tray icon and floating window. `None` hides the floating window (OVL-05).
        pub fn set_state(&mut self, state: Option<EyeIconState>) {
            match state {
                None => {
                    self.visible = false;
                    unsafe {
                        let _ = ShowWindow(self.hwnd, SW_HIDE);
                    }
                }
                Some(s) => {
                    self.current_state = s;
                    self.update_tray_icon(s);
                    if self.cfg.floating {
                        self.visible = true;
                        self.render_floating(s);
                        unsafe {
                            let _ = ShowWindow(self.hwnd, SW_SHOWNOACTIVATE);
                        }
                    } else {
                        self.visible = false;
                        unsafe {
                            let _ = ShowWindow(self.hwnd, SW_HIDE);
                        }
                    }
                }
            }
        }

        fn corner_position(&self, size: i32) -> (i32, i32) {
            let mut work = windows::Win32::Foundation::RECT::default();
            unsafe {
                let _ = SystemParametersInfoW(
                    SPI_GETWORKAREA,
                    0,
                    Some((&mut work as *mut windows::Win32::Foundation::RECT).cast()),
                    Default::default(),
                );
            }
            let margin = 16;
            match self.cfg.corner {
                Corner::TopLeft => (work.left + margin, work.top + margin),
                Corner::TopRight => (work.right - size - margin, work.top + margin),
                Corner::BottomLeft => (work.left + margin, work.bottom - size - margin),
                Corner::BottomRight => (work.right - size - margin, work.bottom - size - margin),
            }
        }

        fn render_floating(&self, state: EyeIconState) {
            let bmp = self.atlas.get(state);
            let sz = bmp.size as i32;
            let (px, py) = self.corner_position(sz);
            let alpha = (self.cfg.opacity.clamp(0.1, 1.0) * 255.0).round() as u8;

            unsafe {
                let screen_dc = GetDC(None);
                let mem_dc = CreateCompatibleDC(Some(screen_dc));
                let bi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: sz,
                        biHeight: -sz, // top-down DIB
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB.0,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let mut bits = ptr::null_mut();
                if let Ok(hbm) =
                    CreateDIBSection(Some(mem_dc), &bi, DIB_RGB_COLORS, &mut bits, None, 0)
                    && !bits.is_null()
                {
                    ptr::copy_nonoverlapping(bmp.bgra.as_ptr(), bits.cast(), bmp.bgra.len());
                    let old = SelectObject(mem_dc, hbm.into());
                    let pt_dst = POINT { x: px, y: py };
                    let pt_src = POINT { x: 0, y: 0 };
                    let win_size = SIZE { cx: sz, cy: sz };
                    let blend = BLENDFUNCTION {
                        BlendOp: AC_SRC_OVER as u8,
                        BlendFlags: 0,
                        SourceConstantAlpha: alpha,
                        AlphaFormat: AC_SRC_ALPHA as u8,
                    };
                    let _ = UpdateLayeredWindow(
                        self.hwnd,
                        Some(screen_dc),
                        Some(&pt_dst),
                        Some(&win_size),
                        Some(mem_dc),
                        Some(&pt_src),
                        COLORREF(0),
                        Some(&blend),
                        ULW_ALPHA,
                    );
                    let _ = SetWindowPos(
                        self.hwnd,
                        Some(HWND_TOPMOST),
                        px,
                        py,
                        0,
                        0,
                        SWP_NOACTIVATE | SWP_NOSIZE,
                    );
                    SelectObject(mem_dc, old);
                    let _ = DeleteObject(hbm.into());
                }
                let _ = DeleteDC(mem_dc);
                ReleaseDC(None, screen_dc);
            }
        }

        fn install_tray_icon(&mut self) {
            let icon = create_hicon(self.atlas.get(EyeIconState::Stop));
            self.tray_icon = icon;
            let mut nid = self.base_nid();
            nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
            nid.uCallbackMessage = WM_TRAY_ICON;
            if let Some(h) = self.tray_icon {
                nid.hIcon = h;
            }
            copy_tip(&mut nid.szTip, "Lazy Reader — Idle (Ctrl+Alt+L)");
            unsafe {
                let _ = Shell_NotifyIconW(NIM_ADD, &nid);
            }
        }

        fn update_tray_icon(&mut self, state: EyeIconState) {
            let old = self.tray_icon.take();
            let icon = create_hicon(self.atlas.get(state));
            self.tray_icon = icon;
            let mut nid = self.base_nid();
            nid.uFlags = NIF_ICON | NIF_TIP;
            if let Some(h) = self.tray_icon {
                nid.hIcon = h;
            }
            let tip = match state {
                EyeIconState::Stop => "Lazy Reader — Stopped",
                EyeIconState::Pause => "Lazy Reader — Paused (Ctrl+Alt+L)",
                EyeIconState::Lost => "Lazy Reader — Face lost",
                EyeIconState::Blink => "Lazy Reader — Blink",
                EyeIconState::Center => "Lazy Reader — Reading (center)",
                EyeIconState::Left => "Lazy Reader — Reading (left)",
                EyeIconState::Right => "Lazy Reader — Reading (right)",
                EyeIconState::Up => "Lazy Reader — Reading (up)",
                EyeIconState::Down => "Lazy Reader — Reading (down)",
            };
            copy_tip(&mut nid.szTip, tip);
            unsafe {
                let _ = Shell_NotifyIconW(NIM_MODIFY, &nid);
                if let Some(h) = old {
                    let _ = DestroyIcon(h);
                }
            }
        }

        fn base_nid(&self) -> NOTIFYICONDATAW {
            NOTIFYICONDATAW {
                cbSize: std::mem::size_of::<NOTIFYICONDATAW>() as u32,
                hWnd: self.tray_owner,
                uID: TRAY_UID,
                ..Default::default()
            }
        }
    }

    impl Drop for EyeOverlay {
        fn drop(&mut self) {
            unsafe {
                let nid = self.base_nid();
                let _ = Shell_NotifyIconW(NIM_DELETE, &nid);
                if let Some(h) = self.tray_icon.take() {
                    let _ = DestroyIcon(h);
                }
                let _ = DestroyWindow(self.hwnd);
            }
        }
    }

    /// Click-through, non-activating topmost live gaze dot (never moves the system cursor).
    pub struct GazeDotOverlay {
        hwnd: HWND,
        size: i32,
        visible: bool,
        last_pos: Option<(i32, i32)>,
        rendered: bool,
    }

    impl GazeDotOverlay {
        const DOT_SIZE: i32 = 24;

        pub fn new() -> Result<Self, String> {
            unsafe {
                let hinst: HINSTANCE = GetModuleHandleW(None)
                    .map_err(|e| format!("GetModuleHandleW: {e}"))?
                    .into();
                let class_name = w!("LazyReaderGazeDot");
                let wc = WNDCLASSW {
                    lpfnWndProc: Some(overlay_wndproc),
                    hInstance: hinst,
                    lpszClassName: class_name,
                    ..Default::default()
                };
                let _ = RegisterClassW(&wc);

                let ex_style = WS_EX_LAYERED
                    | WS_EX_TRANSPARENT
                    | WS_EX_TOPMOST
                    | WS_EX_TOOLWINDOW
                    | WS_EX_NOACTIVATE;

                let hwnd = CreateWindowExW(
                    ex_style,
                    class_name,
                    w!("LazyReaderDot"),
                    WS_POPUP,
                    0,
                    0,
                    Self::DOT_SIZE,
                    Self::DOT_SIZE,
                    None,
                    None,
                    Some(hinst),
                    None,
                )
                .map_err(|e| format!("CreateWindowExW gaze dot: {e}"))?;

                Ok(Self {
                    hwnd,
                    size: Self::DOT_SIZE,
                    visible: false,
                    last_pos: None,
                    rendered: false,
                })
            }
        }

        /// Update dot position in screen pixels, or hide when `pos` is `None`.
        pub fn update(&mut self, pos: Option<(i32, i32)>) {
            let Some((cx, cy)) = pos else {
                if self.visible {
                    self.visible = false;
                    self.last_pos = None;
                    unsafe {
                        let _ = ShowWindow(self.hwnd, SW_HIDE);
                    }
                }
                return;
            };

            let px = cx - self.size / 2;
            let py = cy - self.size / 2;

            if !self.rendered {
                self.render_bitmap(px, py);
                self.rendered = true;
                self.last_pos = Some((px, py));
                self.visible = true;
                unsafe {
                    let _ = ShowWindow(self.hwnd, SW_SHOWNOACTIVATE);
                }
                return;
            }

            if self.last_pos != Some((px, py)) {
                self.last_pos = Some((px, py));
                unsafe {
                    let _ = SetWindowPos(
                        self.hwnd,
                        Some(HWND_TOPMOST),
                        px,
                        py,
                        0,
                        0,
                        SWP_NOACTIVATE | SWP_NOSIZE,
                    );
                }
            }
            if !self.visible {
                self.visible = true;
                unsafe {
                    let _ = ShowWindow(self.hwnd, SW_SHOWNOACTIVATE);
                }
            }
        }

        fn render_bitmap(&self, px: i32, py: i32) {
            let sz = self.size;
            let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><circle cx="32" cy="32" r="26" fill="#FFB000" stroke="#14213D" stroke-width="5"/><circle cx="32" cy="32" r="14" fill="#FFFFFF" stroke="#14213D" stroke-width="3"/><circle cx="32" cy="32" r="6" fill="#C62828"/></svg>"##;
            let bmp = super::render_svg_icon(svg, sz as u32);
            unsafe {
                let screen_dc = GetDC(None);
                let mem_dc = CreateCompatibleDC(Some(screen_dc));
                let bi = BITMAPINFO {
                    bmiHeader: BITMAPINFOHEADER {
                        biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                        biWidth: sz,
                        biHeight: -sz,
                        biPlanes: 1,
                        biBitCount: 32,
                        biCompression: BI_RGB.0,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let mut bits = ptr::null_mut();
                if let Ok(hbm) =
                    CreateDIBSection(Some(mem_dc), &bi, DIB_RGB_COLORS, &mut bits, None, 0)
                    && !bits.is_null()
                {
                    ptr::copy_nonoverlapping(bmp.bgra.as_ptr(), bits.cast(), bmp.bgra.len());
                    let old = SelectObject(mem_dc, hbm.into());
                    let pt_dst = POINT { x: px, y: py };
                    let pt_src = POINT { x: 0, y: 0 };
                    let win_size = SIZE { cx: sz, cy: sz };
                    let blend = BLENDFUNCTION {
                        BlendOp: AC_SRC_OVER as u8,
                        BlendFlags: 0,
                        SourceConstantAlpha: 220,
                        AlphaFormat: AC_SRC_ALPHA as u8,
                    };
                    let _ = UpdateLayeredWindow(
                        self.hwnd,
                        Some(screen_dc),
                        Some(&pt_dst),
                        Some(&win_size),
                        Some(mem_dc),
                        Some(&pt_src),
                        COLORREF(0),
                        Some(&blend),
                        ULW_ALPHA,
                    );
                    SelectObject(mem_dc, old);
                    let _ = DeleteObject(hbm.into());
                }
                let _ = DeleteDC(mem_dc);
                ReleaseDC(None, screen_dc);
            }
        }
    }

    impl Drop for GazeDotOverlay {
        fn drop(&mut self) {
            unsafe {
                let _ = DestroyWindow(self.hwnd);
            }
        }
    }

    fn create_hicon(bmp: &IconBitmap) -> Option<HICON> {
        unsafe {
            let sz = bmp.size as i32;
            let bi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: sz,
                    biHeight: -sz,
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let screen = GetDC(None);
            let mut bits = ptr::null_mut();
            let hbm_color =
                CreateDIBSection(Some(screen), &bi, DIB_RGB_COLORS, &mut bits, None, 0).ok()?;
            if !bits.is_null() {
                ptr::copy_nonoverlapping(bmp.bgra.as_ptr(), bits.cast(), bmp.bgra.len());
            }
            let hbm_mask = windows::Win32::Graphics::Gdi::CreateBitmap(sz, sz, 1, 1, None);
            ReleaseDC(None, screen);
            let info = ICONINFO {
                fIcon: true.into(),
                xHotspot: 0,
                yHotspot: 0,
                hbmMask: hbm_mask,
                hbmColor: hbm_color,
            };
            let icon = CreateIconIndirect(&info).ok();
            let _ = DeleteObject(hbm_color.into());
            let _ = DeleteObject(hbm_mask.into());
            icon
        }
    }

    fn copy_tip(dst: &mut [u16; 128], text: &str) {
        let mut i = 0;
        for ch in text.encode_utf16() {
            if i + 1 >= dst.len() {
                break;
            }
            dst[i] = ch;
            i += 1;
        }
        dst[i] = 0;
    }

    unsafe extern "system" fn overlay_wndproc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
    }

    // Keep PCWSTR import used cleanly across targets if needed.
    #[allow(dead_code)]
    fn _check(_: PCWSTR) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_nine_svg_icons_rasterize_cleanly_with_alpha() {
        let atlas = IconAtlas::load(48, None);
        assert_eq!(atlas.size(), 48);
        for state in EyeIconState::ALL {
            let bmp = atlas.get(state);
            assert_eq!(bmp.bgra.len(), 48 * 48 * 4);
            let opaque = bmp
                .bgra
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|p| p[3] > 200)
                .count();
            assert!(
                opaque > 500,
                "icon {state:?} rendered too few opaque pixels: {opaque}"
            );
        }
    }
}
