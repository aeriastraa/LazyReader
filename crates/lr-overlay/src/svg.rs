//! Lightweight anti-aliased SVG rasterizer for the 9 Lazy Reader eye icons (assets/icons/*.svg).
//! Zero external crate dependencies; frees parsed primitives immediately after caching RGBA pixels.

use lr_gaze::EyeIconState;
use std::collections::HashMap;
use std::path::Path;

/// Embedded copies of the 9 user-supplied SVG icons so the binary works even without cwd=repo.
fn embedded_svg(state: EyeIconState) -> &'static str {
    match state {
        EyeIconState::Center => include_str!("../../../assets/icons/eye_center.svg"),
        EyeIconState::Left => include_str!("../../../assets/icons/eye_left.svg"),
        EyeIconState::Right => include_str!("../../../assets/icons/eye_right.svg"),
        EyeIconState::Up => include_str!("../../../assets/icons/eye_up.svg"),
        EyeIconState::Down => include_str!("../../../assets/icons/eye_down.svg"),
        EyeIconState::Blink => include_str!("../../../assets/icons/eye_blink.svg"),
        EyeIconState::Lost => include_str!("../../../assets/icons/eye_lost.svg"),
        EyeIconState::Pause => include_str!("../../../assets/icons/eye_pause.svg"),
        EyeIconState::Stop => include_str!("../../../assets/icons/eye_stop.svg"),
    }
}

/// Premultiplied BGRA bitmap ready for Win32 `UpdateLayeredWindow` and `CreateIconIndirect`.
#[derive(Debug, Clone)]
pub struct IconBitmap {
    pub size: u32,
    pub bgra: Vec<u8>,
}

/// Cached rendered bitmaps for all 9 eye icon states (~81 KB total at 48x48).
pub struct IconAtlas {
    size: u32,
    icons: HashMap<EyeIconState, IconBitmap>,
}

impl IconAtlas {
    pub fn load(size_px: u32, icons_dir: Option<&Path>) -> Self {
        let size = size_px.clamp(16, 256);
        let mut icons = HashMap::with_capacity(9);
        for state in EyeIconState::ALL {
            let svg = icons_dir
                .and_then(|d| std::fs::read_to_string(d.join(state.file_name())).ok())
                .unwrap_or_else(|| embedded_svg(state).to_string());
            let bmp = render_svg_icon(&svg, size);
            icons.insert(state, bmp);
        }
        Self { size, icons }
    }

    pub fn size(&self) -> u32 {
        self.size
    }

    pub fn get(&self, state: EyeIconState) -> &IconBitmap {
        &self.icons[&state]
    }
}

/// Render a 64x64 viewBox SVG icon using 4x4 supersampling into premultiplied BGRA.
pub fn render_svg_icon(svg: &str, size: u32) -> IconBitmap {
    let w = size as usize;
    let h = size as usize;
    let mut out = vec![0u8; w * h * 4];
    let elems = parse_svg_elements(svg);
    let scale = 64.0 / size as f32;
    let sub = 4usize;

    for y in 0..h {
        for x in 0..w {
            let mut ar = 0.0f32;
            let mut ag = 0.0f32;
            let mut ab = 0.0f32;
            let mut aa = 0.0f32;
            for sy in 0..sub {
                let vy = (y as f32 + (sy as f32 + 0.5) / sub as f32) * scale;
                for sx in 0..sub {
                    let vx = (x as f32 + (sx as f32 + 0.5) / sub as f32) * scale;
                    let [r, g, b, a] = sample_elements(&elems, vx, vy);
                    ar += r * a;
                    ag += g * a;
                    ab += b * a;
                    aa += a;
                }
            }
            let inv = 1.0 / (sub * sub) as f32;
            let i = (y * w + x) * 4;
            out[i] = (ab * inv * 255.0).round().clamp(0.0, 255.0) as u8;
            out[i + 1] = (ag * inv * 255.0).round().clamp(0.0, 255.0) as u8;
            out[i + 2] = (ar * inv * 255.0).round().clamp(0.0, 255.0) as u8;
            out[i + 3] = (aa * inv * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    IconBitmap { size, bgra: out }
}

enum Elem {
    Circle {
        cx: f32,
        cy: f32,
        r: f32,
        fill: Option<[f32; 3]>,
        stroke: Option<[f32; 3]>,
        stroke_w: f32,
        dash: Option<(f32, f32)>,
    },
    Rect {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        rx: f32,
        fill: [f32; 3],
    },
    QuadPath {
        p0: (f32, f32),
        p1: (f32, f32),
        p2: (f32, f32),
        stroke: [f32; 3],
        stroke_w: f32,
    },
}

fn sample_elements(elems: &[Elem], x: f32, y: f32) -> [f32; 4] {
    let mut dst = [0.0f32; 4]; // non-premultiplied RGBA
    for e in elems {
        match *e {
            Elem::Circle {
                cx,
                cy,
                r,
                fill,
                stroke,
                stroke_w,
                dash,
            } => {
                let dx = x - cx;
                let dy = y - cy;
                let d = (dx * dx + dy * dy).sqrt();
                if let Some(rgb) = fill
                    && d <= r
                {
                    blend_over(&mut dst, rgb);
                }
                if let Some(rgb) = stroke
                    && (d - r).abs() <= stroke_w * 0.5
                {
                    let show = if let Some((on, off)) = dash {
                        let angle = dy.atan2(dx).rem_euclid(std::f32::consts::TAU);
                        let arc = angle * r;
                        (arc % (on + off)) < on
                    } else {
                        true
                    };
                    if show {
                        blend_over(&mut dst, rgb);
                    }
                }
            }
            Elem::Rect {
                x: rx0,
                y: ry0,
                w,
                h,
                rx,
                fill,
            } => {
                let cx = rx0 + w * 0.5;
                let cy = ry0 + h * 0.5;
                let qx = (x - cx).abs() - (w * 0.5 - rx);
                let qy = (y - cy).abs() - (h * 0.5 - rx);
                let ox = qx.max(0.0);
                let oy = qy.max(0.0);
                let sdf = (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - rx;
                if sdf <= 0.0 {
                    blend_over(&mut dst, fill);
                }
            }
            Elem::QuadPath {
                p0,
                p1,
                p2,
                stroke,
                stroke_w,
            } => {
                let d = min_dist_quad(p0, p1, p2, (x, y));
                if d <= stroke_w * 0.5 {
                    blend_over(&mut dst, stroke);
                }
            }
        }
    }
    dst
}

fn blend_over(dst: &mut [f32; 4], src: [f32; 3]) {
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
    dst[3] = 1.0;
}

fn min_dist_quad(p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), q: (f32, f32)) -> f32 {
    let mut best = f32::INFINITY;
    let steps = 28;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let inv = 1.0 - t;
        let bx = inv * inv * p0.0 + 2.0 * inv * t * p1.0 + t * t * p2.0;
        let by = inv * inv * p0.1 + 2.0 * inv * t * p1.1 + t * t * p2.1;
        let d = ((q.0 - bx).powi(2) + (q.1 - by).powi(2)).sqrt();
        if d < best {
            best = d;
        }
    }
    best
}

fn parse_svg_elements(svg: &str) -> Vec<Elem> {
    let mut elems = Vec::new();
    let mut pos = 0;
    while let Some(rel) = svg[pos..].find('<') {
        let start = pos + rel;
        let Some(end_rel) = svg[start..].find('>') else {
            break;
        };
        let tag = &svg[start + 1..start + end_rel];
        pos = start + end_rel + 1;

        if tag.starts_with("circle ") {
            let cx = attr_f32(tag, "cx").unwrap_or(32.0);
            let cy = attr_f32(tag, "cy").unwrap_or(32.0);
            let r = attr_f32(tag, "r").unwrap_or(10.0);
            let fill = attr_str(tag, "fill").and_then(parse_color);
            let stroke = attr_str(tag, "stroke").and_then(parse_color);
            let stroke_w = attr_f32(tag, "stroke-width").unwrap_or(0.0);
            let dash = attr_str(tag, "stroke-dasharray").and_then(|s| {
                let mut it = s.split_whitespace().filter_map(|p| p.parse::<f32>().ok());
                Some((it.next()?, it.next()?))
            });
            elems.push(Elem::Circle {
                cx,
                cy,
                r,
                fill,
                stroke,
                stroke_w,
                dash,
            });
        } else if tag.starts_with("rect ") {
            let x = attr_f32(tag, "x").unwrap_or(0.0);
            let y = attr_f32(tag, "y").unwrap_or(0.0);
            let w = attr_f32(tag, "width").unwrap_or(0.0);
            let h = attr_f32(tag, "height").unwrap_or(0.0);
            let rx = attr_f32(tag, "rx").unwrap_or(0.0);
            if let Some(fill) = attr_str(tag, "fill").and_then(parse_color) {
                elems.push(Elem::Rect {
                    x,
                    y,
                    w,
                    h,
                    rx,
                    fill,
                });
            }
        } else if tag.starts_with("path ") {
            let d = attr_str(tag, "d").unwrap_or("");
            if d.contains('Q') {
                // e.g. "M16 30Q32 44 48 30"
                let nums: Vec<f32> = d
                    .split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
                    .filter(|s| !s.is_empty())
                    .filter_map(|s| s.parse().ok())
                    .collect();
                if nums.len() >= 6
                    && let Some(stroke) = attr_str(tag, "stroke").and_then(parse_color)
                {
                    let stroke_w = attr_f32(tag, "stroke-width").unwrap_or(4.0);
                    elems.push(Elem::QuadPath {
                        p0: (nums[0], nums[1]),
                        p1: (nums[2], nums[3]),
                        p2: (nums[4], nums[5]),
                        stroke,
                        stroke_w,
                    });
                }
            } else if d.contains('h') && d.contains('v') {
                // Pause bars: "M22 20h7v24h-7zM35 20h7v24h-7z"
                let fill = attr_str(tag, "fill")
                    .and_then(parse_color)
                    .unwrap_or([0.08, 0.13, 0.24]);
                for seg in d.split('M').filter(|s| !s.is_empty()) {
                    let nums: Vec<f32> = seg
                        .split(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-'))
                        .filter(|s| !s.is_empty())
                        .filter_map(|s| s.parse().ok())
                        .collect();
                    if nums.len() >= 4 {
                        elems.push(Elem::Rect {
                            x: nums[0],
                            y: nums[1],
                            w: nums[2],
                            h: nums[3],
                            rx: 0.0,
                            fill,
                        });
                    }
                }
            }
        }
    }
    elems
}

fn attr_str<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let needle = format!("{name}=\"");
    let idx = tag.find(&needle)?;
    let rest = &tag[idx + needle.len()..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

fn attr_f32(tag: &str, name: &str) -> Option<f32> {
    attr_str(tag, name)?.parse().ok()
}

fn parse_color(s: &str) -> Option<[f32; 3]> {
    let hex = s.strip_prefix('#')?;
    if hex.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()? as f32 / 255.0;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()? as f32 / 255.0;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()? as f32 / 255.0;
    Some([r, g, b])
}
