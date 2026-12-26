# Lazy Reader — Architectural Decisions

Recorded before implementation (plan section 13 plus runtime RAM constraints).

## Section 13 Decisions (from plan)

| Ref | Decision |
|---|---|
| NEW-1 | Initial grid is 5×5 at 0.10, 0.30, 0.50, 0.70, 0.90 (replaces 3×3, extends D17) |
| NEW-2 | Stop calibration if more than 5 grid dots fail |
| NEW-3 | No gaze arrow; the system cursor is never moved (updated: optional click-through live gaze dot added per user request, toggleable in Settings & Tray) |
| NEW-4 | Eye icon with nine states: center, left, right, up, down, blink, lost, pause, stop |
| NEW-5 | Version 1 uses a pretrained landmark model plus per-user ridge; no dataset training |
| NEW-6 | Public gaze datasets are not used in a shipped model without permission |
| NEW-7 | Setting name is `scroll_speed` |
| NEW-8 | Follow one locked face by position and size; no face recognition |
| NEW-9 | Pause after 10 s without the user |
| NEW-10 | Separate profiles with and without glasses (extends D04) |
| NEW-11 | One-eye fallback when a lens has glare |

## Runtime, Memory & Dependency Decisions

| Ref | Decision | Rationale |
|---|---|---|
| RAM-1 | Target working set `< 100 MB` during active reading | Native Win32 UI (no WebView / `egui` / GPU context), latest-frame-only single buffer slot, ONNX Runtime CPU EP with `DisableMemPattern` + `DisableCpuMemArena` + `intra_threads = 2`, `inter_threads = 1`. |
| DEP-1 | `windows` 0.62.2 (MIT OR Apache-2.0) | Native Win32 layered overlay, tray icon (`Shell_NotifyIconW`), hotkey (`RegisterHotKey`), `SendInput` scrolling, Media Foundation camera capture, calibration/settings/debug windows, `LoadLibraryW` ORT loader, memory telemetry. |
| DEP-2 | `serde` 1.0.230 + `toml` 0.8.23 (MIT OR Apache-2.0) | Config and versioned calibration profile persistence with atomic writes and fallback defaults. |
| DEP-3 | Direct ORT C API v17 dynamic FFI to `onnxruntime.dll` | Zero `ort` crate version lock issues, zero static bloat, exact session memory arena control. Model bundle is MediaPipe Face Landmarker float16 (Apache-2.0, SHA-256 verified `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`), converted to FP32 ONNX via `scripts/convert_tflite_to_onnx.py` with max abs error `<= 4.27e-4`. |
| DEP-4 | Pure Rust ridge solver & One Euro filter in `lr-gaze` | Linear algebra for <= 25x25 matrices is ~45 lines with Cholesky/Gaussian pivoting; zero camera/window/clock/external deps. |
| DEP-5 | Built-in geometric SVG rasterizer for `assets/icons/*.svg` | Parses and anti-aliases the 9 uploaded 64×64 geometric SVGs (`circle`, `rect`, `path`) directly into cached RGBA buffers (~81 KB total), freeing parser immediately. |
| PRIV-1 | Zero network calls at runtime; camera frames never written to disk | All processing is strictly local and in-memory. Only weights, feature scaling, and error metrics are saved in calibration profiles. |
| D17-FIX | Fixed D17 failure limits | `vertical <= 5% && horizontal <= 20%` = Good; `vertical <= 10% && horizontal <= 20%` = Usable (reread/scroll-up disabled); otherwise Failed (not saved). |
