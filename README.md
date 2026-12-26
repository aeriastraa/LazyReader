# Lazy Reader

A lightweight native Windows Rust app that reads your webcam locally, tracks eye movement and head pose, and scrolls reading pages automatically while keeping RAM usage well under **100 MB**.

> **Privacy:** All camera frames stay strictly in memory and are dropped immediately after numeric feature extraction. Zero images are saved, and the app makes no network calls at runtime.

## Highlights

- **Low memory footprint:** Native Win32 UI (no WebView / GPU context), latest-frame-only capture slot, and low-RAM ONNX Runtime CPU settings (`DisableMemPattern`, `DisableCpuMemArena`, `intra_op_num_threads = 2`, `inter_op_num_threads = 1`).
- **Pretrained landmarks + per-user ridge regression:** Uses Google MediaPipe Face Landmarker models converted to FP32 ONNX (`face_detector.onnx`, `face_landmarks.onnx`) paired with a fast, local per-user ridge mapper.
- **5×5 calibration with stability gating:** 25-zone grid + 12 precision boundary dots + 6 s head-pose round + 4-point verification, repair round, fixation stability check, 20% iris outlier trimming, and `Space`/click dot restart.
- **Online adaptation for camera-angle changes:**
  - Press **`Ctrl+Alt+K`** while looking at the center of the screen to instantly adapt bias after tilting your laptop lid or moving your chair.
  - Open **Test Calibration Bands**, stare at any point, and **left-click** to teach a new numeric sample (4× recency weight, automatic retirement of stale base anchors after 20+ taught points, saved to your profile).
- **Safety & bystander protection:** Position/size-based primary user lock (no face recognition), blink hold, glare/covered-eye one-eye fallback (`both`, `left_only`, `right_only`), off-screen scroll cutoff, and separate profiles for **with glasses** and **without glasses**.
- **Dashboard, tray icon, and click-through overlays:**
  - 9-state SVG eye indicator in the system tray and optional floating corner window (`WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE`).
  - Optional click-through **live gaze dot** (never moves the system cursor), with one-click **`Live Dot: ON/OFF`** and **`Scroll Up: ON/OFF`** toggles on the dashboard, Settings window, and tray menu.
  - **Demo 5×5 (Mouse, No Camera)** and **Test Calibration Bands** work even without a webcam.

## Measured Performance (`v0.1.0`)

From `lazy-reader.exe --self-test` on Windows x64 (with `onnxruntime.dll` v1.17.1):

| Metric | Value |
| --- | --- |
| Release binary size (`lazy-reader.exe`) | `751 KB` (`769,024` bytes) |
| Baseline RAM (before ORT load) | `10.42 MB` |
| Active working set (both ONNX models loaded) | **`35.65 MB`** (`< 100 MB` target) |
| Peak working set | `44.44 MB` |
| Private bytes | `23.83 MB` |
| Face detector speed (CPU, 20 runs) | `2.42 ms/frame` (`48.4 ms` total) |

## Workspace Structure

```text
LazyReader/
├── Cargo.toml                  # Workspace manifest (Rust 2024)
├── DECISIONS.md                # Architectural & plan decisions
├── THIRD_PARTY_NOTICES.txt     # Apache-2.0 notice for MediaPipe models
├── assets/
│   ├── icons/                  # 9 SVG eye state icons (embedded + overridable)
│   └── models/                 # face_detector.onnx, face_landmarks.onnx
├── crates/
│   ├── lr-config/              # TOML config, clamping, legacy migration, atomic save
│   ├── lr-gaze/                # Pure logic: 5×5 calibration, ridge fit, online learning, One Euro filter, lock, icon state machine
│   ├── lr-capture/             # Latest-frame-only slot, ReplaySource, Media Foundation webcam (RGB32/YUY2/NV12)
│   ├── lr-vision/              # Dynamic ORT C API v17 FFI, BlazeFace anchors, bilinear crop, 478 landmarks, quality gate
│   ├── lr-scroll/              # Reading zones, safety gates, SendInput wheel scroll
│   ├── lr-overlay/             # Geometric SVG rasterizer, tray icon, floating eye icon & live gaze dot
│   └── lr-app/                 # Native Win32 dashboard, calibration, settings, debug view, hotkeys
└── scripts/
    └── convert_tflite_to_onnx.py  # Pure-Python TFLite (float16) → ONNX (opset 13, FP32) converter
```

## Running

Download and extract the release archive, then run `lazy-reader.exe` (keep `assets/` alongside it).

### Shortcuts & Controls

| Shortcut / Action | Behavior |
| --- | --- |
| **`Ctrl+Alt+L`** | Pause / resume reading |
| **`Ctrl+Alt+K`** | Recenter gaze bias to current camera angle (look at screen center first) |
| **`Space` / Click** (during calibration) | Restart the current calibration dot |
| **`Esc`** | Cancel calibration or close Test Bands |
| **Click** (during live Test Bands) | Teach a labeled point at the clicked spot (4× recency weight) |

### CLI Flags

```powershell
.\lazy-reader.exe                  # Open dashboard UI and tray icon
.\lazy-reader.exe --calibrate      # Start real webcam 5×5 calibration
.\lazy-reader.exe --demo-calibrate # Mouse-driven 5×5 calibration demo (no camera)
.\lazy-reader.exe --test-bands     # Open Test Calibration Bands screen
.\lazy-reader.exe --settings       # Open Settings window
.\lazy-reader.exe --debug          # Open in-memory debug view (boxes, landmarks, FPS, RAM)
.\lazy-reader.exe --probe-camera   # Print 12 frames of live camera/detector diagnostics
.\lazy-reader.exe --self-test      # Load models, run 20x inference, verify RAM < 100 MB
```

### Runtime Dependency: `onnxruntime.dll`

The app dynamically loads `onnxruntime.dll` (C API v17+) from:
1. Next to `lazy-reader.exe` or `assets/runtime/onnxruntime.dll`
2. Directories on `PATH` (for example `C:\Windows\System32\onnxruntime.dll` on Windows 11)
3. Local Python `onnxruntime/capi/onnxruntime.dll` installations

If a target PC does not already include `onnxruntime.dll`, place a compatible x64 `onnxruntime.dll` (v1.17+) next to `lazy-reader.exe`.

### Configuration & Saved Profiles

- Config: `%APPDATA%\LazyReader\config.toml` (auto-clamped, atomic saves, live-reloaded every 500 ms)
- Calibration profiles: `%APPDATA%\LazyReader\profiles\cal_<monitor>_<W>x<H>_<glasses_mode>.toml` (weights, feature scaling, errors, and up to 120 compact numeric feature vectors — no camera images)

## Building from Source

Requires Windows x64, Rust toolchain (edition 2024), and Visual Studio C++ Build Tools (MSVC).

```powershell
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release
.\target\release\lazy-reader.exe --self-test
```

## Accuracy Limits & Untested Gaps

- Standard webcams resolve only a few pixels of vertical iris movement; expect zone-level accuracy (top / middle / bottom bands), not pixel-exact pointer precision.
- Automated logic and ONNX smoke tests pass (`34 passed, 0 failed`), while formal `(H)` multi-person / varied-glasses / lighting field tests (`CAL-10`, `OVL-01/02/04`, `DET-06/08`, `GL-01..12`, `BY-09..14`, `HF-01..13/15`) remain manual hardware checks.

## License & Third-Party Notices

Workspace code is dual-licensed under `MIT OR Apache-2.0`. See [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) for MediaPipe Face Landmarker (Google LLC, Apache-2.0, SHA-256 verified) notices.
