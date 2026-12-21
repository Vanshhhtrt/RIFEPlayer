# RIFEPlayer

On-device real-time RIFE frame interpolation player for **iOS 18+** (SwiftUI + Core ML + Metal).

Turns ~30 fps video into smoother ~60 fps playback by synthesizing midpoint frames on the Neural Engine.

## Features

- Real-time 2× frame interpolation (`t = 0.5`)
- Core ML on **CPU + Neural Engine** (Metal GPU left free for rendering)
- Metal compute preprocess/postprocess (BGRA ↔ planar RGB, no CPU pixel loops)
- Graceful drop of interpolated frames under thermal load (audio stays locked)
- PhotosPicker + Files importer for `.mp4` / `.mov`
- Debug HUD: display FPS, inference ms, compute unit status
- Unsigned IPA via GitHub Actions for AltStore / SideStore

## Model contract

Expected model file: **`RIFE.mlpackage`** (or compiled `RIFE.mlmodelc`)

| | |
|---|---|
| **Inputs** | `frame0`, `frame1` — `float32` `MLMultiArray` shape `1 × 3 × H × W`, planar RGB in `0.0…1.0` |
| **Shapes** | Portrait `544 × 960`, landscape `960 × 544` |
| **Output** | `output` — same shape, midpoint frame at `t = 0.5` (clamp to `0…1` before display) |
| **Source** | Intended: `singletonstudio/RIFE-CoreML` on Hugging Face |

**Do not commit the model** into git. CI downloads it when available; otherwise place it in the app Documents folder on device.

### Loading order at runtime

1. `Documents/RIFE.mlmodelc`
2. `Documents/RIFE.mlpackage` (compiled on first use)
3. Bundle resources (`RIFE.mlmodelc` / `RIFE.mlpackage`)

**On device:** Files app → On My iPhone → RIFEPlayer → copy `RIFE.mlpackage` there.

## Build IPA (no Mac required)

1. Push this repo to GitHub.
2. Actions → **Build RIFEPlayer IPA** → download artifact `RIFEPlayer-ipa`.
3. Sideload `RIFEPlayer.ipa` with [AltStore](https://altstore.io) or [SideStore](https://sidestore.io).

Workflow uses `macos-15`, Xcode 16.4, XcodeGen, unsigned Release build.

## Local Mac (optional)

```bash
brew install xcodegen
# Place RIFE.mlpackage under RIFEPlayer/Models/ if you have it
xcodegen generate
open RIFEPlayer.xcodeproj
```

## Requirements

- iOS 18.0+
- Apple Silicon device recommended (A15 or newer for comfortable real-time NE performance)
- No third-party Swift packages (Apple frameworks only)

## Architecture

| File | Role |
|------|------|
| `RIFEInterpolator.swift` | Core ML load + inference, preallocated buffers, actor isolation |
| `MetalPreprocessor.swift` + `FrameConverter.metal` | BGRA→planar RGB & planar RGB→BGRA textures |
| `VideoPipelineManager.swift` | AVPlayer + video output, double-buffer, frame drop |
| `MetalVideoView.swift` | MTKView @ 60 fps |
| `ContentView.swift` | SwiftUI controls + HUD |

## License

App code: use freely. RIFE model weights follow their upstream license (typically MIT for Practical-RIFE derivatives)—verify before redistribution.
