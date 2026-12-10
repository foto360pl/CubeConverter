# CubeConverter

Native macOS GPU droplet built for 360 panoramic photographers and virtual tour creators. Converts full-resolution 2:1 equirectangular panoramas to cubefaces and back with maximum sharpness, color accuracy, and speed.

<img width="532" height="658" alt="screen1" src="https://github.com/user-attachments/assets/5143b287-6803-44e2-82a5-9de4340d98a8" />
<img width="532" height="658" alt="screen2" src="https://github.com/user-attachments/assets/baf125e9-d720-411a-9035-1bf3288071a9" />

## Features

- **Apple Silicon Native (M1 - M6+):** Powered by Metal compute shaders and `vImage` for zero color or gamma shift.
- **Unrestricted Resolution (>16K):** Uses linear `MTLBuffer` memory instead of 2D texture limits, supporting panoramas beyond 16,384 px (e.g. 20000x10000 px).
- **Pure Lanczos-3 Resampling:** Seamless cross-face and polar interpolation without halos or edge seams.
- **Bit-Depth & Metadata Preservation:** Keeps original 8-bit or 16-bit depth, ICC color profiles, EXIF, XMP, and injects `GPano` tags when assembling back to 2:1 TIFF (lossless LZW).
- **Smart Batch Queue:** Drop single files, multiple panoramas, or folders (1-level scan). Append new files while a batch is already running.
- **Flexible Cubeface Import:** Exports standard `_f/_r/_b/_l/_u/_d` TIFFs and auto-detects incoming sets (`_f.._d`, `front/back/left/right/up/down`, `top/bottom`, `0..5`, `1..6`, `px/nx`). Drop just one face and the app finds the remaining five automatically.
- **Conflict Protection:** When a folder contains both a 2:1 panorama and its cubefaces, only the newer version is processed. Existing 2:1 files are never overwritten (`_equi.tif` suffix is added automatically).

## Build from Source

Requires Xcode Command Line Tools (`xcode-select --install`).

```bash
git clone [https://github.com/badpixel007/CubeConverter.git](https://github.com/badpixel007/CubeConverter.git)
cd CubeConverter
chmod +x build.sh
./build.sh
```

The script compiles `CubeConverter.app` in the project directory. Move it to `/Applications` or keep it in your Dock.

## Prebuilt Binary (GitHub Releases)

If you download `CubeConverter.app.zip` from Releases and macOS reports an unverified developer, remove the quarantine flag in Terminal:

```bash
xattr -cr /path/to/CubeConverter.app
```

## Keyboard Shortcuts

- `Esc` - Stop queue after the current panorama finishes
- `Cmd + Q` / `Ctrl + Q` - Quit application

## License

MIT License - Copyright (c) 2026 [FOTO360](https://foto360.pl)
