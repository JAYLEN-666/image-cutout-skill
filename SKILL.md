---
name: image-cutout
description: >-
  Fast local single-image and batch background removal to transparent PNG using
  rembg (AI), solid-white outline-safe cutout, and chroma-decontaminated
  checkerboard alpha matting. Use whenever the user asks to remove image
  backgrounds, cut out subjects, strip fake PNG checkerboards, or batch export
  transparent PNGs.
---

# Image Cutout

Fast local single-image and batch cutout tool that exports transparent RGBA PNGs with three auto-selected engines:

- **`ai`**: `rembg` (`isnet-general-use` by default) for photos, UI screenshots, products, portraits, and cluttered backgrounds.
- **`white`**: Solid-white illustration/comic cutout with 2px erosion sealing to prevent background leaks through thin ink outlines into white text or highlights.
- **`checker`**: Fake gray/white PNG checkerboard removal with chroma-dominant alpha estimation and soft glow/mist decontamination.

## Requirements

- Python 3.10+
- Packages in `requirements.txt`: `rembg[cpu]`, `pillow`, `numpy`, `scipy`

Model weights are downloaded on first `ai` run via `rembg` into `U2NET_HOME` (if set) or `~/.u2net`.

## Usage

Run directly on one or more image files or folders:

```bash
python scripts/fast_cutout.py input1.jpg input2.png
python scripts/fast_cutout.py ./my_images --out ./output --trim
```

On Windows PowerShell:

```powershell
python "scripts\fast_cutout.py" "input1.jpg" "input2.png" --out ".\output"
```

### Options

| Flag | Description | Default |
| :--- | :--- | :--- |
| `--out <dir>` | Output directory (also reads `IMAGE_CUTOUT_OUTPUT_DIR`) | `./cutout_output` |
| `--mode auto\|ai\|white\|checker` | Engine selection (`auto` detects checkerboard / solid white / general photo) | `auto` |
| `--model <name>` | `rembg` model name (`isnet-general-use`, `u2net`, `isnet-anime`, etc.) | `isnet-general-use` |
| `--alpha-matting` | Enable `rembg` alpha matting for fine hair (slower) | off |
| `--trim` | Trim outer transparent margins (4px padding) | off |
| `--suffix <str>` | Output filename suffix | `_cutout` |
| `--workers <N>` | Parallel worker processes for `white`/`checker` modes | `min(4, cpu_count)` |
| `--model-dir <dir>` | Override `U2NET_HOME` model cache directory | env `U2NET_HOME` or rembg default |

## Verification

Check printed per-file timing and output paths, and confirm the exported RGBA PNG files exist in the target output directory.
