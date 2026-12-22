# image-cutout-skill

Fast local single-image and batch background removal to transparent PNG — usable both as an **AI Agent Skill (`SKILL.md`)** and as a standalone Python CLI tool.

高速本地单图/批量透明 PNG 抠图技能（兼容 Antigravity / Claude Code / Codex 等支持 `SKILL.md` 的 Agent，也可直接命令行调用）。

## Features / 特性

- **Auto 3-Engine Routing（自动三引擎识别）**:
  - `ai`: Uses [`rembg`](https://github.com/danielgatis/rembg) (ONNX CPU, reusable single session) for photos, UI screenshots, products, and cluttered backgrounds.
  - `white`: Solid-white illustration/comic cutout with 2px erosion sealing to prevent leaks through thin ink outlines into white text/highlights.
  - `checker`: Removes fake gray/white PNG checkerboards while preserving soft glows/mist and decontaminating white fringes.
- **Fast Batch Mode**: Reuses a single `rembg` session across batches and runs `white`/`checker` jobs in parallel with `ProcessPoolExecutor`.
- **Clean Repo**: Does **not** bundle virtual environments or third-party ONNX model weights; models download automatically on first `ai` run via `rembg`.

## Installation / 安装

```bash
pip install -r requirements.txt
```

Optional environment variables:

- `U2NET_HOME`: Custom directory for `rembg` ONNX model cache.
- `IMAGE_CUTOUT_OUTPUT_DIR`: Default output directory (defaults to `./cutout_output`).

## Usage / 用法

```bash
# Auto mode (single or multiple images / folders)
python scripts/fast_cutout.py photo.jpg comic.jpg ./batch_dir --out ./output

# Force AI mode and trim outer transparent margins
python scripts/fast_cutout.py screenshot.png --mode ai --trim

# Switch rembg model (e.g. u2net, isnet-anime)
python scripts/fast_cutout.py anime.png --mode ai --model isnet-anime
```

## Use as an Agent Skill

Copy this folder into your agent's skills directory (for example, `~/.gemini/config/skills/image-cutout/` or `.agents/skills/image-cutout/`).

## License

MIT License. Built on top of [`rembg`](https://github.com/danielgatis/rembg) (MIT). Model weights are downloaded at runtime from their upstream releases and are not redistributed in this repository.
