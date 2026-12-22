# -*- coding: utf-8 -*-
"""Fast local single-image and batch background removal to transparent PNG.

Auto-selects among three engines:
- checker: Fake gray/white PNG checkerboard removal with soft glow preservation
- white:   Solid white background cutout with 2px erosion seal against thin outline breaks
- ai:      rembg ONNX session reuse for photos, UI screenshots, and cluttered backgrounds
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
DEFAULT_OUT_DIR = os.environ.get("IMAGE_CUTOUT_OUTPUT_DIR", "./cutout_output")


def collect_inputs(paths: list[str]) -> list[Path]:
    result: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in IMAGE_EXTS:
                    result.append(child)
        elif p.is_file():
            result.append(p)
        else:
            print(f"[WARN] Path not found: {raw}", file=sys.stderr)
    return result


def is_fake_checkerboard_bg(arr: np.ndarray) -> bool:
    """Detect whether an image has a light gray/white fake-PNG checkerboard border."""
    border = np.concatenate(
        [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0
    )
    sat_b = border.max(axis=1) - border.min(axis=1)
    lum_b = border.mean(axis=1)
    bg_like = (sat_b <= 10) & (lum_b >= 220)
    if bg_like.mean() < 0.55:
        return False

    h, w = arr.shape[:2]
    s = min(64, h // 4, w // 4)
    if s < 16:
        return False
    corners = [arr[:s, :s], arr[:s, -s:], arr[-s:, :s], arr[-s:, -s:]]
    checker_hits = 0
    for patch in corners:
        psat = patch.max(axis=2) - patch.min(axis=2)
        plum = patch.mean(axis=2)
        if (psat <= 10).mean() > 0.90 and (plum >= 215).mean() > 0.90:
            std = float(plum.std())
            if 1.8 <= std <= 18.0:
                checker_hits += 1
    return checker_hits >= 2


def is_solid_white_bg(arr: np.ndarray) -> bool:
    """Detect a clean solid white / near-white border background (non-checkerboard)."""
    border = np.concatenate(
        [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0
    )
    sat_b = border.max(axis=1) - border.min(axis=1)
    lum_b = border.mean(axis=1)
    bg_like = (sat_b <= 12) & (lum_b >= 232)
    if bg_like.mean() < 0.72:
        return False
    return float(np.std(lum_b[bg_like])) < 2.2


def trim_transparent(rgba: np.ndarray, pad: int = 4) -> np.ndarray:
    alpha = rgba[:, :, 3]
    mask = ndimage.binary_opening(alpha > 16, iterations=1)
    if not mask.any():
        mask = alpha > 8
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return rgba
    h, w = alpha.shape
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    return rgba[y0:y1, x0:x1]


def cutout_white(img_path: Path) -> np.ndarray:
    """Solid-white cutout with 2px erosion seal to avoid leaking into white text."""
    arr = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32)
    sat = arr.max(axis=2) - arr.min(axis=2)
    lum = arr.mean(axis=2)

    border = np.concatenate(
        [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0
    )
    sat_b = border.max(axis=1) - border.min(axis=1)
    lum_b = border.mean(axis=1)
    samples = lum_b[(sat_b <= 14) & (lum_b >= 218)]
    if len(samples) >= 50:
        bg_mean = float(np.median(samples))
        bg_low = max(212.0, float(np.percentile(samples, 2)) - 12.0)
    else:
        bg_mean, bg_low = 253.0, 235.0

    cand = (sat <= 12) & (lum >= bg_low)
    eroded = ndimage.binary_erosion(cand, iterations=2, border_value=1)
    lbl, _ = ndimage.label(eroded)
    b_lbls = set(
        np.unique(np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]]))
    ) - {0}
    outer_core = np.isin(lbl, list(b_lbls))
    bg_seed = ndimage.binary_dilation(outer_core, iterations=2, border_value=1) & cand

    sure_bg = ndimage.binary_erosion(bg_seed, iterations=1, border_value=1)
    aa_outer = ndimage.binary_dilation(bg_seed, iterations=2)
    sure_fg = ~aa_outer
    unknown = (~sure_bg) & (~sure_fg)

    if not sure_fg.any():
        return np.dstack(
            [arr.astype(np.uint8), np.full(arr.shape[:2], 255, dtype=np.uint8)]
        )

    _, idx = ndimage.distance_transform_edt(~sure_fg, return_indices=True)
    f_ref = arr[idx[0], idx[1]]

    b0 = np.array([bg_mean, bg_mean, bg_mean], dtype=np.float32)
    d = arr - b0
    v = f_ref - b0
    alpha_est = np.clip(
        np.sum(d * v, axis=2) / (np.sum(v * v, axis=2) + 1e-6), 0.0, 1.0
    )

    alpha = np.zeros(arr.shape[:2], dtype=np.float32)
    alpha[sure_fg] = 1.0
    alpha[unknown] = alpha_est[unknown]

    a3 = alpha[:, :, None]
    safe_a = np.maximum(a3, 0.1)
    f_raw = np.clip((arr - (1.0 - a3) * b0) / safe_a, 0.0, 255.0)
    blend = np.clip((a3 - 0.35) / 0.55, 0.0, 1.0)
    rgb = arr.copy()
    rgb[unknown] = (blend * f_raw + (1.0 - blend) * f_ref)[unknown]
    rgb[sure_bg] = 0.0

    return np.dstack(
        [
            np.clip(rgb, 0, 255).astype(np.uint8),
            np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8),
        ]
    )


def cutout_checker(img_path: Path) -> np.ndarray:
    """Chroma-decontaminated cutout for light gray/white checkerboard backgrounds
    with soft glow/mist preservation and automatic interior checkerboard hole detection.
    """
    arr = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    r_ch, g_ch, b_ch = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    sat = arr.max(axis=2) - arr.min(axis=2)
    lum = arr.mean(axis=2)

    border = np.concatenate(
        [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0
    )
    sat_b = border.max(axis=1) - border.min(axis=1)
    lum_b = border.mean(axis=1)
    bg_samples = lum_b[(sat_b <= 12) & (lum_b >= 210)]
    has_checker = is_fake_checkerboard_bg(arr)

    if len(bg_samples) >= 50:
        bg_mean = float(np.median(bg_samples))
        bg_low = max(205.0, float(np.percentile(bg_samples, 1)) - 8.0)
        raw_bg_std = float(np.std(bg_samples))
        bg_std = max(2.5, raw_bg_std)
        bg_p15 = float(np.percentile(bg_samples, 15))
        bg_p85 = float(np.percentile(bg_samples, 85))
    else:
        bg_mean, bg_low, raw_bg_std, bg_std = 247.4, 228.0, 4.5, 4.5
        bg_p15, bg_p85 = 242.0, 253.0

    cand_bg = (sat <= 12) & (lum >= bg_low)
    labeled, num = ndimage.label(cand_bg)
    border_labels = set(
        np.unique(
            np.concatenate(
                [labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]]
            )
        )
    ) - {0}
    selected_labels = set(border_labels)

    if has_checker and raw_bg_std >= 1.8 and num > len(border_labels):
        lum_blur = ndimage.uniform_filter(lum, size=9)
        local_dev = np.abs(lum - lum_blur)
        sizes = ndimage.sum(cand_bg, labeled, range(1, num + 1))
        slices = ndimage.find_objects(labeled)
        for cid in range(1, num + 1):
            if cid in border_labels or int(sizes[cid - 1]) < 160:
                continue
            sl = slices[cid - 1]
            if sl is None:
                continue
            sub_m = labeled[sl] == cid
            core = ndimage.binary_erosion(sub_m, iterations=2)
            if core.sum() < 40:
                continue
            sub_lum = lum[sl][core]
            sub_sat = sat[sl][core]
            sub_dev = local_dev[sl][core]
            mean_sat = float(sub_sat.mean())
            mean_lum = float(sub_lum.mean())
            std_lum = float(sub_lum.std())
            mean_dev = float(sub_dev.mean())
            sub_p15 = float(np.percentile(sub_lum, 15))
            sub_p85 = float(np.percentile(sub_lum, 85))
            if (
                mean_sat <= 3.8
                and (bg_mean - 5.0) <= mean_lum <= (bg_mean + 2.0)
                and (bg_p15 - 7.0) <= sub_p15 <= (bg_p15 + 2.5)
                and abs(sub_p85 - bg_p85) <= 4.0
                and (bg_std * 0.45) <= std_lum <= (bg_std * 1.9)
                and mean_dev >= 1.5
            ):
                selected_labels.add(cid)

    bg_seed = np.isin(labeled, list(selected_labels))
    dist_from_bg = ndimage.distance_transform_edt(~bg_seed)

    green_halo_cand = (
        (g_ch >= r_ch - 6)
        & (g_ch >= b_ch + 1)
        & (lum >= 122)
        & (b_ch >= 68)
        & (dist_from_bg <= 85)
    )
    flame_halo_cand = (
        (r_ch >= g_ch - 2)
        & (g_ch >= b_ch - 2)
        & (lum >= 195)
        & (b_ch >= 130)
        & ((r_ch - g_ch) <= 60)
        & (dist_from_bg <= 24)
    )

    halo_passable = bg_seed | green_halo_cand | flame_halo_cand
    halo_lbl, _ = ndimage.label(halo_passable)
    seed_halo_labels = np.unique(halo_lbl[bg_seed])
    seed_halo_labels = seed_halo_labels[seed_halo_labels > 0]
    bg_plus_halo = np.isin(halo_lbl, seed_halo_labels)

    halo_only = bg_plus_halo & (~bg_seed)
    flame_halo_zone = (
        halo_only
        & flame_halo_cand
        & (r_ch > g_ch + 2)
        & ((r_ch - b_ch) > (g_ch - r_ch) * 1.2)
    )
    green_halo_zone = halo_only & (~flame_halo_zone) & (g_ch >= r_ch - 4)

    aa_outer = ndimage.binary_dilation(bg_plus_halo, iterations=3)
    sure_bg = ndimage.binary_erosion(bg_seed, iterations=1)
    sure_fg = ~aa_outer
    unknown = (~sure_bg) & (~sure_fg)

    clean_fg = ndimage.binary_erosion(sure_fg, iterations=2)
    thin_fg = sure_fg & (~ndimage.binary_dilation(clean_fg, iterations=3))
    fg_source = clean_fg | thin_fg
    if not fg_source.any():
        fg_source = sure_fg

    rich_fg = fg_source & ((lum < 175) | (sat > 55))
    if rich_fg.sum() < 100:
        rich_fg = fg_source

    _, idx_std = ndimage.distance_transform_edt(~fg_source, return_indices=True)
    f_nn = arr[idx_std[0], idx_std[1]]

    if green_halo_zone.any():
        _, idx_rich = ndimage.distance_transform_edt(~rich_fg, return_indices=True)
        f_nn_rich = arr[idx_rich[0], idx_rich[1]]
        green_halo_dil = ndimage.binary_dilation(green_halo_zone, iterations=2)
        f_nn[green_halo_dil] = f_nn_rich[green_halo_dil]

    f_ref = np.empty_like(arr)
    for c in range(3):
        f_ref[:, :, c] = ndimage.gaussian_filter(f_nn[:, :, c], sigma=3.0)

    b0 = np.array([bg_mean, bg_mean, bg_mean], dtype=np.float32)
    u = np.array([1.0, 1.0, 1.0], dtype=np.float32) / np.sqrt(3.0)

    d = arr - b0
    v = f_ref - b0
    d_par = np.sum(d * u, axis=2, keepdims=True)
    v_par = np.sum(v * u, axis=2, keepdims=True)
    d_perp = d - d_par * u
    v_perp = v - v_par * u

    w_par = 1.0 / (max(bg_std * 1.7, 6.0) ** 2)
    w_perp = 1.0 / (1.4 ** 2)

    num_a = w_par * (d_par[:, :, 0] * v_par[:, :, 0]) + w_perp * np.sum(
        d_perp * v_perp, axis=2
    )
    den_a = (
        w_par * (v_par[:, :, 0] ** 2) + w_perp * np.sum(v_perp ** 2, axis=2) + 1e-6
    )
    alpha_wls = np.clip(num_a / den_a, 0.0, 1.0)

    rb_diff = np.maximum(r_ch - b_ch, 0.0)
    rg_diff = np.maximum(r_ch - g_ch, 0.0)
    rb_s = ndimage.gaussian_filter(rb_diff, sigma=1.5)
    rg_s = ndimage.gaussian_filter(rg_diff, sigma=1.5)
    ratio = np.clip(rg_s / np.maximum(rb_s, 8.0), 0.12, 0.55)
    g_glow = np.clip(255.0 - 243.0 * ratio, 120.0, 225.0)
    f_flame = np.stack([np.full_like(r_ch, 255.0), g_glow, np.full_like(r_ch, 12.0)], axis=2)
    alpha_flame = np.clip((rb_diff - 3.5) / 243.0, 0.0, 1.0)

    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[sure_fg] = 1.0
    alpha[unknown] = alpha_wls[unknown]

    fw = np.zeros((h, w), dtype=np.float32)
    if flame_halo_zone.any():
        flame_weight = ndimage.gaussian_filter(
            flame_halo_zone.astype(np.float32), sigma=1.2
        )
        fw = np.where(unknown, flame_weight, 0.0)
        alpha = (1.0 - fw) * alpha + fw * alpha_flame

    noise_mask = unknown & (alpha < 0.045) & (sat <= 8)
    alpha[noise_mask] = 0.0

    soft_zone = unknown & (green_halo_zone | flame_halo_zone)
    if soft_zone.any():
        alpha_sm = ndimage.gaussian_filter(alpha, sigma=1.1)
        alpha[soft_zone] = alpha_sm[soft_zone]
    alpha = np.clip(alpha, 0.0, 1.0)

    a3 = alpha[:, :, None]
    safe_a = np.maximum(a3, 0.08)
    f_raw = np.clip((arr - (1.0 - a3) * b0) / safe_a, 0.0, 255.0)

    fw3 = fw[:, :, None]
    f_ref_combined = (1.0 - fw3) * f_ref + fw3 * f_flame
    blend = np.clip((a3 - 0.35) / 0.55, 0.0, 1.0) * (1.0 - 0.65 * fw3)

    rgb_out = arr.copy()
    decontam = blend * f_raw + (1.0 - blend) * f_ref_combined
    rgb_out[unknown] = decontam[unknown]
    rgb_out[sure_bg] = 0.0

    return np.dstack(
        [
            np.clip(rgb_out, 0, 255).astype(np.uint8),
            np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8),
        ]
    )


def _worker_simple(args: tuple[str, str, str, bool]) -> tuple[str, str, str, float]:
    in_path_s, out_path_s, engine, do_trim = args
    t0 = time.perf_counter()
    if engine == "white":
        rgba = cutout_white(Path(in_path_s))
    else:
        rgba = cutout_checker(Path(in_path_s))
    if do_trim:
        rgba = trim_transparent(rgba)
    Image.fromarray(rgba, mode="RGBA").save(out_path_s, optimize=False)
    return engine, in_path_s, out_path_s, time.perf_counter() - t0


def run_ai_batch(
    jobs: list[tuple[Path, Path]],
    model_name: str,
    alpha_matting: bool,
    do_trim: bool,
) -> None:
    from rembg import new_session, remove

    t_load = time.perf_counter()
    session = new_session(model_name)
    print(f"[AI] Loaded model '{model_name}' in {time.perf_counter() - t_load:.2f}s")

    for in_p, out_p in jobs:
        t0 = time.perf_counter()
        with Image.open(in_p) as im:
            res = remove(
                im.convert("RGBA"),
                session=session,
                alpha_matting=alpha_matting,
                post_process_mask=True,
            )
            if do_trim:
                res = Image.fromarray(trim_transparent(np.array(res)), mode="RGBA")
            res.save(out_p, optimize=False)
        print(f"[AI] {in_p.name} -> {out_p} ({time.perf_counter() - t0:.2f}s)")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fast local single/batch image cutout to transparent PNG."
    )
    parser.add_argument("inputs", nargs="+", help="Image file(s) or directory(ies)")
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT_DIR,
        help=f"Output dir (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "ai", "white", "checker"],
        default="auto",
        help="Cutout engine: auto (default), ai (rembg), white (solid white), checker (fake PNG checkerboard)",
    )
    parser.add_argument(
        "--model",
        default="isnet-general-use",
        help="rembg model name (default: isnet-general-use)",
    )
    parser.add_argument(
        "--model-dir",
        default="",
        help="Override U2NET_HOME directory for rembg ONNX models",
    )
    parser.add_argument(
        "--alpha-matting",
        action="store_true",
        help="Enable rembg alpha matting for fine hair (slower)",
    )
    parser.add_argument(
        "--trim", action="store_true", help="Trim outer transparent margins"
    )
    parser.add_argument(
        "--suffix", default="_cutout", help="Filename suffix (default: _cutout)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 2),
        help="Parallel worker processes for white/checker modes",
    )
    args = parser.parse_args()

    if args.model_dir:
        os.environ["U2NET_HOME"] = args.model_dir

    files = collect_inputs(args.inputs)
    if not files:
        print("No valid image files found.", file=sys.stderr)
        return 1

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_total = time.perf_counter()
    simple_jobs: list[tuple[str, Path, Path]] = []
    ai_jobs: list[tuple[Path, Path]] = []

    for f in files:
        out_p = out_dir / f"{f.stem}{args.suffix}.png"
        if args.mode == "white":
            simple_jobs.append(("white", f, out_p))
        elif args.mode == "checker":
            simple_jobs.append(("checker", f, out_p))
        elif args.mode == "ai":
            ai_jobs.append((f, out_p))
        else:
            with Image.open(f) as im:
                arr = np.array(im.convert("RGB"), dtype=np.float32)
            if is_fake_checkerboard_bg(arr):
                simple_jobs.append(("checker", f, out_p))
            elif is_solid_white_bg(arr):
                simple_jobs.append(("white", f, out_p))
            else:
                ai_jobs.append((f, out_p))

    if simple_jobs:
        if len(simple_jobs) == 1 or args.workers <= 1:
            for eng, in_p, out_p in simple_jobs:
                _, _, out_s, dt = _worker_simple((str(in_p), str(out_p), eng, args.trim))
                print(f"[{eng.upper()}] {in_p.name} -> {out_s} ({dt:.2f}s)")
        else:
            with ProcessPoolExecutor(
                max_workers=min(args.workers, len(simple_jobs))
            ) as ex:
                futs = [
                    ex.submit(_worker_simple, (str(in_p), str(out_p), eng, args.trim))
                    for eng, in_p, out_p in simple_jobs
                ]
                for fut in as_completed(futs):
                    eng, in_s, out_s, dt = fut.result()
                    print(f"[{eng.upper()}] {Path(in_s).name} -> {out_s} ({dt:.2f}s)")

    if ai_jobs:
        run_ai_batch(ai_jobs, args.model, args.alpha_matting, args.trim)

    print(
        f"Done: {len(files)} image(s) processed in {time.perf_counter() - t_total:.2f}s -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
