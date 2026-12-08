# -*- coding: utf-8 -*-
"""确定性修图：预设驱动的曝光 / 影调 / 白平衡 / 肤色 / 降噪 / 锐化 / 暗角。

原则：只动光、色、质感，不动人脸结构、不生成内容。
用法：
    python auto_edit.py --in <目录或文件> --out <输出目录> --preset P1 [--strength 1.0]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C


def _clip01(x):
    return np.clip(x, 0.0, 1.0)


def _scene_gain_cap(Y, limit):
    """场景兜底：画面本来不暗就不许大幅提亮，避免"正常片被拉爆"。"""
    med = float(np.median(Y))
    if med > 0.42:
        return min(limit[1], 1.45)
    if med > 0.32:
        return min(limit[1], 1.85)
    return limit[1]


def adjust_exposure(img, target_face, target_scene, limit, faces):
    """按人脸亮度定曝光（逆光时只看脸），无人脸时退回画面中位亮度。"""
    Y = C.luma(img)
    if faces:
        m = C.face_mask(img.shape, faces, 0.0) > 0
        cur = float(np.median(Y[m])) if m.any() else float(np.median(Y))
        target = target_face
    else:
        cur = float(np.median(Y))
        target = target_scene
    if cur <= 1e-3:
        return img, 0.0
    gain = (target / cur) ** 2.0
    gain = float(np.clip(gain, limit[0], _scene_gain_cap(Y, limit)))
    # 高光保护：已经有成片死白时收着提亮
    clip_hi = float((Y > 0.97).mean())
    if clip_hi > 0.02:
        gain = 1.0 + (gain - 1.0) * float(np.clip(1.0 - clip_hi * 4.0, 0.35, 1.0))
    if abs(gain - 1.0) < 0.02:
        return img, 0.0
    lin = C.srgb_to_linear(img) * gain
    return _clip01(C.linear_to_srgb(lin)), gain


def apply_tone(img, shadow, highlight, contrast):
    """影调：提阴影、压高光、S 曲线，按亮度比例回写颜色，避免偏色。"""
    Y = C.luma(img)
    Yp = Y.copy()
    Yp = Yp + shadow * np.power(1.0 - Yp, 2.2)        # 阴影抬升
    Yp = Yp - highlight * np.power(Yp, 3.0)            # 高光回收
    Yp = Yp + contrast * (Yp - 0.5) * (1.0 - np.abs(Yp - 0.5) * 1.6)  # 中间调对比
    ratio = np.clip(Yp / np.maximum(Y, 1e-4), 0.55, 1.75)
    return _clip01(img * ratio[..., None])


def skin_neutralize(img, faces, strength, target=(15.0, 20.0)):
    """肤色锚定白平衡：把人脸 Lab 的 a/b 拉回正常肤色区间，只作用于肤色区。

    比灰点法更稳：现场常有木质桌面、暖灯、蓝幕，全局灰点会被带跑。
    """
    m = C.skin_mask(img, faces, 0.12)
    w = m > 0.35
    if w.sum() < 120:
        return img
    lab = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    a = float(lab[..., 1][w].mean()) - 128.0
    b = float(lab[..., 2][w].mean()) - 128.0
    da = float(np.clip((target[0] - a) * 0.55 * strength, -8, 8))
    db = float(np.clip((target[1] - b) * 0.55 * strength, -8, 8))
    if abs(da) < 0.3 and abs(db) < 0.3:
        return img
    lab[..., 1] = np.clip(lab[..., 1] + da, 0, 255)
    lab[..., 2] = np.clip(lab[..., 2] + db, 0, 255)
    shifted = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
    return _clip01(shifted * m[..., None] + img * (1 - m[..., None]))


def balance_white(img, strength, limit, faces=None):
    """白平衡：高光中性锚做全局校正 + 肤色锚定做局部校正。"""
    Y = C.luma(img)
    hi = float(np.percentile(Y, 92))
    mx = img.max(2)
    mn = img.min(2)
    sat = (mx - mn) / np.maximum(mx, 1e-4)
    mask = (Y >= hi) & (Y < 0.99) & (sat < 0.35)
    gains = np.ones(3, np.float32)
    if mask.sum() > 300:
        mean = img[mask].mean(0)
        if mean.min() > 1e-4:
            gains = np.array([mean[1] / mean[0], 1.0, mean[1] / mean[2]], np.float32)
            gains = np.clip(gains, limit[0], limit[1])
            gains = 1.0 + (gains - 1.0) * float(strength) * 0.8
    out = _clip01(img * gains)
    if faces:
        # 两遍收敛：全局白平衡按高光锚定，人脸区常常还差一截，单遍只能拉回一半
        for _ in range(2):
            out = skin_neutralize(out, faces, strength)
    return out, [round(float(g), 3) for g in gains]


def tune_skin(img, faces, light=1.0, sat=1.0, warmth_k=0):
    """只在人脸范围内微调肤色明度/饱和，并做轻微冷暖偏移。"""
    if not faces:
        return img
    m = C.skin_mask(img, faces, 0.18)
    if m.max() <= 0:
        return img
    hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 2] = np.clip(hsv[..., 2] * (1.0 + (light - 1.0) * m), 0, 255)
    hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + (sat - 1.0) * m), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
    if warmth_k:
        # 用红/蓝通道比值近似色温偏移，作用范围限肤色
        t = np.clip(warmth_k / 5000.0, -0.12, 0.12)
        out[..., 0] = np.clip(out[..., 0] * (1.0 + t * m), 0, 1)
        out[..., 2] = np.clip(out[..., 2] * (1.0 - t * 0.8 * m), 0, 1)
    return np.where(m[..., None] > 0.01, out, img)


def adjust_saturation(img, factor, protect=0.85):
    """饱和度微调，已高饱区域少动，防止色块溢出。"""
    if abs(factor - 1.0) < 0.01:
        return img
    hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    s = hsv[..., 1] / 255.0
    k = 1.0 + (factor - 1.0) * np.clip((protect - s) / max(protect, 1e-3), 0.0, 1.0)
    hsv[..., 1] = np.clip(hsv[..., 1] * k, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0


def denoise(img, strength, noise_sigma=8.0):
    """噪声自适应降噪：半分辨率双边滤波 + 色度单独柔化，保边不糊脸。"""
    if strength <= 0.01:
        return img
    h, w = img.shape[:2]
    scale = 0.5 if max(h, w) > 1400 else 1.0
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    d = 5 if noise_sigma < 2.5 else (11 if noise_sigma < 6 else 13)
    sigma_color = float(np.clip(12.0 + 11.0 * noise_sigma, 12.0, 110.0))
    smooth = cv2.bilateralFilter(
        (small * 255).astype(np.uint8), d, sigma_color, max(5, d)
    ).astype(np.float32) / 255.0
    smooth = cv2.resize(smooth, (w, h), interpolation=cv2.INTER_LINEAR)
    k = float(np.clip(0.42 + 0.62 * float(np.clip(strength, 0, 1)), 0, 0.95))
    out = _clip01(img * (1 - k) + smooth * k)

    # 色度降噪：压掉彩色噪点与斑驳，亮度细节保留
    ck = float(np.clip(strength * 0.90, 0, 0.92))
    if ck > 0.02:
        ycc = cv2.cvtColor((out * 255).astype(np.uint8), cv2.COLOR_RGB2YCrCb).astype(np.float32)
        chroma = cv2.GaussianBlur(ycc[..., 1:3], (0, 0), 3.0)
        ycc[..., 1:3] = ycc[..., 1:3] * (1 - ck) + chroma * ck
        out = cv2.cvtColor(np.clip(ycc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB).astype(np.float32) / 255.0
    return out


def sharpen(img, amount, radius):
    """亮度通道 USM，限制光晕范围，避免白边与噪点放大。"""
    if amount <= 0.01:
        return img
    Y = C.luma(img)
    blur = cv2.GaussianBlur(Y, (0, 0), float(radius))
    detail = np.clip(Y - blur, -0.09, 0.09)
    Yp = Y + amount * detail
    ratio = np.clip(Yp / np.maximum(Y, 1e-4), 0.72, 1.38)
    return _clip01(img * ratio[..., None])


def vignette(img, strength):
    if strength <= 0.005:
        return img
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w / 2.0) / (w / 2.0)
    ny = (yy - h / 2.0) / (h / 2.0)
    r = np.sqrt(nx ** 2 + ny ** 2) / np.sqrt(2.0)
    mask = np.clip(1.0 - strength * np.power(r, 2.4), 0.0, 1.0)
    return _clip01(img * mask[..., None])


def add_grain(img, amount, seed=7):
    if amount <= 0.0005:
        return img
    rng = np.random.default_rng(seed)
    n = rng.normal(0.0, amount, img.shape[:2]).astype(np.float32)
    # 颗粒只作用于中间调，暗部高光保持干净
    Y = C.luma(img)
    w = np.clip(1.0 - np.abs(Y - 0.5) * 1.6, 0.0, 1.0)
    return _clip01(img + (n * w)[..., None])


def apply_preset(rgb, preset_key="P1", strength=1.0, faces=None, overrides=None):
    """主修图流程。返回 (输出图, 实际参数记录)。"""
    p = dict(C.PRESETS[preset_key])
    p.update(overrides or {})
    s = float(strength)
    log = {"preset": preset_key, "preset_name": p["name"], "strength": s}

    rgb = rgb.astype(np.float32) / 255.0

    img, gain = adjust_exposure(rgb, p["target_face"], p["target_scene"],
                               p["exposure_limit"], faces)
    log["exposure_gain"] = round(gain, 3)

    noise = C.estimate_noise(rgb)
    nf = float(np.clip(noise / 2.0, 0.50, 3.0))       # 噪声系数，1.0 ≈ 干净片
    log["noise_sigma"] = noise

    img = apply_tone(img, p["shadow_lift"] * s, p["highlight_pull"] * s, p["contrast"] * s)
    img, wb = balance_white(img, p["wb_strength"] * s, p["wb_limit"])
    log["wb_gain"] = wb

    img = tune_skin(img, faces, 1.0 + (p["skin_light"] - 1.0) * s,
                    1.0 + (p["skin_sat"] - 1.0) * s, p["warmth"] * s)
    img = adjust_saturation(img, 1.0 + (p["saturation"] - 1.0) * s)
    img = denoise(img, min(1.0, p["denoise"] * s * nf), noise)
    # 噪声越大越少锐化，避免把颗粒一起提亮
    sharp = p["sharpen_amount"] * s / (1.0 + 0.45 * max(0.0, nf - 1.0))
    img = sharpen(img, max(0.30, sharp), p["sharpen_radius"])
    img = vignette(img, p["vignette"] * s)
    img = add_grain(img, p["grain"] * s)

    return (np.clip(img, 0, 1) * 255.0 + 0.5).astype(np.uint8), log


def process_file(src, dst, preset="P1", strength=1.0, long_edge=3200, quality=92):
    t0 = time.time()
    rgb = C.read_image(src)
    faces = C.detect_faces(rgb)
    out, log = apply_preset(rgb, preset, strength, faces)
    C.save_image(out, dst, quality=quality, long_edge=long_edge)
    log.update(
        {
            "src": os.path.basename(src),
            "dst": os.path.basename(dst),
            "faces": len(faces),
            "size": f"{rgb.shape[1]}x{rgb.shape[0]}",
            "seconds": round(time.time() - t0, 2),
        }
    )
    return log


def iter_images(path):
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    if os.path.isfile(path):
        yield path
        return
    for root, _, files in os.walk(path):
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() in exts:
                yield os.path.join(root, f)


def main():
    ap = argparse.ArgumentParser(description="预设驱动的一键修图")
    ap.add_argument("--in", dest="src", required=True, help="输入目录或单张图片")
    ap.add_argument("--out", dest="dst", required=True, help="输出目录")
    ap.add_argument("--preset", default="P1", choices=list(C.PRESETS.keys()))
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--long-edge", type=int, default=3200)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--report", default=None, help="修图记录 CSV 输出路径")
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    logs = []
    files = list(iter_images(args.src))
    for i, f in enumerate(files, 1):
        dst = os.path.join(args.dst, os.path.splitext(os.path.basename(f))[0] + ".jpg")
        try:
            logs.append(process_file(f, dst, args.preset, args.strength, args.long_edge, args.quality))
            print(f"[{i}/{len(files)}] {os.path.basename(f)} -> {os.path.basename(dst)} "
                  f"({logs[-1]['seconds']}s)")
        except Exception as e:
            print(f"[{i}/{len(files)}] FAILED {f}: {e}", file=sys.stderr)

    if args.report:
        keys = ["src", "dst", "preset", "preset_name", "strength", "faces", "size",
                "exposure_gain", "wb_gain", "seconds"]
        with open(args.report, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(logs)
    print(json.dumps({"count": len(logs), "preset": args.preset}, ensure_ascii=False))


if __name__ == "__main__":
    main()