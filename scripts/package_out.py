# -*- coding: utf-8 -*-
"""交付打包：规范命名、sRGB、尺寸、JPEG 质量、EXIF 清理、精选挑片。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def quality_score(rgb, faces):
    """挑片打分：清晰度为主，兼顾人脸占比与曝光是否离谱。"""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    score = np.log1p(sharp) * 10.0
    if faces:
        f = faces[0]
        ratio = f["w"] / rgb.shape[1]
        score += min(18.0, ratio * 120)
        Y = C.luma(rgb.astype(np.float32) / 255.0)
        m = C.face_mask(rgb.shape, faces, 0.0) > 0
        fl = float(np.median(Y[m])) if m.any() else 0.5
        score -= abs(fl - 0.60) * 40.0            # 曝光越偏扣越多
    else:
        score -= 20.0
    if face_score_bad(rgb, faces):
        score -= 25.0
    return round(float(score), 2)


def face_score_bad(rgb, faces):
    if not faces:
        return True
    Y = C.luma(rgb.astype(np.float32) / 255.0)
    m = C.face_mask(rgb.shape, faces, 0.0) > 0
    if not m.any():
        return True
    return float(np.median(Y[m])) < 0.16


def main():
    ap = argparse.ArgumentParser(description="交付打包与精选")
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--prefix", default="", help="命名前缀，如 20261208_AI培训")
    ap.add_argument("--pick", type=int, default=0, help="精选前 N 张，0=不挑片")
    ap.add_argument("--long-edge", type=int, default=3200)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--manifest", default=None, help="清单 CSV 路径")
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    files = sorted([
        os.path.join(args.src, f) for f in os.listdir(args.src)
        if os.path.splitext(f)[1].lower() in EXTS
    ])
    if not files:
        print("没有可打包的图片", file=sys.stderr)
        return

    scored = []
    for f in files:
        rgb = C.read_image(f)
        faces = C.detect_faces(rgb)
        scored.append((quality_score(rgb, faces), f, rgb, faces))
    scored.sort(key=lambda x: x[0], reverse=True)

    prefix = args.prefix or "照片"
    manifest = []
    for i, (score, f, rgb, faces) in enumerate(scored, 1):
        new = f"{prefix}_{i:03d}.jpg"
        out_path = os.path.join(args.dst, new)
        C.save_image(rgb, out_path, quality=args.quality, long_edge=args.long_edge)
        manifest.append({
            "序号": i, "新文件名": new, "原文件名": os.path.basename(f),
            "评分": score, "人脸数": len(faces),
            "尺寸": f"{rgb.shape[1]}x{rgb.shape[0]}",
            "选中": "是" if (args.pick and i <= args.pick) else ("否" if args.pick else "全部"),
        })
        print(f"[{i}/{len(scored)}] {os.path.basename(f)} -> {new}  评分 {score}")

    csv_path = args.manifest or os.path.join(args.dst, "_交付清单.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)
    print(json.dumps({"packed": len(manifest), "picked": args.pick,
                      "manifest": csv_path}, ensure_ascii=False))


if __name__ == "__main__":
    main()