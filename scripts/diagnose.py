# -*- coding: utf-8 -*-
"""体检分诊：批量测曝光/偏色/噪点/清晰度/人脸/屏幕区，给出执行路径。

产出 diagnosis.csv（逐张指标）与 plan.json（分诊结果 + 预设建议）。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

CSV_FIELDS = [
    "file", "size", "faces", "face_ratio", "route", "suggest_preset", "tags",
    "mean_luma", "face_luma", "backlit_ratio", "clip_hi", "clip_lo",
    "kelvin", "noise", "blur", "face_sharp", "screen_ratio",
    "skin_L", "skin_a", "skin_b",
]


def suggest_preset(m, tags):
    """按病灶给预设建议：先保命（P0），再谈风格。"""
    if "人脸模糊" in tags or "整体模糊" in tags:
        return "P0"
    if "人脸欠曝" in tags and m["face_luma"] is not None and m["face_luma"] < 0.18:
        return "P0"
    if abs(m["kelvin"] - 5500) > 2200:
        return "P0"
    if "逆光" in tags or "高光溢出" in tags:
        return "P0" if m["backlit_ratio"] > 3.0 else "P1"
    return "P1"


def diagnose_one(path):
    rgb = C.read_image(path)
    faces = C.detect_faces(rgb)
    m = C.measure(rgb, faces)
    rt, tags = C.route(m)
    noise = C.estimate_noise(rgb)
    row = {
        "file": os.path.basename(path),
        "size": f"{m['width']}x{m['height']}",
        "faces": m["faces"],
        "face_ratio": m["face_ratio"],
        "route": rt,
        "suggest_preset": suggest_preset(m, tags),
        "tags": "|".join(tags),
        "mean_luma": m["mean_luma"],
        "face_luma": m["face_luma"],
        "backlit_ratio": m["backlit_ratio"],
        "clip_hi": m["clip_hi"],
        "clip_lo": m["clip_lo"],
        "kelvin": m["kelvin"],
        "noise": noise,
        "blur": m["blur"],
        "face_sharp": m["face_sharp"],
        "screen_ratio": m["screen_ratio"],
        "skin_L": (m["skin_lab"] or {}).get("L"),
        "skin_a": (m["skin_lab"] or {}).get("a"),
        "skin_b": (m["skin_lab"] or {}).get("b"),
    }
    return row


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
    ap = argparse.ArgumentParser(description="现场照片批量体检与分诊")
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="out", default=".", help="CSV/JSON 输出目录")
    ap.add_argument("--name", default="diagnosis")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    files = list(iter_images(args.src))
    rows = []
    for i, f in enumerate(files, 1):
        try:
            rows.append(diagnose_one(f))
            print(f"[{i}/{len(files)}] {os.path.basename(f)}  {rows[-1]['route']}  "
                  f"{rows[-1]['tags'] or '-'}")
        except Exception as e:
            print(f"[{i}/{len(files)}] FAILED {f}: {e}", file=sys.stderr)

    csv_path = os.path.join(args.out, f"{args.name}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    groups = {"fast": [], "standard": [], "heavy": [], "scrap": []}
    for r in rows:
        groups.setdefault(r["route"], []).append(r["file"])
    plan = {
        "total": len(rows),
        "groups": groups,
        "preset_hint": {k: sorted({r["suggest_preset"] for r in rows if r["route"] == k})
                        for k in groups},
        "need_crop": [r["file"] for r in rows
                      if isinstance(r.get("face_ratio"), (int, float)) and 0 < r["face_ratio"] < 0.05],
        "with_screen": [r["file"] for r in rows if (r.get("screen_ratio") or 0) > 0.12],
    }
    with open(os.path.join(args.out, f"{args.name}_plan.json"), "w", encoding="utf-8") as fh:
        json.dump(plan, fh, ensure_ascii=False, indent=2)

    print(json.dumps({"csv": csv_path, "total": len(rows),
                      "routes": {k: len(v) for k, v in groups.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()