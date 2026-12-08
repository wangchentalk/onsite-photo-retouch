# -*- coding: utf-8 -*-
"""一键流水线：体检 → 裁剪 → 调色 → 打包 → 对比报告 → 生成 AI 补修工单。

用法：
    python run_all.py --in <收件目录> --out <交付目录> [--preset auto] [--crop keep]
                      [--mode standard] [--title 培训名] [--pick 0]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import auto_edit
import diagnose as dg
import make_compare
import smart_crop

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def process_one(src, dst, preset, crop_ratio, do_crop=True, long_edge=3200):
    rgb = C.read_image(src)
    faces = C.detect_faces(rgb)
    info = {}
    if do_crop:
        warn = None
        ang = 0.0
        if faces:
            rgb, faces, ang, warn, rect = smart_crop.level(rgb, faces)
            if rect is not None:
                vx0, vy0, vx1, vy1 = rect
                rgb = rgb[vy0:vy1, vx0:vx1]
                faces = smart_crop._offset_faces(faces, vx0, vy0)
        H, W = rgb.shape[:2]
        x0, y0, x1, y1, cinfo = smart_crop.plan_crop(W, H, faces,
                                                     smart_crop.RATIOS.get(crop_ratio))
        rgb = rgb[y0:y1, x0:x1]
        info.update({"crop": [x0, y0, x1, y1], "level_angle": ang,
                     "warn": warn, "crop_reason": cinfo["reason"]})
        faces = C.detect_faces(rgb)          # 裁后重检，人脸坐标与最终图一致
    out, log = auto_edit.apply_preset(rgb, preset, 1.0, faces)
    C.save_image(out, dst, quality=92, long_edge=long_edge)
    info.update(log)
    return info


def main():
    ap = argparse.ArgumentParser(description="现场照片精修一键流水线")
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--preset", default="auto", choices=["auto", "P0", "P1", "P2", "P3"])
    ap.add_argument("--crop", default="keep",
                    choices=list(smart_crop.RATIOS.keys()))
    ap.add_argument("--mode", default="standard", choices=["fast", "standard", "fine"])
    ap.add_argument("--title", default="培训现场")
    ap.add_argument("--pick", type=int, default=0)
    ap.add_argument("--no-crop", action="store_true")
    args = ap.parse_args()

    dirs = {k: os.path.join(args.dst, k) for k in
            ("01_精选", "02_精修", "03_对比", "04_废片归档")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    files = sorted([os.path.join(args.src, f) for f in os.listdir(args.src)
                    if os.path.splitext(f)[1].lower() in EXTS])
    if not files:
        print(json.dumps({"error": "输入目录没有图片"}, ensure_ascii=False))
        return

    rows, ai_tasks = [], []
    t_all = time.time()
    for i, f in enumerate(files, 1):
        name = os.path.basename(f)
        row = dg.diagnose_one(f)
        preset = row["suggest_preset"] if args.preset == "auto" else args.preset
        if args.mode == "fast":
            preset = "P1" if preset == "P0" else preset
        row["used_preset"] = preset

        if row["route"] == "scrap":
            shutil.copy2(f, os.path.join(dirs["04_废片归档"], name))
            row["action"] = "废片归档"
            rows.append(row)
            print(f"[{i}/{len(files)}] {name}  废片归档")
            continue

        dst = os.path.join(dirs["02_精修"], name)
        do_crop = (not args.no_crop) and args.mode != "fast"
        try:
            info = process_one(f, dst, preset, args.crop, do_crop,
                               long_edge=2400 if args.mode == "fast" else 3200)
            row["action"] = "已精修"
            row["crop"] = info.get("crop")
            row["level_angle"] = info.get("level_angle")
            row["exposure_gain"] = info.get("exposure_gain")
            row["crop_reason"] = info.get("crop_reason")
            if info.get("warn"):
                row["warn"] = info["warn"]
            if args.mode != "fast" and row["route"] in ("heavy",) :
                ai_tasks.append({
                    "文件": name,
                    "病灶": row["tags"],
                    "建议动作": "重打光 + 背景清理（见 references/ai-edit-prompts.md）",
                })
        except Exception as e:
            row["action"] = f"失败：{e}"
            print(f"[{i}/{len(files)}] {name} 失败：{e}", file=sys.stderr)
        rows.append(row)
        print(f"[{i}/{len(files)}] {name}  {preset}  {row['route']}  {row['tags'] or '-'}")

    # 体检表
    with open(os.path.join(args.dst, "diagnosis.csv"), "w", newline="",
              encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=dg.CSV_FIELDS + ["used_preset", "action", "crop",
                                                           "crop_reason", "level_angle",
                                                           "exposure_gain", "warn"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # AI 补修工单
    if ai_tasks:
        with open(os.path.join(args.dst, "需AI补修.csv"), "w", newline="",
                  encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=["文件", "病灶", "建议动作"])
            w.writeheader()
            w.writerows(ai_tasks)

    # 对比图与报告
    pairs = 0
    try:
        names = sorted(os.listdir(dirs["02_精修"]))
        for n in names:
            before = C.read_image(os.path.join(args.src, n))
            after = C.read_image(os.path.join(dirs["02_精修"], n))
            make_compare.make_pair(before, after,
                                   os.path.join(dirs["03_对比"], "pair_" + os.path.splitext(n)[0] + ".jpg"))
            if args.mode == "fine":
                make_compare.make_face_check(
                    after, os.path.join(dirs["03_对比"], "faces",
                                        os.path.splitext(n)[0] + "_face.jpg"))
            pairs += 1
        make_compare.make_grid([os.path.join(dirs["02_精修"], n) for n in names],
                               os.path.join(dirs["03_对比"], "九宫格总览.jpg"))
    except Exception as e:
        print(f"对比图生成失败：{e}", file=sys.stderr)

    # 精选（按评分取前 N，复制为易读名）
    if args.pick:
        import package_out
        scored = []
        for n in sorted(os.listdir(dirs["02_精修"])):
            p = os.path.join(dirs["02_精修"], n)
            rgb = C.read_image(p)
            scored.append((package_out.quality_score(rgb, C.detect_faces(rgb)), p))
        scored.sort(reverse=True)
        for i, (_, p) in enumerate(scored[:args.pick], 1):
            shutil.copy2(p, os.path.join(dirs["01_精选"], f"{args.title}_{i:03d}.jpg"))

    # HTML 报告
    stats = {"张数": len(rows),
             "废片": sum(1 for r in rows if r.get("action") == "废片归档"),
             "待AI": len(ai_tasks),
             "耗时": f"{round(time.time() - t_all, 1)}s"}
    html_rows = []
    for r in rows:
        if r.get("action") != "已精修":
            continue
        n = r["file"]
        html_rows.append({
            "name": n,
            "before_rel": os.path.relpath(os.path.join(args.src, n), args.dst).replace("\\", "/"),
            "after_rel": os.path.relpath(os.path.join(dirs["02_精修"], n), args.dst).replace("\\", "/"),
            "chips": " · ".join(x for x in [r.get("tags", ""), f"{r.get('kelvin','')}K"] if x),
        })
    make_compare.build_html(html_rows, os.path.join(args.dst, "精修报告.html"),
                            args.title, args.preset, stats)

    print(json.dumps({
        "total": len(rows),
        "edited": sum(1 for r in rows if r.get("action") == "已精修"),
        "scrap": sum(1 for r in rows if r.get("action") == "废片归档"),
        "ai_tasks": len(ai_tasks),
        "pairs": pairs,
        "seconds": round(time.time() - t_all, 1),
        "out": args.dst,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()