# -*- coding: utf-8 -*-
"""交付物料：前后对比图、人脸 200% 校验图、九宫格总览、批次 HTML 报告。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def read_bgr(path):
    data = np.fromfile(path, np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_bgr(path, img, quality=90):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        buf.tofile(path)


def fit_h(img, h):
    s = h / float(img.shape[0])
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), h), interpolation=cv2.INTER_AREA)


def make_pair(before_rgb, after_rgb, out_path, cell_h=760, label=True):
    """左原图右精修，等高拼接，带中文标签。输入/输出统一按 RGB 处理。"""
    a = fit_h(before_rgb, cell_h)
    b = fit_h(after_rgb, cell_h)
    gap = 8
    canvas = np.full((cell_h, a.shape[1] + b.shape[1] + gap, 3), 245, np.uint8)
    canvas[:, :a.shape[1]] = a
    canvas[:, a.shape[1] + gap:] = b
    pil = Image.fromarray(canvas)
    d = ImageDraw.Draw(pil)
    if label:
        font = C.load_font(max(16, cell_h // 30))
        for x, txt, color in ((14, "原图", (255, 80, 80)), (a.shape[1] + gap + 14, "精修", (60, 200, 90))):
            d.rectangle([x - 6, 10, x + 6 + font.getlength(txt), 46], fill=(0, 0, 0))
            d.text((x, 18), txt, font=font, fill=color)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    pil.convert("RGB").save(out_path, "JPEG", quality=90)
    return canvas.shape


def make_face_check(after_rgb, out_path, size=300):
    """人脸 200% 局部校验图：看五官是否被改动、皮肤是否糊。"""
    faces = C.detect_faces(after_rgb)
    if not faces:
        return False
    f = faces[0]
    h, w = after_rgb.shape[:2]
    cx, cy = f["cx"], f["cy"]
    half = max(f["w"], f["h"]) * 1.15
    x0 = int(max(0, cx - half)); x1 = int(min(w, cx + half))
    y0 = int(max(0, cy - half * 1.15)); y1 = int(min(h, cy + half * 1.15))
    crop = after_rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return False
    crop = cv2.resize(crop, (size, size), interpolation=cv2.INTER_CUBIC)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    Image.fromarray(crop).save(out_path, "JPEG", quality=92)
    return True


def make_grid(after_paths, out_path, cols=3, cell=520):
    """九宫格总览（取前 9 张）。"""
    sel = after_paths[:cols * cols]
    if not sel:
        return None
    tiles = []
    for p in sel:
        im = read_bgr(p)
        if im is None:
            continue
        h, w = im.shape[:2]
        s = min(w, h)
        im = im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
        tiles.append(cv2.resize(im, (cell, cell), interpolation=cv2.INTER_AREA))
    while len(tiles) < cols * cols:
        tiles.append(np.full((cell, cell, 3), 255, np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    grid = np.vstack(rows)
    write_bgr(out_path, grid, 88)
    return grid.shape


def build_html(rows, out_html, title, preset, stats):
    cards = []
    for r in rows:
        cards.append(f"""
    <div class="card">
      <div class="cmp">
        <img class="base" src="{r['after_rel']}" alt="精修">
        <img class="top" src="{r['before_rel']}" alt="原图">
        <span class="tag l">原图</span><span class="tag r">精修</span>
        <input class="slider" type="range" min="0" max="100" value="50">
      </div>
      <div class="meta"><b>{r['name']}</b>
        <span class="chips">{r['chips']}</span>
      </div>
    </div>""")

    s = " · ".join(f"{k} {v}" for k, v in stats.items())
    html = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · 精修报告</title>
<style>
 :root{{--ink:#14161a;--sub:#6b7280;--line:#e6e8ec;--bg:#f7f8fa;}}
 *{{box-sizing:border-box}}
 body{{margin:0;background:var(--bg);color:var(--ink);
   font:-apple-system,"Segoe UI","Microsoft YaHei",sans-serif}}
 header{{padding:44px 32px 26px;background:#fff;border-bottom:1px solid var(--line)}}
 h1{{margin:0 0 8px;font-size:26px;letter-spacing:.4px}}
 .sub{{color:var(--sub);font-size:14px}}
 .grid{{columns:3;column-gap:22px;padding:26px 32px 48px;max-width:1560px;margin:0 auto}}
 @media(max-width:1180px){{.grid{{columns:2}}}}
 @media(max-width:760px){{.grid{{columns:1}}}}
 .card{{background:#fff;border:1px solid var(--line);border-radius:14px;
   overflow:hidden;break-inside:avoid;margin:0 0 22px}}
 .cmp{{position:relative;line-height:0;background:#000}}
 .cmp img{{display:block;width:100%;height:auto}}
 .cmp .top{{position:absolute;inset:0;clip-path:inset(0 50% 0 0)}}
 .tag{{position:absolute;top:10px;font-size:12px;line-height:1.6;padding:3px 8px;
   border-radius:6px;background:rgba(0,0,0,.62);color:#fff}}
 .tag.l{{left:10px}} .tag.r{{right:10px}}
 .slider{{position:absolute;left:0;right:0;bottom:6px;width:100%;margin:0;
   height:22px;accent-color:#fff;opacity:.9}}
 .meta{{padding:12px 14px;font-size:13px;display:flex;justify-content:space-between;
   gap:10px;align-items:center;line-height:1.5}}
 .chips{{color:var(--sub);font-size:12px;text-align:right}}
 footer{{padding:0 32px 48px;color:var(--sub);font-size:12px;line-height:1.8}}
</style></head><body>
<header>
  <h1>{title} · 现场照片精修报告</h1>
  <div class="sub">预设 {preset} · {s}</div>
</header>
<div class="grid">{''.join(cards)}</div>
<footer>拖动每张图下方的滑块即可对比原图与精修。全程只调整曝光、色温、肤色、噪点、锐化与构图，
未对任何人的五官、身材、背景事实做生成式改写。</footer>
<script>
document.querySelectorAll('.cmp').forEach(function(box){{
  var sl=box.querySelector('.slider'), top=box.querySelector('.top');
  function upd(){{top.style.clipPath='inset(0 '+(100-sl.value)+'% 0 0)';}}
  sl.addEventListener('input',upd); upd();
}});
</script>
</body></html>"""
    with open(out_html, "w", encoding="utf-8") as fh:
        fh.write(html)
    return out_html


def main():
    ap = argparse.ArgumentParser(description="生成前后对比、九宫格与 HTML 报告")
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--out", required=True, help="对比图输出目录")
    ap.add_argument("--html", default=None, help="HTML 报告路径")
    ap.add_argument("--title", default="培训现场")
    ap.add_argument("--preset", default="P1")
    ap.add_argument("--diag", default=None, help="diagnosis.csv 路径（可选，用于报告统计）")
    ap.add_argument("--face-check", action="store_true", help="同时输出人脸 200%% 校验图")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    names = sorted([n for n in os.listdir(args.after) if os.path.splitext(n)[1].lower() in EXTS])
    diag = {}
    if args.diag and os.path.exists(args.diag):
        with open(args.diag, encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                diag[os.path.splitext(row["file"])[0]] = row

    rows, after_paths = [], []
    face_dir = os.path.join(args.out, "faces")
    for n in names:
        a_p = os.path.join(args.before, n)
        b_p = os.path.join(args.after, n)
        if not os.path.exists(a_p):
            continue
        before = C.read_image(a_p)
        after = C.read_image(b_p)
        if before is None or after is None:
            continue
        out_jpg = os.path.join(args.out, "pair_" + os.path.splitext(n)[0] + ".jpg")
        make_pair(before, after, out_jpg)
        after_paths.append(b_p)

        key = os.path.splitext(n)[0]
        d = diag.get(key, {})
        chips = []
        if d.get("tags"):
            chips += d["tags"].split("|")
        if d.get("noise"):
            chips.append(f"噪声 {d['noise']}")
        if d.get("kelvin"):
            chips.append(f"{d['kelvin']}K")

        if args.face_check:
            os.makedirs(face_dir, exist_ok=True)
            make_face_check(C.read_image(b_p), os.path.join(face_dir, key + "_face.jpg"))

        rows.append({
            "name": n,
            "before_rel": os.path.relpath(a_p, os.path.dirname(args.html or args.out))
                          .replace("\\", "/"),
            "after_rel": os.path.relpath(b_p, os.path.dirname(args.html or args.out))
                         .replace("\\", "/"),
            "chips": " · ".join(chips),
        })

    grid_path = os.path.join(args.out, "九宫格总览.jpg")
    make_grid(after_paths, grid_path)

    stats = {"数量": len(rows), "预设": args.preset}
    if diag:
        routes = {}
        for d in diag.values():
            routes[d.get("route", "-")] = routes.get(d.get("route", "-"), 0) + 1
        stats["分诊"] = " / ".join(f"{k}{v}" for k, v in routes.items())

    html_path = args.html or os.path.join(args.out, "精修报告.html")
    build_html(rows, html_path, args.title, args.preset, stats)
    print(json.dumps({"pairs": len(rows), "html": html_path, "grid": grid_path},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()