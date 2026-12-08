# -*- coding: utf-8 -*-
"""构图裁剪：按量化规则修头顶留白、主体位置、水平线，并统一输出比例。

规则（与 references/crop-rules.md 对应）：
  1 头顶留白 6%~10% 画面高
  2 视线方向比背向多留 ≥8% 宽
  3 单人主体落在 0.44~0.50 一侧，不贴边
  4 人脸框距边缘 ≥4%
  5 倾斜 0.6°~6° 自动校平，>6° 只告警不硬修
  6 裁切放大倍率 ≤1.3×
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

RATIOS = {"keep": None, "4:5": 4 / 5, "1:1": 1.0, "3:2": 3 / 2, "16:9": 16 / 9, "2:3": 2 / 3}
HEADROOM = 0.075
MARGIN = 0.04


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def center_crop(W, H, ratio):
    if ratio is None:
        return 0, 0, W, H
    if W / H > ratio:
        w = int(H * ratio)
        return (W - w) // 2, 0, (W - w) // 2 + w, H
    h = int(W / ratio)
    return 0, (H - h) // 2, W, (H - h) // 2 + h


def plan_crop(W, H, faces, ratio=None, max_upscale=1.3):
    """返回 (x0, y0, x1, y1, info)。info 记录是否重构、放大倍率。"""
    if not faces:
        x0, y0, x1, y1 = center_crop(W, H, ratio)
        return x0, y0, x1, y1, {"reframed": False, "upscale": 1.0, "reason": "无人脸，仅比例裁切"}

    main = faces[0]
    ar = ratio if ratio else W / H
    headroom = main["y"] / H
    cx_ratio = main["cx"] / W
    reframe = headroom < 0.045 or headroom > 0.22 or cx_ratio < 0.16 or cx_ratio > 0.84

    if len(faces) >= 2:
        x0f = min(f["x"] for f in faces)
        y0f = min(f["y"] for f in faces)
        x1f = max(f["x"] + f["w"] for f in faces)
        y1f = max(f["y"] + f["h"] for f in faces)
        union_w, union_h = x1f - x0f, y1f - y0f
        ch = min(H, max(union_h * 1.95, 0.45 * H))
        cw = ch * ar
        if cw < union_w * 1.10:
            cw = union_w * 1.10
            ch = cw / ar
        ccx = (x0f + x1f) / 2.0
        ccy = (y0f + y1f) / 2.0 - union_h * 0.10
        anchor_x = 0.5
    elif reframe:
        ch = min(H, max(main["h"] / 0.26, 0.34 * H))
        cw = ch * ar
        if cw > W:
            cw = W
            ch = cw / ar
        ccx = main["cx"]
        ccy = main["y"] + main["h"] / 2.0
        anchor_x = 0.46
    else:
        # 构图合格：只做比例裁切，保持原有取景
        if ratio is None:
            return 0, 0, W, H, {"reframed": False, "upscale": 1.0, "reason": "构图合格"}
        if W / H > ar:
            cw, ch = H * ar, H
            ccx, ccy = main["cx"] * 0.75 + W / 2 * 0.25, H / 2
        else:
            cw, ch = W, W / ar
            ccx, ccy = W / 2, main["cy"] * 0.7 + H / 2 * 0.3
        anchor_x = 0.5

    # 放大倍率保护：裁得太狠就放回去
    min_area = (W * H) / (max_upscale ** 2)
    if cw * ch < min_area:
        k = (min_area / (cw * ch)) ** 0.5
        cw, ch = cw * k, ch * k

    cw = min(cw, W)
    ch = min(ch, H)
    if cw / ch != ar:  # 保证比例精确
        ch = cw / ar
        if ch > H:
            ch = H
            cw = ch * ar

    # 单人：头顶留白 7.5%；合影：包围所有脸并居中
    if len(faces) >= 2:
        y0 = ccy - ch / 2.0
    else:
        y0 = main["y"] - HEADROOM * ch
    x0 = ccx - anchor_x * cw

    # 边缘与余量约束
    def clamp_box(x0, y0, cw, ch):
        x0 = _clamp(x0, 0, max(0, W - cw))
        y0 = _clamp(y0, 0, max(0, H - ch))
        return x0, y0

    x0, y0 = clamp_box(x0, y0, cw, ch)

    # 脸不能贴边；被裁成半张的显著人脸也要避免
    def box_bad(x0, y0, cw, ch):
        for i, f in enumerate(faces):
            ix0, iy0 = max(f["x"], x0), max(f["y"], y0)
            ix1 = min(f["x"] + f["w"], x0 + cw)
            iy1 = min(f["y"] + f["h"], y0 + ch)
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            fa = max(1.0, f["w"] * f["h"])
            if i == 0:
                if (f["x"] < x0 + MARGIN * cw or f["x"] + f["w"] > x0 + cw - MARGIN * cw
                        or f["y"] < y0 + MARGIN * ch * 0.5
                        or f["y"] + f["h"] > y0 + ch - MARGIN * ch * 0.5):
                    return True
            elif 0.02 * fa < inter < 0.90 * fa and f["w"] > 0.07 * cw:
                return True          # 背景人物被切成半张脸
        return False

    for _ in range(5):
        if not box_bad(x0, y0, cw, ch):
            break
        cw *= 1.06
        ch *= 1.06
        if cw > W or ch > H:
            cw, ch = min(cw, W), min(ch, H)
            break
        if cw / ch != ar:
            ch = cw / ar
            if ch > H:
                ch = H
                cw = ch * ar
        x0 = ccx - anchor_x * cw
        y0 = (main["y"] - HEADROOM * ch) if len(faces) < 2 else (ccy - ch / 2.0)
        x0, y0 = clamp_box(x0, y0, cw, ch)

    x1, y1 = int(round(x0 + cw)), int(round(y0 + ch))
    x0, y0 = int(round(x0)), int(round(y0))
    # 硬边界保护：任何情况不越界，保证 x1>x0、y1>y0
    x0 = int(np.clip(x0, 0, W - 2))
    y0 = int(np.clip(y0, 0, H - 2))
    x1 = int(np.clip(x1, x0 + 2, W))
    y1 = int(np.clip(y1, y0 + 2, H))
    upscale = max(1.0, ((W * H) / max(1.0, (x1 - x0) * (y1 - y0))) ** 0.5)
    if (x1 - x0) >= W - 2 and (y1 - y0) >= H - 2:
        reason = "构图合格，未裁切"
    else:
        reason = "重构构图" if reframe else "比例裁切"
    return x0, y0, x1, y1, {
        "reframed": bool(reframe),
        "upscale": round(upscale, 3),
        "headroom": round((main["y"] - y0) / max(1, y1 - y0), 3),
        "reason": reason,
    }


def level(rgb, faces):
    """自动校平：用场景主水平线判定倾角，旋转后再测一次，取更平的方向。

    保守策略：直线不足、投票发散、倾角超 6°，一律不动只告警。
    返回 (旋转后图, 新的人脸列表, 实际旋转角, 提示, 可用矩形) 。
    """
    a, n, mad = C.detect_horizon_angle(rgb)
    if abs(a) > 6.0:
        return rgb, faces, 0.0, f"倾斜 {a:.1f}°（超 6°），建议人工复核", None
    if abs(a) < 0.8 or n < 5 or mad > 1.6:
        return rgb, faces, 0.0, None, None

    h, w = rgb.shape[:2]
    best = None
    for cand in (a, -a):
        rot, M = C.rotate_image(rgb, cand)
        nh, nw = rot.shape[:2]
        a2, n2, mad2 = C.detect_horizon_angle(rot)
        score = abs(a2)
        if best is None or score < best[0]:
            best = (score, rot, M, cand, (nw, nh))
    score, rot, M, used, (nw, nh) = best
    if score > abs(a) * 0.55:      # 改善不足 45%，判定直线是干扰，保持原样
        return rgb, faces, 0.0, None, None
    rect = C.rotation_valid_rect(M, w, h, nw, nh)
    return rot, C.transform_faces(faces, M), round(used, 2), None, rect


def _offset_faces(faces, dx, dy):
    out = []
    for f in faces:
        g = dict(f)
        g["x"] = f["x"] - dx
        g["y"] = f["y"] - dy
        g["cx"] = f["cx"] - dx
        g["cy"] = f["cy"] - dy
        g["landmarks"] = f["landmarks"] - np.array([dx, dy], np.float32)
        out.append(g)
    return out


def crop_file(src, dst, ratio_spec="keep", max_upscale=1.3, do_level=True,
              long_edge=3200, quality=92):
    rgb = C.read_image(src)
    faces = C.detect_faces(rgb)
    warn = None
    ang = 0.0
    ox = oy = 0
    if do_level and faces:
        rgb, faces, ang, warn, rect = level(rgb, faces)
        if rect is not None:
            vx0, vy0, vx1, vy1 = rect
            rgb = rgb[vy0:vy1, vx0:vx1]
            faces = _offset_faces(faces, vx0, vy0)
    H, W = rgb.shape[:2]
    x0, y0, x1, y1, info = plan_crop(W, H, faces, RATIOS.get(ratio_spec), max_upscale)
    out = rgb[y0:y1, x0:x1]
    C.save_image(out, dst, quality=quality, long_edge=long_edge)
    info.update(
        {
            "src": os.path.basename(src),
            "dst": os.path.basename(dst),
            "crop": [x0, y0, x1, y1],
            "out_size": f"{x1 - x0}x{y1 - y0}",
            "level_angle": ang,
            "faces": len(faces),
            "warn": warn,
        }
    )
    return info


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
    ap = argparse.ArgumentParser(description="人像构图裁剪与水平校正")
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument("--crop", default="keep", choices=list(RATIOS.keys()))
    ap.add_argument("--no-level", action="store_true", help="关闭自动校平")
    ap.add_argument("--max-upscale", type=float, default=1.3)
    ap.add_argument("--long-edge", type=int, default=3200)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    logs = []
    files = list(iter_images(args.src))
    for i, f in enumerate(files, 1):
        dst = os.path.join(args.dst, os.path.splitext(os.path.basename(f))[0] + ".jpg")
        try:
            info = crop_file(f, dst, args.crop, args.max_upscale, not args.no_level,
                             args.long_edge, args.quality)
            logs.append(info)
            print(f"[{i}/{len(files)}] {os.path.basename(f)} 裁切={info['crop']} "
                  f"校平={info['level_angle']}° {info['reason'] if 'reason' in info else ''}")
        except Exception as e:
            print(f"[{i}/{len(files)}] FAILED {f}: {e}", file=sys.stderr)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump(logs, fh, ensure_ascii=False, indent=2)
    print(json.dumps({"count": len(logs), "crop": args.crop}, ensure_ascii=False))


if __name__ == "__main__":
    main()