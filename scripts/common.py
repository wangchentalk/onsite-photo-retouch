# -*- coding: utf-8 -*-
"""现场照片精修 · 公共模块

统一负责：图片读写与色彩管理、人脸检测（YuNet）、预设参数表、基础图像算子。
所有脚本共用本模块，避免重复实现。
"""

from __future__ import annotations

import math
import os

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

SKILL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(SKILL_DIR, "assets", "models", "face_detection_yunet_2023mar.onnx")
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\arial.ttf",
]

_SRGB_PROFILE = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

# ---------------------------------------------------------------- 预设参数表
# 数值即"观感单位"，由 auto_edit 解释；改预设只改这张表。
PRESETS = {
    "P1": {
        "name": "自然纪实",
        "desc": "只修技术缺陷，不改氛围；内部留档、会后发群",
        "target_face": 0.600,      # 人脸目标亮度（sRGB 域，肤色正常曝光约 0.60）
        "target_scene": 0.460,     # 无人脸时的画面中位亮度
        "exposure_limit": (0.85, 2.30),
        "shadow_lift": 0.16,
        "highlight_pull": 0.10,
        "contrast": 0.06,
        "wb_strength": 0.60,
        "wb_limit": (0.86, 1.16),
        "skin_light": 1.03,
        "skin_sat": 0.96,
        "denoise": 0.30,
        "sharpen_amount": 0.55,
        "sharpen_radius": 0.9,
        "saturation": 1.03,
        "vignette": 0.00,
        "grain": 0.000,
        "warmth": 0,
    },
    "P2": {
        "name": "商务清透",
        "desc": "企业宣传、公众号、宣传册；干净通透不假",
        "target_face": 0.640,
        "target_scene": 0.480,
        "exposure_limit": (0.88, 2.45),
        "shadow_lift": 0.22,
        "highlight_pull": 0.16,
        "contrast": 0.14,
        "wb_strength": 0.95,
        "wb_limit": (0.84, 1.18),
        "skin_light": 1.05,
        "skin_sat": 0.93,
        "denoise": 0.38,
        "sharpen_amount": 0.72,
        "sharpen_radius": 1.0,
        "saturation": 1.06,
        "vignette": 0.08,
        "grain": 0.000,
        "warmth": -220,           # 目标色温偏移（负=更冷，单位 K）
    },
    "P3": {
        "name": "活动氛围",
        "desc": "品宣、朋友圈、活动回顾；暖调轻微胶片感",
        "target_face": 0.580,
        "target_scene": 0.440,
        "exposure_limit": (0.88, 2.35),
        "shadow_lift": 0.14,
        "highlight_pull": 0.20,
        "contrast": 0.20,
        "wb_strength": 0.35,
        "wb_limit": (0.88, 1.14),
        "skin_light": 1.02,
        "skin_sat": 0.95,
        "denoise": 0.26,
        "sharpen_amount": 0.50,
        "sharpen_radius": 1.1,
        "saturation": 1.12,
        "vignette": 0.20,
        "grain": 0.012,
        "warmth": 520,
    },
    "P0": {
        "name": "急救修复",
        "desc": "重度欠曝/严重偏色/脏背景，需 AI 参与",
        "target_face": 0.600,
        "target_scene": 0.460,
        "exposure_limit": (0.78, 3.20),
        "shadow_lift": 0.30,
        "highlight_pull": 0.22,
        "contrast": 0.10,
        "wb_strength": 1.00,
        "wb_limit": (0.78, 1.24),
        "skin_light": 1.05,
        "skin_sat": 0.94,
        "denoise": 0.45,
        "sharpen_amount": 0.60,
        "sharpen_radius": 0.9,
        "saturation": 1.05,
        "vignette": 0.05,
        "grain": 0.000,
        "warmth": 0,
    },
}

ROUTE_LABEL = {
    "fast": "快修（纯算法）",
    "standard": "标准（算法+少量 AI）",
    "heavy": "重灾（需 AI 补光/清理）",
    "scrap": "废片（归档不修）",
}


# ---------------------------------------------------------------- 读写
def read_image(path: str) -> np.ndarray:
    """读图 -> RGB uint8，自动摆正 EXIF 方向。"""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            im = im.convert("RGB")
        return np.asarray(im).astype(np.uint8)


def save_image(arr: np.ndarray, path: str, quality: int = 92, long_edge: int | None = None) -> str:
    """存图为 sRGB JPEG（带 sRGB ICC），可选限制长边。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if long_edge:
        h, w = arr.shape[:2]
        if max(h, w) > long_edge:
            s = long_edge / float(max(h, w))
            arr = cv2.resize(
                arr, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                interpolation=cv2.INTER_AREA,
            )
    Image.fromarray(arr).save(
        path, "JPEG", quality=quality, subsampling=0, optimize=True, icc_profile=_SRGB_PROFILE
    )
    return path


def load_font(size: int):
    from PIL import ImageFont

    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------- 人脸检测
def detect_faces(rgb: np.ndarray, max_side: int = 1400, min_score: float = 0.55):
    """YuNet 检测人脸，返回按面积降序的列表。

    每项：x, y, w, h, score, cx, cy, landmarks(5x2), angle(眼线倾角，度)
    坐标均已还原到原图尺寸。
    """
    h, w = rgb.shape[:2]
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            "缺少人脸检测模型，脚本无法继续：\n  " + MODEL_PATH +
            "\n先运行一次：python scripts/fetch_model.py"
        )
    if h < 20 or w < 20:
        return []
    scale = min(1.0, max_side / float(max(h, w)))
    small = (
        cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else rgb
    )
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    sh, sw = bgr.shape[:2]
    try:
        det = cv2.FaceDetectorYN.create(MODEL_PATH, "", (sw, sh), min_score, 0.3, 100)
        det.setInputSize((sw, sh))
        _, faces = det.detect(bgr)
    except Exception:
        return []
    if faces is None:
        return []

    inv = 1.0 / scale
    out = []
    for f in faces:
        x, y, fw, fh = [float(v) * inv for v in f[:4]]
        lm = np.array([[float(f[4 + i * 2]) * inv, float(f[5 + i * 2]) * inv] for i in range(5)])
        score = float(f[14])
        if fw <= 2 or fh <= 2:
            continue
        re, le = lm[0], lm[1]
        angle = math.degrees(math.atan2(float(le[1] - re[1]), float(le[0] - re[0])))
        out.append(
            {
                "x": x, "y": y, "w": fw, "h": fh, "score": score,
                "cx": x + fw / 2.0, "cy": y + fh / 2.0,
                "landmarks": lm, "angle": angle,
            }
        )
    out.sort(key=lambda d: d["w"] * d["h"], reverse=True)
    return out


def face_mask(shape, faces, expand: float = 0.22) -> np.ndarray:
    """人脸区域软蒙版（0/1 float32）。"""
    m = np.zeros(shape[:2], np.float32)
    for f in faces:
        ex, ey = f["w"] * expand, f["h"] * expand
        x0 = max(0, int(f["x"] - ex)); y0 = max(0, int(f["y"] - ey))
        x1 = min(shape[1], int(f["x"] + f["w"] + ex)); y1 = min(shape[0], int(f["y"] + f["h"] + ey))
        m[y0:y1, x0:x1] = 1.0
    return m


def skin_mask(rgb: np.ndarray, faces=None, expand: float = 0.22) -> np.ndarray:
    """肤色蒙版：HSV 色相带 + 可选人脸区域约束（避免误伤木质背景）。

    兼容 uint8(0-255) 与 float(0-1) 两种输入：内部统一转 uint8 再取 HSV，
    否则 float 输入的 H 会落在 0-360 而阈值按 0-180 判，蒙版恒为空。
    """
    arr = rgb if rgb.dtype == np.uint8 else np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.float32)
    H, S, V = hsv[..., 0] * 2.0, hsv[..., 1], hsv[..., 2]  # H -> 0-360 度
    m = ((H >= 4) & (H <= 46) & (S >= 20) & (S <= 190) & (V >= 40)).astype(np.float32)
    if faces:
        m *= face_mask(arr.shape, faces, expand)
    m = cv2.GaussianBlur(m, (0, 0), 3)
    return np.clip(m, 0.0, 1.0)


# ---------------------------------------------------------------- 色彩工具
def luma(img: np.ndarray) -> np.ndarray:
    return 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1 / 2.4)) - 0.055)


def rgb_to_hsv_deg(rgb: np.ndarray):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    return hsv[..., 0] * 2.0, hsv[..., 1], hsv[..., 2]


def estimate_noise(rgb: np.ndarray) -> float:
    """估计亮度噪声强度（0-255 尺度）。用 Laplacian 残差的中位数绝对偏差换算。

    兼容 uint8(0-255) 与 float(0-1)：两种输入必须得到同一个数值，
    否则修图层拿到的 sigma 会小 255 倍，降噪形同虚设。
    """
    arr = rgb if rgb.dtype == np.uint8 else np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv2.filter2D(gray, -1, k)
    sigma = float(np.median(np.abs(r)) / 0.6745 / 6.0)
    return round(sigma, 2)


def color_temperature_estimate(rgb: np.ndarray) -> int:
    """粗略估计画面色温（K），仅用于诊断与冷热方向，不参与精确校正。"""
    x = rgb.astype(np.float32) / 255.0
    mx = x.max(2)
    mn = x.min(2)
    sat = (mx - mn) / np.maximum(mx, 1e-4)
    mask = (sat < 0.20) & (mx > 0.30) & (mx < 0.98)
    if mask.sum() < 500:
        return 5500
    r, g, b = [float(x[..., i][mask].mean()) + 1e-6 for i in range(3)]
    ratio = (b / r) ** 0.62
    kelvin = 5500.0 * (1.0 / ratio)
    return int(np.clip(kelvin, 2200, 10000))


# ---------------------------------------------------------------- 诊断指标
def measure(rgb: np.ndarray, faces=None) -> dict:
    """单图体检指标。"""
    h, w = rgb.shape[:2]
    x = rgb.astype(np.float32) / 255.0
    Y = luma(x)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    mean_y = float(Y.mean())
    p5, p50, p95 = [float(np.percentile(Y, q)) for q in (5, 50, 95)]
    clip_hi = float((Y > 0.97).mean())
    clip_lo = float((Y < 0.03).mean())

    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float((gx ** 2 + gy ** 2).mean())

    n_faces = len(faces or [])
    face_ratio = 0.0
    face_luma = None
    backlit = 1.0
    skin_lab = None
    face_sharp = None
    if faces:
        f = faces[0]
        face_ratio = float(f["w"] / w)
        fm = face_mask(rgb.shape, faces, 0.0) > 0
        if fm.any():
            face_luma = float(Y[fm].mean())
            bg = Y[~fm]
            backlit = float(bg.mean() / max(face_luma, 1e-3))
            face_sharp = float(cv2.Laplacian(gray[fm], cv2.CV_64F).var())
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        cy, cx = int(f["cy"]), int(f["cx"])
        r0 = max(2, int(f["w"] * 0.28))
        patch = lab[max(0, cy - r0): cy + r0, max(0, cx - r0): cx + r0]
        if patch.size:
            L, A, B = [float(patch[..., i].mean()) for i in range(3)]
            skin_lab = {"L": round(L * 100 / 255, 1), "a": round(A - 128, 1), "b": round(B - 128, 1)}

    kelvin = color_temperature_estimate(rgb)

    # 屏幕/投影区：大面积高亮矩形（低饱和、边界规整）
    screen_ratio = 0.0
    try:
        small = cv2.resize(rgb, (480, int(480 * h / w)), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        m = ((hsv[..., 2] > 190) & (hsv[..., 1] < 60)).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        area_img = small.shape[0] * small.shape[1]
        for c in cnts:
            a = cv2.contourArea(c)
            if a / area_img < 0.12:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            fill = a / max(1.0, bw * bh)
            if fill > 0.62 and bw / max(1, bh) > 1.15:
                screen_ratio = max(screen_ratio, a / area_img)
    except Exception:
        pass

    return {
        "width": w, "height": h,
        "mean_luma": round(mean_y, 3),
        "p5": round(p5, 3), "p50": round(p50, 3), "p95": round(p95, 3),
        "clip_hi": round(clip_hi, 3), "clip_lo": round(clip_lo, 3),
        "blur": round(blur, 1), "tenengrad": round(tenengrad, 1),
        "faces": n_faces,
        "face_ratio": round(face_ratio, 4),
        "face_luma": None if face_luma is None else round(face_luma, 3),
        "backlit_ratio": round(backlit, 2),
        "face_sharp": None if face_sharp is None else round(face_sharp, 1),
        "skin_lab": skin_lab,
        "kelvin": kelvin,
        "screen_ratio": round(screen_ratio, 3),
    }


def route(m: dict) -> tuple[str, list]:
    """根据指标给出执行路径与病灶标签。"""
    tags = []
    if m["faces"] == 0:
        tags.append("无人脸")
        if m["blur"] < 60:
            tags.append("整体模糊")
            return "scrap", tags
        return "standard", tags

    if m["face_sharp"] is not None and m["face_sharp"] < 45 and m["blur"] < 80:
        tags.append("人像模糊")
        return "scrap", tags

    heavy = False
    if m["face_luma"] is not None and m["face_luma"] < 0.26:
        tags.append("人脸欠曝")
        heavy = True
    if m["backlit_ratio"] >= 2.3:
        tags.append("逆光")
        heavy = True
    if m["clip_hi"] > 0.10:
        tags.append("高光溢出")
        heavy = True
    if m["kelvin"] < 4200:
        tags.append("偏冷")
    elif m["kelvin"] > 7200:
        tags.append("偏暖")
    if abs(m["kelvin"] - 5500) > 1600:
        heavy = heavy or m["kelvin"] < 4000 or m["kelvin"] > 8500
    if m["clip_lo"] > 0.08:
        tags.append("暗部死黑")
    if m["blur"] < 120:
        tags.append("清晰度偏低")
    if m["screen_ratio"] > 0.12:
        tags.append("含投影屏/文字区")
    if m["faces"] >= 6:
        tags.append("大合影")
    if m["face_ratio"] > 0.18:
        tags.append("单人特写")
    elif 2 <= m["faces"] <= 5:
        tags.append("小合影")

    return ("heavy" if heavy else "standard"), tags


def detect_horizon_angle(rgb: np.ndarray, max_deg: float = 9.0):
    """检测画面主水平线的倾角。返回 (角度, 参与投票的直线数, MAD)。

    YuNet 关键点不随人脸旋转，测倾角必须靠场景直线（桌沿、白板、屏幕）。
    用 CLAHE 提对比度后再 Canny，暗光照片也能出线。
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    scale = 1000.0 / max(h, w)
    if scale < 1.0:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    edges = cv2.Canny(gray, 45, 130)
    min_len = int(gray.shape[1] * 0.20)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=45,
                            minLineLength=min_len, maxLineGap=6)
    if lines is None:
        return 0.0, 0, 99.0
    angles, weights = [], []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        if dx == 0:
            continue
        a = math.degrees(math.atan2(dy, dx))
        if a > 90:
            a -= 180
        elif a < -90:
            a += 180
        if abs(a) <= max_deg:
            angles.append(a)
            weights.append(math.hypot(dx, dy))
    n = len(angles)
    if n < 3:
        return 0.0, n, 99.0
    ang = np.array(angles, np.float32)
    wts = np.array(weights, np.float32)
    order = np.argsort(ang)
    ang, wts = ang[order], wts[order]
    cum = np.cumsum(wts) / wts.sum()
    med = float(ang[np.searchsorted(cum, 0.5)])
    mad = float(np.median(np.abs(ang - med)))
    return med, n, mad


def level_angle(faces, default: float = 0.0) -> float:
    """取多张人脸的稳健眼线倾角（中位数）。"""
    if not faces:
        return default
    vals = [f["angle"] for f in faces if abs(f["angle"]) < 20]
    if not vals:
        return default
    return float(np.median(vals))


def rotate_image(rgb: np.ndarray, angle_deg: float, border: str = "replicate"):
    """绕画面中心旋转（正值=逆时针校正），返回旋转后图像与新尺寸。"""
    h, w = rgb.shape[:2]
    c = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(c, angle_deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2.0 - c[0]
    M[1, 2] += nh / 2.0 - c[1]
    flags = cv2.INTER_CUBIC
    btype = cv2.BORDER_REPLICATE if border == "replicate" else cv2.BORDER_CONSTANT
    out = cv2.warpAffine(rgb, M, (nw, nh), flags=flags, borderMode=btype)
    return out, M


def rotation_valid_rect(M, w: int, h: int, nw: int, nh: int, tol: float = 0.999):
    """旋转后最大可用（无补边）居中矩形，避免出现被拉伸的边缘。"""
    mask = np.ones((h, w), np.uint8) * 255
    warped = cv2.warpAffine(mask, M, (nw, nh), flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    lo, hi = 0.50, 1.0
    best = 0.50
    for _ in range(16):
        mid = (lo + hi) / 2.0
        cw, ch = int(nw * mid), int(nh * mid)
        x0, y0 = (nw - cw) // 2, (nh - ch) // 2
        patch = warped[y0:y0 + ch, x0:x0 + cw]
        if patch.size and patch.mean() / 255.0 >= tol:
            best = mid
            lo = mid
        else:
            hi = mid
    cw, ch = int(nw * best), int(nh * best)
    x0, y0 = (nw - cw) // 2, (nh - ch) // 2
    return x0, y0, x0 + cw, y0 + ch


def transform_faces(faces, M):
    """把旋转矩阵作用到人脸框与关键点上。"""
    out = []
    for f in faces:
        pts = np.array(
            [[f["x"], f["y"]], [f["x"] + f["w"], f["y"]], [f["x"], f["y"] + f["h"]],
             [f["x"] + f["w"], f["y"] + f["h"]]], np.float32
        )
        ones = np.ones((4, 1), np.float32)
        p = np.hstack([pts, ones]) @ M.T
        x0, y0 = p[:, 0].min(), p[:, 1].min()
        x1, y1 = p[:, 0].max(), p[:, 1].max()
        lm = np.hstack([f["landmarks"], np.ones((5, 1), np.float32)]) @ M.T
        out.append(
            {
                "x": float(x0), "y": float(y0), "w": float(x1 - x0), "h": float(y1 - y0),
                "score": f["score"], "cx": float((x0 + x1) / 2), "cy": float((y0 + y1) / 2),
                "landmarks": lm, "angle": f["angle"],
            }
        )
    out.sort(key=lambda d: d["w"] * d["h"], reverse=True)
    return out
