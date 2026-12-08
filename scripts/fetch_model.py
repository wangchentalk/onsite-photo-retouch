# -*- coding: utf-8 -*-
"""下载人脸检测模型（YuNet，ONNX）到 assets/models/。

技能不把 227 KB 的模型二进制放进仓库，首次使用跑一次本脚本即可，之后完全离线。
用法：
    python scripts/fetch_model.py [--force]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
       "face_detection_yunet/face_detection_yunet_2023mar.onnx")
EXPECT_SIZE = 232589
EXPECT_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="下载 YuNet 人脸检测模型")
    ap.add_argument("--force", action="store_true", help="已存在也重新下载")
    args = ap.parse_args()

    dst = C.MODEL_PATH
    if os.path.exists(dst) and not args.force:
        print(f"已存在：{dst}（{os.path.getsize(dst)} 字节），跳过。加 --force 可重下")
        return

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    print(f"下载中：{URL}")
    urllib.request.urlretrieve(URL, tmp)

    size = os.path.getsize(tmp)
    if size < 100_000:
        os.remove(tmp)
        raise SystemExit(f"下载文件过小（{size} 字节），可能是网络返回了错误页，请重试")
    if size != EXPECT_SIZE:
        print(f"提示：文件大小 {size} 字节，与已知版本 {EXPECT_SIZE} 不同，仍可使用")
    if EXPECT_SHA256 and sha256(tmp) != EXPECT_SHA256:
        os.remove(tmp)
        raise SystemExit("sha256 校验失败，已删除下载文件")

    os.replace(tmp, dst)
    print(f"完成：{dst}（{size} 字节）")


if __name__ == "__main__":
    main()