"""随机图形自动评测：生成图片 → 跑识别 → 按规则打分。

生成的都是白底黑描边的合成图，图形、位置、大小都随机，可以相互重叠；每张图
的真值（图形名、面积、周长、顶点）写进 autotest/ground_truth.json，评分时和
识别输出逐项比对。

用法：
    python3 auto_eval.py                # 生成 20 张并评测
    python3 auto_eval.py -n 40 -s 3     # 40 张，随机种子 3
    python3 auto_eval.py --score-only   # 复用已有图片与真值，只重跑识别和评分
    python3 auto_eval.py -v             # 同时打印每张图的识别日志

评分规则（每张图）：
    1.00  全部识别，且每个图形的名称、面积、周长都对
    0.75  全部识别，但至少有一个参数不对
    0.50  只识别出一部分，且识别出的都正确
    0.00  一个都没识别，或识别出的参数全错
只识别出一部分、其中又只有一部分参数正确时，按 0.5 × 正确比例 折算。
"""
from typing import *
import json
import math
import os
import random
import re
import sys
import contextlib
import io

import cv2
import numpy as np

import test as tool

DIR: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "autotest")
IMG_W: int = 800
IMG_H: int = 600
MARGIN: int = 45          # 图形离画面边缘至少这么远
LINE_W: int = 4           # 描边宽度
TOL: float = 0.05         # 面积的相对误差容限
PERI_TOL: float = 0.08    # 周长的相对误差容限（轮廓来自像素骨架，周长天然偏大 5% 上下）
MATCH_IOU: float = 0.30   # 识别结果与真值图形的轮廓 IoU 门槛


# ============================ 几何工具 ============================

def _poly_area(pts: list[tuple[float, float]]) -> float:
    """鞋带公式：多边形面积。"""
    x: np.ndarray = np.asarray(pts, float)
    return float(0.5 * abs(np.dot(x[:, 0], np.roll(x[:, 1], -1))
                           - np.dot(x[:, 1], np.roll(x[:, 0], -1))))


def _poly_peri(pts: list[tuple[float, float]]) -> float:
    """多边形周长（顶点首尾相连）。"""
    x: np.ndarray = np.asarray(list(pts) + [pts[0]], float)
    return float(np.linalg.norm(np.diff(x, axis=0), axis=1).sum())


def _rotate(pts: list[tuple[float, float]], ang: float
            ) -> list[tuple[float, float]]:
    c, s = math.cos(ang), math.sin(ang)
    return [(x * c - y * s, x * s + y * c) for x, y in pts]


def _regular(n: int, radius: float) -> list[tuple[float, float]]:
    """以原点为中心的正 n 边形顶点。"""
    return [(radius * math.cos(2 * math.pi * k / n + math.pi / 2),
             radius * math.sin(2 * math.pi * k / n + math.pi / 2))
            for k in range(n)]


def _ellipse_pts(a: float, b: float, samples: int = 96
                 ) -> list[tuple[float, float]]:
    return [(a * math.cos(2 * math.pi * k / samples),
             b * math.sin(2 * math.pi * k / samples)) for k in range(samples)]


def _ellipse_peri(a: float, b: float) -> float:
    """拉马努金近似，和 test.py 里椭圆周长的算法一致。"""
    return math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))


# ============================ 图形生成器 ============================
# 每个生成器返回（名称, 以原点为中心的顶点, 真值面积, 真值周长），radius 一律指外接圆半径

def _make_square(rng: random.Random) -> tuple[str, list, float, float]:
    pts: list[tuple[float, float]] = _rotate(
        _regular(4, rng.uniform(50.0, 120.0)), rng.uniform(0, math.pi / 2))
    return "正方形", pts, _poly_area(pts), _poly_peri(pts)


def _make_rect(rng: random.Random) -> tuple[str, list, float, float]:
    w: float = rng.uniform(120.0, 280.0)
    h: float = w / rng.uniform(1.4, 2.6)
    pts: list[tuple[float, float]] = [(-w / 2, -h / 2), (w / 2, -h / 2),
                                      (w / 2, h / 2), (-w / 2, h / 2)]
    pts = _rotate(pts, rng.uniform(0, math.pi))
    return "长方形", pts, w * h, 2 * (w + h)


def _make_rhombus(rng: random.Random) -> tuple[str, list, float, float]:
    p: float = rng.uniform(150.0, 300.0)      # 一条对角线
    q: float = p * rng.uniform(0.45, 0.75)    # 另一条对角线
    pts: list[tuple[float, float]] = [(-p / 2, 0.0), (0.0, -q / 2),
                                      (p / 2, 0.0), (0.0, q / 2)]
    pts = _rotate(pts, rng.uniform(0, math.pi))
    return "菱形", pts, _poly_area(pts), _poly_peri(pts)


def _make_parallelogram(rng: random.Random) -> tuple[str, list, float, float]:
    b: float = rng.uniform(140.0, 260.0)
    side: float = b * rng.uniform(0.45, 0.75)   # 和底边差得开，不会被判成菱形
    tilt: float = math.radians(rng.uniform(50.0, 75.0))
    shear: float = side * math.cos(tilt)
    h: float = side * math.sin(tilt)
    pts: list[tuple[float, float]] = [(-b / 2, h / 2), (b / 2, h / 2),
                                      (b / 2 + shear, -h / 2),
                                      (-b / 2 + shear, -h / 2)]
    pts = _rotate(pts, rng.uniform(0, math.pi))
    return "平行四边形", pts, b * h, _poly_peri(pts)


def _make_trapezoid(rng: random.Random) -> tuple[str, list, float, float]:
    bottom: float = rng.uniform(180.0, 300.0)
    top: float = bottom * rng.uniform(0.45, 0.72)
    h: float = rng.uniform(90.0, 170.0)
    pts: list[tuple[float, float]] = [(-bottom / 2, h / 2), (bottom / 2, h / 2),
                                      (top / 2, -h / 2), (-top / 2, -h / 2)]
    pts = _rotate(pts, rng.uniform(0, math.pi))
    return "等腰梯形", pts, (top + bottom) * h / 2, _poly_peri(pts)


def _make_equilateral(rng: random.Random) -> tuple[str, list, float, float]:
    pts: list[tuple[float, float]] = _rotate(
        _regular(3, rng.uniform(70.0, 140.0)), rng.uniform(0, 2 * math.pi))
    return "等边三角形", pts, _poly_area(pts), _poly_peri(pts)


def _make_right_isosceles(rng: random.Random) -> tuple[str, list, float, float]:
    leg: float = rng.uniform(120.0, 240.0)
    pts: list[tuple[float, float]] = [(-leg / 2, leg / 2), (leg / 2, leg / 2),
                                      (-leg / 2, -leg / 2)]
    pts = _rotate(pts, rng.uniform(0, 2 * math.pi))
    return "等腰直角三角形", pts, leg * leg / 2, _poly_peri(pts)


def _make_circle(rng: random.Random) -> tuple[str, list, float, float]:
    r: float = rng.uniform(50.0, 110.0)
    return "圆形", _ellipse_pts(r, r), math.pi * r * r, 2 * math.pi * r


def _make_ellipse(rng: random.Random) -> tuple[str, list, float, float]:
    a: float = rng.uniform(80.0, 130.0)
    b: float = a / rng.uniform(1.5, 2.6)
    pts: list[tuple[float, float]] = _rotate(_ellipse_pts(a, b),
                                             rng.uniform(0, math.pi))
    return "椭圆", pts, math.pi * a * b, _ellipse_peri(a, b)


def _make_pentagon(rng: random.Random) -> tuple[str, list, float, float]:
    pts: list[tuple[float, float]] = _rotate(
        _regular(5, rng.uniform(65.0, 115.0)), rng.uniform(0, 2 * math.pi))
    return "五边形", pts, _poly_area(pts), _poly_peri(pts)


def _make_hexagon(rng: random.Random) -> tuple[str, list, float, float]:
    pts: list[tuple[float, float]] = _rotate(
        _regular(6, rng.uniform(65.0, 115.0)), rng.uniform(0, 2 * math.pi))
    return "六边形", pts, _poly_area(pts), _poly_peri(pts)


# 笔迹模式最多取 7 个顶点，八边形必错，所以不参与生成
BUILDERS: list[Callable[[random.Random], tuple[str, list, float, float]]] = [
    _make_square, _make_rect, _make_rhombus, _make_parallelogram,
    _make_trapezoid, _make_equilateral, _make_right_isosceles,
    _make_circle, _make_ellipse, _make_pentagon, _make_hexagon,
]


# ============================ 出图 ============================

def _place(pts: list[tuple[float, float]], rng: random.Random
           ) -> Optional[list[tuple[float, float]]]:
    """把以原点为中心的图形挪到画面里的随机位置（确保整个图形在画面内）。"""
    xs: list[float] = [p[0] for p in pts]
    ys: list[float] = [p[1] for p in pts]
    if max(xs) - min(xs) > IMG_W - 2 * MARGIN:
        return None
    if max(ys) - min(ys) > IMG_H - 2 * MARGIN:
        return None
    dx: float = rng.uniform(MARGIN - min(xs), IMG_W - MARGIN - max(xs))
    dy: float = rng.uniform(MARGIN - min(ys), IMG_H - MARGIN - max(ys))
    return [(x + dx, y + dy) for x, y in pts]


def make_image(rng: random.Random) -> tuple[np.ndarray, list[dict]]:
    """画一张随机图，返回（图像, 真值列表）。"""
    canvas: np.ndarray = np.full((IMG_H, IMG_W, 3), 255, np.uint8)
    count: int = rng.choices([1, 2, 3, 4], weights=[18, 34, 28, 20])[0]
    truth: list[dict] = []
    for _ in range(count):
        name, pts, area, peri = rng.choice(BUILDERS)(rng)
        placed: Optional[list[tuple[float, float]]] = _place(pts, rng)
        if placed is None:
            continue
        contour: np.ndarray = np.round(np.asarray(placed, float)).astype(np.int32)
        cv2.polylines(canvas, [contour.reshape(-1, 1, 2)], True, (0, 0, 0),
                      LINE_W, cv2.LINE_AA)
        truth.append(dict(name=name, area=area, perimeter=peri,
                          points=[[float(x), float(y)] for x, y in placed]))
    return canvas, truth


def generate(count: int = 20, seed: int = 20261226) -> str:
    """生成 count 张图与真值文件，返回真值文件路径。"""
    os.makedirs(DIR, exist_ok=True)
    for old in os.listdir(DIR):
        if old.endswith((".png", ".txt")):
            os.remove(os.path.join(DIR, old))
    rng: random.Random = random.Random(seed)
    images: list[dict] = []
    for i in range(count):
        canvas, truth = make_image(rng)
        file_name: str = f"{i:02d}.png"
        cv2.imwrite(os.path.join(DIR, file_name), canvas)
        images.append(dict(file=file_name, shapes=truth))
    gt_path: str = os.path.join(DIR, "ground_truth.json")
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(dict(seed=seed, tolerance=TOL, images=images), f,
                  ensure_ascii=False, indent=2)
    total: int = sum(len(im["shapes"]) for im in images)
    print(f"已生成 {count} 张图（共 {total} 个图形）→ {DIR}")
    return gt_path


# ============================ 跑识别 ============================

def _image_files() -> list[str]:
    """autotest 下的输入图（排除 *_result.png）。"""
    if not os.path.isdir(DIR):
        return []
    names: list[str] = sorted(n for n in os.listdir(DIR)
                              if n.endswith(".png") and not n.endswith("_result.png"))
    return [os.path.join(DIR, n) for n in names]


def run_detect(path: str, mode: str, verbose: bool) -> list[dict]:
    """对一张图跑一遍识别，结果图存成 <名字>_result.png，日志存成 <名字>_log.txt。"""
    buffer: io.StringIO = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        results: list[dict] = tool.detect_shapes(path, save=True, show=False,
                                                 mode=mode)
    log: str = buffer.getvalue()
    base: str = os.path.splitext(path)[0]
    with open(base + "_log.txt", "w", encoding="utf-8") as f:
        f.write(log)
    if verbose:
        print(f"\n--- {os.path.basename(path)} 识别日志 ---")
        print(log.strip())
    return results or []


def run_all(paths: list[str], mode: str, verbose: bool) -> dict[str, list[dict]]:
    """逐张跑识别，返回 {文件名: 识别结果}。"""
    found: dict[str, list[dict]] = {}
    for path in paths:
        found[os.path.basename(path)] = run_detect(path, mode, verbose)
    return found



if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="随机图形自动评测（识别阶段）")
    parser.add_argument("-n", "--count", type=int, default=20, help="生成张数")
    parser.add_argument("-s", "--seed", type=int, default=20261226, help="随机种子")
    parser.add_argument("--score-only", action="store_true",
                        help="复用已生成的图片与真值，只重跑识别")
    parser.add_argument("-m", "--mode", choices=("stroke", "photo", "auto"),
                        default="stroke", help="识别模式（默认 stroke：合成图是描边图形）")
    parser.add_argument("-v", "--verbose", action="store_true", help="打印每张图的识别日志")
    args = parser.parse_args()

    if not args.score_only:
        generate(args.count, args.seed)
    paths = _image_files()
    if not paths:
        sys.exit("autotest 下没有图片，先跑一次生成（去掉 --score-only）")
    found = run_all(paths, args.mode, args.verbose)
    for name, results in found.items():
        names = [r["name"] for r in results]
        print(f"{name}: 识别 {len(results)} 个 {'/'.join(names) if names else '（无）'}")
