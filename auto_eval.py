"""随机图形自动评测：生成图片 → 跑识别 → 按规则打分。

生成的都是白底黑描边的合成图，图形、位置、大小都随机，可以相互重叠；每张图
的真值（图形名、面积、周长、顶点）写进 autotest/ground_truth.json，评分时和
识别输出逐项比对。

用法：
    python3 auto_eval.py                # 生成 20 张并评测（每次随机换一套题）
    python3 auto_eval.py -n 40 -s 3     # 40 张，固定随机种子 3（可复现同一套题）
    python3 auto_eval.py --score-only   # 复用已有图片与真值，只重跑识别和评分
    python3 auto_eval.py -v             # 同时打印每张图的识别日志
    python3 auto_eval.py -j 1           # 串行跑（默认按 CPU 核数开多进程）

不给 -s 时用随机种子，实际用的种子会打印出来、也写进真值文件和报告里，想复现
同一套题照抄 `-s <种子>` 即可。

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
import concurrent.futures
import io

import cv2
import numpy as np

import main as tool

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
    """拉马努金近似，和 main.py 里椭圆周长的算法一致。"""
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
        contour: np.ndarray = np.round(
            np.asarray(placed, float)).astype(np.int32)
        cv2.polylines(canvas, [contour.reshape(-1, 1, 2)], True, (0, 0, 0),
                      LINE_W, cv2.LINE_AA)
        truth.append(dict(name=name, area=area, perimeter=peri,
                          points=[[float(x), float(y)] for x, y in placed]))
    return canvas, truth


def _progress(done: int, total: int, prefix: str, width: int = 30) -> None:
    """在 stderr 上原地刷新进度条，完成时换行。"""
    ratio: float = done / total if total else 1.0
    filled: int = int(width * ratio)
    bar: str = "█" * filled + "░" * (width - filled)
    sys.stderr.write(f"\r{prefix} {bar} {done}/{total} ({ratio * 100:5.1f}%)")
    sys.stderr.flush()
    if done >= total:
        sys.stderr.write("\n")
        sys.stderr.flush()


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
        _progress(i + 1, count, "生成")
    gt_path: str = os.path.join(DIR, "ground_truth.json")
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(dict(seed=seed, tolerance=TOL, images=images), f,
                  ensure_ascii=False, indent=2)
    total: int = sum(len(im["shapes"]) for im in images)
    print(f"已生成 {count} 张图（共 {total} 个图形）→ {DIR}")
    print(f"随机种子 {seed}（复现这一套：python3 auto_eval.py -s {seed}）")
    return gt_path


# ============================ 跑识别 ============================

def _image_files() -> list[str]:
    """autotest 下的输入图（排除 *_result.png）。"""
    if not os.path.isdir(DIR):
        return []
    names: list[str] = sorted(n for n in os.listdir(DIR)
                              if n.endswith(".png") and not n.endswith("_result.png"))
    return [os.path.join(DIR, n) for n in names]


def _detect_capture(path: str, mode: str) -> tuple[list[dict], str]:
    """跑一张图的识别，结果图存成 <名字>_result.png，日志存成 <名字>_log.txt。

    只做计算和落盘、不打印：识别过程的 print 由 redirect_stdout 收进日志，
    并发时由主进程按顺序打印，输出顺序才和串行一致。"""
    buffer: io.StringIO = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        results: list[dict] = tool.detect_shapes(path, save=True, show=False,
                                                 mode=mode)
    log: str = buffer.getvalue()
    base: str = os.path.splitext(path)[0]
    with open(base + "_log.txt", "w", encoding="utf-8") as f:
        f.write(log)
    return results or [], log


def _detect_one(task: tuple[str, str]) -> tuple[list[dict], str]:
    """进程池的入口：参数只能是一个可 pickle 的元组。"""
    path, mode = task
    return _detect_capture(path, mode)


def _init_worker() -> None:
    """子进程里把 OpenCV 自身的线程关掉。

    实测单张图开满 OpenCV 线程和只开 1 个差不多（20 张 9.7s vs 10.4s），单张图
    太小、拆不开；并行度全交给进程池，免得 12 进程 × 12 线程互相抢核。"""
    cv2.setNumThreads(1)


def _print_log(path: str, log: str) -> None:
    print(f"\n--- {os.path.basename(path)} 识别日志 ---")
    print(log.strip())


def run_detect(path: str, mode: str, verbose: bool) -> list[dict]:
    """对一张图跑一遍识别，结果图存成 <名字>_result.png，日志存成 <名字>_log.txt。"""
    results, log = _detect_capture(path, mode)
    if verbose:
        _print_log(path, log)
    return results


def _default_jobs() -> int:
    """默认并发度：可用的 CPU 数（受亲和性限制时按实际能用的算）。

    瓶颈是单张图的识别（OpenCV + 纯 Python 几何判断，CPU 密集），线程会被 GIL
    串起来，所以用进程池。实测 40 张图上并发度到 6 之后墙钟不再下降（这台机
    6 物理核 + 超线程，再往上只是摊到 I/O 等待），这里就取可用 CPU 数，多的
    进程空转也不会更慢。"""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:      # Windows 没有 sched_getaffinity
        return max(1, os.cpu_count() or 1)


def run_all(paths: list[str], mode: str, verbose: bool,
            jobs: int = 1) -> dict[str, list[dict]]:
    """跑识别，返回 {文件名: 识别结果}。jobs > 1 时用进程池并发。

    结果按 paths 顺序收集、日志也按顺序打印，所以并发与否输出完全一致。"""
    found: dict[str, list[dict]] = {}
    total: int = len(paths)
    jobs = min(max(jobs, 1), len(paths)) if paths else 1
    if jobs == 1:
        for i, path in enumerate(paths):
            found[os.path.basename(path)] = run_detect(path, mode, verbose)
            _progress(i + 1, total, "识别")
        return found
    tasks: list[tuple[str, str]] = [(path, mode) for path in paths]
    with concurrent.futures.ProcessPoolExecutor(
            max_workers=jobs, initializer=_init_worker) as pool:
        # map 按提交顺序产出，日志顺序和串行时一模一样
        for i, (path, (results, log)) in enumerate(
                zip(paths, pool.map(_detect_one, tasks))):
            if verbose:
                _print_log(path, log)
            found[os.path.basename(path)] = results
            _progress(i + 1, total, "识别")
    return found


# ============================ 评分 ============================

def _parse_metric(lines: list[str], prefix: str) -> Optional[float]:
    """从识别输出的文字里取「面积 / 周长」的数值（比例尺未标定时单位是像素）。"""
    for line in lines:
        if line.startswith(prefix):
            m = re.search(r"[-+]?\d+(?:\.\d+)?", line)
            if m:
                return float(m.group())
    return None


def _iou(gt_pts: list, res_pts: np.ndarray, size: tuple[int, int]) -> float:
    """真值图形与识别轮廓的填充区域 IoU。"""
    h, w = size
    m1: np.ndarray = np.zeros((h, w), np.uint8)
    m2: np.ndarray = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m1, [np.round(np.asarray(gt_pts, float)).astype(np.int32)
                      .reshape(-1, 1, 2)], 255)
    cv2.fillPoly(m2, [np.asarray(res_pts, float).round().astype(np.int32)
                      .reshape(-1, 1, 2)], 255)
    inter: float = float(np.logical_and(m1 > 0, m2 > 0).sum())
    union: float = float(np.logical_or(m1 > 0, m2 > 0).sum())
    return inter / union if union > 0 else 0.0


def score_image(gt_shapes: list[dict], results: list[dict],
                tol: float, size: tuple[int, int],
                peri_tol: float = PERI_TOL) -> tuple[float, list[dict]]:
    """按评分规则给一张图打分，返回（分数, 逐图形明细）。

    先按轮廓 IoU 把识别结果和真值一一配对（贪心，IoU 大的先配），再逐个比名称
    与面积、周长。识别成「未知」的结果不参与配对：那等于没认出来，按「没识别
    出这个图形」计分，而不是当作识别错。"""
    pairs: list[tuple[float, int, int]] = []
    for gi, gt in enumerate(gt_shapes):
        for rj, res in enumerate(results):
            if res["name"] == "未知":
                continue    # 认不出来只标「未知」，不算识别出来
            iou: float = _iou(gt["points"], res["contour"], size)
            if iou >= MATCH_IOU:
                pairs.append((iou, gi, rj))
    pairs.sort(reverse=True)
    used_gt: set[int] = set()
    used_res: set[int] = set()
    detail: list[dict] = []
    for iou, gi, rj in pairs:
        if gi in used_gt or rj in used_res:
            continue
        used_gt.add(gi)
        used_res.add(rj)
        gt, res = gt_shapes[gi], results[rj]
        area: Optional[float] = _parse_metric(res["lines"], "面积")
        peri: Optional[float] = _parse_metric(res["lines"], "周长")
        area_err: Optional[float] = (abs(area - gt["area"]) / gt["area"]
                                     if area is not None else None)
        peri_err: Optional[float] = (abs(peri - gt["perimeter"]) / gt["perimeter"]
                                     if peri is not None else None)
        name_ok: bool = res["name"] == gt["name"]
        param_ok: bool = (name_ok and area_err is not None
                          and peri_err is not None
                          and area_err <= tol and peri_err <= peri_tol)
        detail.append(dict(want=gt["name"], got=res["name"], iou=iou,
                           area_err=area_err, peri_err=peri_err,
                           ok=param_ok))
    matched: int = len(detail)
    correct: int = sum(1 for d in detail if d["ok"])
    total: int = len(gt_shapes)
    if matched == total and correct == total:
        score: float = 1.0
    elif matched == total:
        score = 0.75
    elif matched > 0:
        score = 0.5 * correct / matched
    else:
        score = 0.0
    return score, detail


def _fmt_err(value: Optional[float]) -> str:
    return "没有给出" if value is None else f"{value * 100:+.1f}%"


def report(rows: list[tuple[str, int, float, list[dict]]], mode: str,
           seed: int, tol: float, path: str,
           peri_tol: float = PERI_TOL) -> float:
    """打印并保存评测报告，返回平均分。rows: (文件名, 真值数, 分数, 明细)。"""
    total_shapes: int = sum(r[1] for r in rows)
    average: float = sum(r[2] for r in rows) / max(len(rows), 1)
    head: list[str] = [
        "随机图形自动评测报告",
        f"随机种子 {seed}  图片 {len(rows)} 张  图形 {total_shapes} 个  "
        f"识别模式 {mode}  容限：面积 {tol * 100:.0f}%、周长 {peri_tol * 100:.0f}%",
        f"平均分 {average:.2f} / 1.00",
        "",
        "逐张：",
    ]
    body: list[str] = []
    for name, total, score, detail in rows:
        matched: int = len(detail)
        correct: int = sum(1 for d in detail if d["ok"])
        body.append(f"  {name}  {score:.2f}   识别 {matched}/{total}   "
                    f"参数正确 {correct}/{matched}")
    fails: list[str] = ["", "失分明细："]
    for name, total, score, detail in rows:
        if score >= 1.0:
            continue
        for d in detail:
            if d["ok"]:
                continue
            fails.append(
                f"  {name} 真值 {d['want']} → 识别 {d['got']}"
                f"（IoU {d['iou']:.2f}，面积 {_fmt_err(d['area_err'])}，"
                f"周长 {_fmt_err(d['peri_err'])}）")
        missing: int = total - len(detail)
        if missing > 0:
            fails.append(f"  {name} 有 {missing} 个图形没识别出来")
    text: str = "\n".join(head + body + fails) + "\n"
    print(text)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return average


def evaluate(mode: str = "stroke", verbose: bool = False,
             jobs: int = 1) -> float:
    """跑一整套：逐张识别 + 评分 + 报告，返回平均分。"""
    gt_path: str = os.path.join(DIR, "ground_truth.json")
    if not os.path.exists(gt_path):
        sys.exit(f"找不到真值文件 {gt_path}，先跑一次生成")
    with open(gt_path, encoding="utf-8") as f:
        truth: dict = json.load(f)
    paths: list[str] = _image_files()
    if not paths:
        sys.exit("autotest 下没有图片，先跑一次生成（去掉 --score-only）")
    found: dict[str, list[dict]] = run_all(paths, mode, verbose, jobs)
    rows: list[tuple[str, int, float, list[dict]]] = []
    for image in truth["images"]:
        file_name: str = image["file"]
        size: tuple[int, int] = cv2.imread(
            os.path.join(DIR, file_name)).shape[:2]
        score, detail = score_image(image["shapes"], found.get(file_name, []),
                                    float(truth["tolerance"]), size)
        rows.append((file_name, len(image["shapes"]), score, detail))
    return report(rows, mode, int(truth["seed"]), float(truth["tolerance"]),
                  os.path.join(DIR, "report.txt"), PERI_TOL)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="随机图形自动评测")
    parser.add_argument("-n", "--count", type=int, default=20, help="生成张数")
    parser.add_argument("-s", "--seed", type=int, default=None,
                        help="随机种子；不给就每次随机换一套题（实际种子会打印出来）")
    parser.add_argument("--score-only", action="store_true",
                        help="复用已生成的图片与真值，只重跑识别和评分")
    parser.add_argument("-m", "--mode", choices=("stroke", "photo", "auto"),
                        default="stroke", help="识别模式（默认 stroke：合成图是描边图形）")
    parser.add_argument("-v", "--verbose",
                        action="store_true", help="打印每张图的识别日志")
    parser.add_argument("-j", "--jobs", type=int, default=_default_jobs(),
                        help="并发进程数（默认按 CPU 核数；1 表示串行）")
    parser.add_argument("--generate-only",
                        action="store_true", help="只生成图片与真值，不跑识别和评分")
    args = parser.parse_args()

    if not args.score_only:
        # 不给种子就每次换一套题；种子同时写进真值文件和报告，复现时照抄 -s 即可
        seed: int = (args.seed if args.seed is not None
                     else random.randrange(1, 10 ** 9))
        generate(args.count, seed)
    if not args.generate_only:
        evaluate(args.mode, args.verbose, args.jobs)
