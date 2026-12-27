"""手动打分程序：逐张显示 test.py 识别结果图（只显示图形名称，禁用参数），
由用户在终端给每张图打分（0~1），最后统计各批次平均分并写入 score.log。

用法：
    python3 manual_score.py                # 跑全部四个批次
    python3 manual_score.py draw_simple    # 只跑某一个批次

打分约定（和 auto_eval.py 的档位一致，方便对照）：
    1.0   所有图形都识别对了
    0.75  图形都识别出来了，但有命名/轮廓问题
    0.5   只识别出一部分
    0     几乎全错 / 全没识别出来
也可以直接输入任意小数（0~1），回车确认。
"""
from typing import *
import contextlib
import glob
import io
import os
import re
import sys

import cv2
import numpy as np

import test as tool

ROOT: str = os.path.dirname(os.path.abspath(__file__))
BATCHES: list[str] = ["draw_simple", "draw_difficult",
                      "picture_simple", "picture_difficult"]
LOG_PATH: str = os.path.join(ROOT, "score.log")

# 批次对应的识别模式：draw_* 是手绘描边（stroke），picture_* 是实物照片（photo）
BATCH_MODE: dict[str, str] = {
    "draw_simple": "stroke",
    "draw_difficult": "stroke",
    "picture_simple": "photo",
    "picture_difficult": "photo",
}


# ============================ 跑识别（只显示名称，去掉参数） ============================

def detect_without_params(image_path: str, mode: str) -> list[dict]:
    """调用 test.detect_shapes 跑识别，然后把结果里的「面积/周长」等参数行清空，
    只保留图形名称——这样标注图上右侧面板就不会出现参数，符合「禁用参数计算」。

    返回识别结果列表（name, group, contour 仍可用作统计）。
    """
    buf: io.StringIO = io.StringIO()
    with contextlib.redirect_stdout(buf):
        results: list[dict] = tool.detect_shapes(image_path, save=False,
                                                 show=False, mode=mode)
    # 清空参数行：只留图形名称那一行（其实名称来自 res["name"]，lines 全是参数）
    for res in results or []:
        res["lines"] = []
    return results or []


# ============================ 显示 + 打分 ============================

def show_and_score(image_path: str, results: list[dict], font, small_font,
                   batch: str, index: int, total: int) -> float:
    """在窗口里显示标注图（只画轮廓 + 名称，不带参数面板），等用户输入分数。"""
    img = cv2.imread(image_path)
    if img is None:
        print(f"  无法读取 {image_path}，记 0 分")
        return 0.0

    # 自己画一张简化版标注图：只画轮廓、只写名称，不带右侧参数面板
    canvas: np.ndarray = img.copy()
    for i, res in enumerate(results):
        color: tuple[int, int, int] = tool.GROUP_COLORS.get(
            res["group"], (0, 255, 0))
        pts: np.ndarray = res["contour"].reshape(-1, 1, 2)
        if pts.dtype != np.int32:
            pts = pts.astype(np.int32)
        cv2.polylines(canvas, [pts], True, color, 2)
        x, y, bw, bh = cv2.boundingRect(pts)
        label: str = f"{i + 1}. {res['name']}"
        canvas = tool.put_chinese_text(
            canvas, label, (x, max(y - 26, 18)), font,
            color=color, bg_color=(255, 255, 255))

    # 顶部加一行批次提示
    hint: str = f"[{batch}  {index}/{total}]  {os.path.basename(image_path)}"
    canvas = tool.put_chinese_text(canvas, hint, (10, 10), small_font,
                                   color=(0, 0, 255), bg_color=(255, 255, 255))

    win: str = "手动打分 - 看图后在终端输入分数"
    try:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.imshow(win, canvas)
        cv2.waitKey(1)  # 触发一次重绘
    except cv2.error:
        print("  （无法弹窗，请直接看文件打分）")

    # 终端输入分数
    while True:
        raw: str = input(f"  分数 (0~1, 回车确认; q 跳过本张, e 提前结束本批次): ").strip()
        if raw.lower() == "q":
            return -1.0   # 跳过
        if raw.lower() == "e":
            return -2.0   # 结束本批次
        try:
            s: float = float(raw)
            if 0.0 <= s <= 1.0:
                return s
            print("  请输入 0~1 之间的数")
        except ValueError:
            print("  输入无效，重新输入")


# ============================ 批次遍历 ============================

def natural_key(path: str) -> list:
    """按文件名里的数字排序：10.jpg 排在 2.jpg 之后。"""
    name: str = os.path.basename(path)
    return [int(tok) if tok.isdigit() else tok
            for tok in re.split(r"(\d+)", name)]


def run_batch(batch: str) -> tuple[list[tuple[str, float]], float]:
    """跑一个批次，返回 [(文件名, 分数), ...] 和平均分（没跑成就返回 0）。"""
    folder: str = os.path.join(ROOT, batch)
    if not os.path.isdir(folder):
        print(f"批次目录不存在：{folder}")
        return [], 0.0
    paths: list[str] = sorted(glob.glob(os.path.join(folder, "*.jpg")),
                              key=natural_key)
    if not paths:
        print(f"{folder} 下没有 .jpg")
        return [], 0.0

    mode: str = BATCH_MODE.get(batch, "auto")
    font = tool.get_chinese_font(size=22)
    small_font = tool.get_chinese_font(size=18)

    print(f"\n===== 批次 {batch}（模式 {mode}，共 {len(paths)} 张）=====")
    scored: list[tuple[str, float]] = []
    for idx, p in enumerate(paths, 1):
        results: list[dict] = detect_without_params(p, mode)
        print(f"\n[{idx}/{len(paths)}] {os.path.basename(p)}  "
              f"识别出 {len(results)} 个图形："
              f"{', '.join(r['name'] for r in results) or '（无）'}")
        s: float = show_and_score(p, results, font, small_font,
                                  batch, idx, len(paths))
        if s == -1.0:
            print("  已跳过")
            continue
        if s == -2.0:
            print("  提前结束本批次")
            break
        scored.append((os.path.basename(p), s))
        print(f"  已记 {s:.2f}")

    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass

    avg: float = (sum(s for _, s in scored) / len(scored)) if scored else 0.0
    return scored, avg


# ============================ 写日志 ============================

def write_log(all_results: dict[str, tuple[list[tuple[str, float]], float]]) -> None:
    """按约定格式写 score.log：

        draw_simple
        1.jpg: 0.5
        ...
        平均值：0.75 准确率75%
        draw_difficult
        ...
    """
    lines: list[str] = []
    for batch in BATCHES:
        if batch not in all_results:
            continue
        scored, avg = all_results[batch]
        lines.append(batch)
        for name, s in scored:
            lines.append(f"{name}: {s:g}")
        if scored:
            lines.append(f"平均值：{avg:g} 准确率{avg * 100:g}%")
        else:
            lines.append("平均值：（本批次未打分）")
        lines.append("")   # 批次间空一行

    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print(f"\n已写入 {LOG_PATH}")


# ============================ 入口 ============================

def main() -> None:
    args: list[str] = sys.argv[1:]
    if args:
        batches = args
    else:
        batches = BATCHES

    all_results: dict[str, tuple[list[tuple[str, float]], float]] = {}
    try:
        for batch in batches:
            scored, avg = run_batch(batch)
            all_results[batch] = (scored, avg)
    finally:
        # 哪怕中途 Ctrl+C，也把已经打好的分落盘
        if all_results:
            write_log(all_results)

    # 终端汇总
    print("\n===== 汇总 =====")
    for batch, (scored, avg) in all_results.items():
        print(f"{batch}: 平均分 {avg:g}（{len(scored)} 张）"
              f" 准确率 {avg * 100:g}%")


if __name__ == "__main__":
    main()
