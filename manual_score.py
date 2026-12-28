"""手动打分程序：逐张显示 test.py 识别结果图（只显示图形名称，禁用参数），
在 OpenCV 窗口里直接打分（键盘快捷键或鼠标点按钮），最后统计各批次平均分
并写入 score.log。

用法：
    python3 manual_score.py                # 跑全部四个批次
    python3 manual_score.py draw_simple    # 只跑某一个批次

窗口快捷键：
    1  →  1.00   全部识别正确
    9  →  0.90   基本正确，只有小问题
    2  →  0.75   都识别出来了，但有参数/命名问题
    3  →  0.50   只识别出一部分
    0  →  0.00   几乎全错 / 没识别出来
    q  →  跳过本张
    e  →  结束本批次
    鼠标左键点击右侧按钮面板上的分数按钮，等效于对应快捷键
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


# ============================ 显示 + 打分（GUI） ============================

# 快捷键 → 分数 档位（与 auto_eval 一致）
SCORE_KEYS: dict[str, float] = {
    "1": 1.0,
    "9": 0.9,
    "7": 0.75,
    "5": 0.5,
    "0": 0.0,
}

PANEL_W: int = 260          # 右侧按钮面板宽度
TARGET_H: int = 700         # 统一缩放到这个高度，避免大图撑爆屏幕


def _try_set_mouse_callback(win: str, on_mouse) -> bool:
    """注册鼠标回调，成功返回 True；窗口尚未实体化等失败场景返回 False。"""
    try:
        cv2.setMouseCallback(win, on_mouse)
        return True
    except cv2.error:
        return False


def _build_image_canvas(img: np.ndarray, results: list[dict],
                        font, small_font) -> np.ndarray:
    """画一张简化版标注图：只画轮廓 + 名称，不带右侧参数面板。"""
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
    return canvas


def _build_panel(height: int, font, small_font, batch: str, index: int,
                 total: int, file_name: str,
                 names: list[str]) -> tuple[np.ndarray, list[tuple[float, tuple[int, int, int, int]]]]:
    """画右侧按钮面板，返回 (面板图, [(分数, (x1,y1,x2,y2)), ...] 按钮矩形)。"""
    panel: np.ndarray = np.full((height, PANEL_W, 3), 245, np.uint8)
    pad: int = 14
    y: int = pad

    def draw_text(text: str, f, color=(20, 20, 20)) -> int:
        nonlocal y
        panel[:] = tool.put_chinese_text(panel, text, (pad, y), f, color=color)
        y += 28
        return y

    draw_text(f"[{batch}  {index}/{total}]", font, color=(0, 0, 200))
    draw_text(file_name, small_font)
    y += 6
    draw_text("识别结果：", small_font, color=(80, 80, 80))
    for n in names or ["（无）"]:
        draw_text(f"  · {n}", small_font, color=(60, 60, 60))
    y += 10

    buttons: list[tuple[float, tuple[int, int, int, int]]] = []
    button_specs: list[tuple[str, str, float, tuple[int, int, int]]] = [
        ("1", "1.00  全部正确", 1.0, (60, 180, 60)),
        ("9", "0.90  少量形容词不准确/误差较小", 0.9, (60, 200, 140)),
        ("7", "0.75  形容词有问题/误差较大", 0.75, (60, 180, 200)),
        ("5", "0.50  部分识别/名称有误", 0.5, (60, 140, 230)),
        ("0", "0.00  完全不识别/名词全错", 0.0, (200, 60, 60)),
    ]
    btn_h: int = 56
    gap: int = 10
    for key, label, score, bgr in button_specs:
        x1, y1 = pad, y
        x2, y2 = PANEL_W - pad, y + btn_h
        cv2.rectangle(panel, (x1, y1), (x2, y2), bgr, thickness=-1)
        panel[:] = tool.put_chinese_text(
            panel, f"[{key}] {label}", (x1 + 10, y1 + 14),
            font, color=(255, 255, 255))
        buttons.append((score, (x1, y1, x2, y2)))
        y = y2 + gap

    y += 6
    draw_text("q=跳过  e=结束批次", small_font, color=(120, 120, 120))
    return panel, buttons


def show_and_score(image_path: str, results: list[dict], font, small_font,
                   batch: str, index: int, total: int) -> float:
    """在 OpenCV 窗口里显示标注图 + 右侧按钮面板，键盘或鼠标打分。

    返回值：
        0~1   有效分数
        -1    跳过本张
        -2    结束本批次
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"  无法读取 {image_path}，记 0 分")
        return 0.0

    canvas: np.ndarray = _build_image_canvas(img, results, font, small_font)

    # 统一缩放到 TARGET_H，避免大图撑爆屏幕
    h, w = canvas.shape[:2]
    scale: float = TARGET_H / h
    if abs(scale - 1.0) > 1e-3:
        new_w: int = max(1, int(w * scale))
        new_h: int = TARGET_H
        canvas = cv2.resize(canvas, (new_w, new_h), interpolation=cv2.INTER_AREA)

    names: list[str] = [r["name"] for r in results]
    panel, buttons = _build_panel(canvas.shape[0], font, small_font,
                                 batch, index, total,
                                 os.path.basename(image_path), names)

    # 左右拼：图 + 面板
    view: np.ndarray = np.hstack([canvas, panel])

    # 窗口名必须用 ASCII：OpenCV Qt 后端的 setMouseCallback 按 Latin-1 匹配窗口名
    # （window_QT.cpp 的 QLatin1String），而窗口登记用的是 QString::fromUtf8，
    # 中文名（多字节 UTF-8）永远匹配不上，注册必然报 NULL window handler；
    # GTK/Win32 后端按原始字节 strcmp，ASCII 名在所有平台都稳。显示标题另设。
    win: str = "manual_score"
    try:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(win, view.shape[1], view.shape[0])
        cv2.imshow(win, view)
    except cv2.error:
        print("  （无法创建窗口）")
        return -1.0
    try:
        cv2.setWindowTitle(win, "手动打分")   # 窗口标题保留中文（仅显示用）
    except cv2.error:
        pass

    picked: dict = {"score": None}

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        # 面板在右侧，x 偏移量减去画布宽度
        offset_x: int = canvas.shape[1]
        for score, (x1, y1, x2, y2) in buttons:
            if x1 + offset_x <= x <= x2 + offset_x and y1 <= y <= y2:
                picked["score"] = score
                break

    # 注册鼠标回调。各平台后端行为不同：
    #   Windows（Win32 后端）/ X11（GTK、Qt-xcb 后端）：namedWindow 在调用线程
    #   里同步创建窗口并登记，返回即可注册；
    #   Wayland（Qt 后端）：窗口实体化被推迟到事件循环（waitKey）里，立刻
    #   注册会报 NULL window handler，需要先跑几帧 waitKey 再重试。
    # 直接注册失败时预热重试，仍失败则降级为纯键盘打分。
    if not _try_set_mouse_callback(win, on_mouse):
        for _ in range(10):
            cv2.waitKey(30)
        if not _try_set_mouse_callback(win, on_mouse):
            print("  （警告：鼠标回调注册失败，仍可用键盘快捷键打分）")

    while True:
        cv2.imshow(win, view)
        key: int = cv2.waitKey(30) & 0xFF

        if picked["score"] is not None:
            s: float = picked["score"]
            picked["score"] = None
            try:
                cv2.destroyWindow(win)
            except cv2.error:
                pass
            return s

        if key == 255 or key == -1:
            continue
        ch: str = chr(key).lower() if 0 <= key < 256 else ""
        if ch in SCORE_KEYS:
            try:
                cv2.destroyWindow(win)
            except cv2.error:
                pass
            return SCORE_KEYS[ch]
        if ch == "q":
            try:
                cv2.destroyWindow(win)
            except cv2.error:
                pass
            return -1.0
        if ch == "e":
            try:
                cv2.destroyWindow(win)
            except cv2.error:
                pass
            return -2.0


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
