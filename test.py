from typing import *
import os
import sys
import glob
import argparse
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ============================ 字体与文字绘制 ============================

def get_chinese_font(size: int = 24) -> ImageFont:
    """按当前平台查找系统中文字体，返回 ImageFont 对象。"""
    font_candidates: list[str] = []
    if sys.platform.startswith("win"):
        font_candidates += [
            "C:/Windows/Fonts/simhei.ttf",    # 黑体
            "C:/Windows/Fonts/msyh.ttc",      # 微软雅黑
            "C:/Windows/Fonts/simsun.ttc",    # 宋体
            "C:/Windows/Fonts/msyhbd.ttc",    # 微软雅黑粗体
        ]
    elif sys.platform == "darwin":
        font_candidates += [
            "/System/Library/Fonts/PingFang.ttc",          # 苹方
            "/System/Library/Fonts/STHeiti Medium.ttc",    # 华文黑体
            "/System/Library/Fonts/Hiragino Sans GB.ttc",  # 冬青黑体
            "/Library/Fonts/Arial Unicode.ttf",            # Arial Unicode MS
        ]
    else:
        font_candidates += [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",  # Noto CJK（Debian/Ubuntu）
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
            "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",  # 部分发行版路径
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",            # 文泉驿正黑
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",          # 文泉驿微米黑
            "/usr/share/fonts/truetype/arphic/uming.ttc",              # AR PL 明体
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
            "/usr/local/share/fonts/NotoSansCJK-Regular.ttc",          # 手动安装
        ]
        # 兜底扫描：覆盖字体装在非常规路径的发行版
        patterns: list[str] = ["*CJK*", "*wqy*", "*DroidSansFallback*",
                               "*hei*", "*song*", "*ming*"]
        for root in ("/usr/share/fonts", "/usr/local/share/fonts",
                     os.path.expanduser("~/.fonts"),
                     os.path.expanduser("~/.local/share/fonts")):
            for pat in patterns:
                for ext in (".ttc", ".ttf", ".otf"):
                    font_candidates += sorted(glob.glob(os.path.join(root, "**", pat + ext),
                                                        recursive=True))

    for font_path in font_candidates:
        try:
            return ImageFont.truetype(font_path, size)
        except (OSError, IOError):
            continue
    print("警告：未找到可用的中文字体，标签将显示为方块。请安装中文字体后重试：")
    print("      Linux:   sudo apt install fonts-noto-cjk   # 或 fonts-wqy-microhei")
    print("      macOS:   系统自带 PingFang；精简系统可装 Noto Sans CJK SC")
    print("      Windows: 需存在 C:/Windows/Fonts/simhei.ttf 或 msyh.ttc")
    try:
        return ImageFont.load_default(size=size)  # Pillow>=10.1 支持指定字号
    except TypeError:
        return ImageFont.load_default()


def put_chinese_text(img, text, position, font, color=(0, 0, 255), bg_color=None):
    """在 OpenCV 图像上绘制中文文字，可选白色背景框提高可读性。"""
    pil_img: Image.Image = Image.fromarray(
        cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw: ImageDraw.ImageDraw = ImageDraw.Draw(pil_img)
    if bg_color is not None:
        bbox: tuple[float, float, float, float] = draw.textbbox(
            position, text, font=font)
        draw.rectangle(bbox, fill=bg_color)
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# ============================ 预处理工具 ============================

def merge_close_vertices(approx: np.ndarray, threshold: float = 5.0) -> np.ndarray:
    """合并多边形拟合中距离过近的重复顶点。"""
    if len(approx) <= 1:
        return approx
    pts: np.ndarray = approx.reshape(-1, 2)
    merged: list[tuple[int, int]] = [pts[0]]
    for pt in pts[1:]:
        last: tuple[int, int] = merged[-1]
        if np.linalg.norm(pt - last) > threshold:
            merged.append(pt)
    # 首尾相连检查
    if len(merged) > 2 and np.linalg.norm(merged[0] - merged[-1]) < threshold:
        merged.pop()
    return np.array(merged, dtype=np.int32).reshape(-1, 1, 2)


def binarize_strokes(img: np.ndarray, scale_area: float) -> np.ndarray:
    """提取笔迹二值图（255=笔画）。Otsu 失败时退回自适应阈值。"""
    gray: np.ndarray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_ratio: float = float((binary > 0).mean())
    # Otsu 在极端背景（全黑/大片阴影）下会失效，退回局部自适应阈值
    if ink_ratio < 0.002 or ink_ratio > 0.30:
        block: int = max(15, (int(min(gray.shape)) // 20) * 2 + 1)
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, block, 8)
    # 去掉纸面噪点（小连通域）
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_noise: float = scale_area * 5e-5
    clean: np.ndarray = np.zeros_like(binary)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_noise:
            clean[labels == i] = 255
    return clean


def skeletonize(binary: np.ndarray) -> np.ndarray:
    """笔迹细化为单像素骨架，便于把交叉图形拆成独立笔画。"""
    if not hasattr(cv2, "ximgproc"):
        raise RuntimeError(
            "本脚本依赖 opencv-contrib 的细化算法，请安装：\n"
            "    pip install opencv-contrib-python")
    return cv2.ximgproc.thinning(binary)


# ============================ 骨架图：把交叉线条拆成笔画链 ============================

# 8 邻域，顺时针（从正上方开始），用于交叉数计算
RING8: tuple[tuple[int, int], ...] = (
    (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def _neighbors(p: tuple[int, int], mask: np.ndarray) -> list[tuple[int, int]]:
    """返回 (y, x) 的 8 邻域中属于 mask 的像素。"""
    y, x = p
    h, w = mask.shape
    out: list[tuple[int, int]] = []
    for dy, dx in RING8:
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx]:
            out.append((ny, nx))
    return out


def crossing_number(skel: np.ndarray) -> np.ndarray:
    """Rutovitz 交叉数：1=端点，2=普通点，>=3=交叉点。
    比直接数邻域个数稳定，不受 8 连通对角冗余影响。"""
    h, w = skel.shape
    src: np.ndarray = skel.astype(np.int32)
    pad: np.ndarray = np.pad(src, 1)
    acc: np.ndarray = np.zeros((h, w), np.int32)
    for i in range(8):
        dy0, dx0 = RING8[i]
        dy1, dx1 = RING8[(i + 1) % 8]
        a = pad[1 + dy0:h + 1 + dy0, 1 + dx0:w + 1 + dx0]
        b = pad[1 + dy1:h + 1 + dy1, 1 + dx1:w + 1 + dx1]
        acc += np.abs(a - b)
    return (acc // 2) * src


def _walk_chain(start: tuple[int, int], mask: np.ndarray,
                used: set[tuple[int, int]]) -> list[tuple[int, int]]:
    """沿 mask 从 start 走一条链，尽量保持前进方向（避免在交叉残留处掉头）。"""
    path: list[tuple[int, int]] = [start]
    used.add(start)
    prev: Optional[tuple[int, int]] = None
    cur: tuple[int, int] = start
    while True:
        cand: list[tuple[int, int]] = [q for q in _neighbors(cur, mask) if q not in used]
        if not cand:
            break
        if len(cand) == 1:
            nxt: tuple[int, int] = cand[0]
        else:
            if prev is None:
                d = np.array([cur[0] - start[0], cur[1] - start[1]], float)
                if np.linalg.norm(d) < 1e-6:
                    d = np.array([0.0, 1.0])
            else:
                d = np.array([cur[0] - prev[0], cur[1] - prev[1]], float)
            d /= np.linalg.norm(d) + 1e-9
            scores: list[tuple[float, tuple[int, int]]] = []
            for q in cand:
                v = np.array([q[0] - cur[0], q[1] - cur[1]], float)
                v /= np.linalg.norm(v) + 1e-9
                scores.append((float(np.dot(d, v)), q))
            nxt = max(scores)[1]
        prev, cur = cur, nxt
        used.add(cur)
        path.append(cur)
    return path


def build_stroke_graph(skel: np.ndarray) -> tuple[list[dict], list[dict]]:
    """把骨架拆成「交叉点节点 + 笔画链」。

    交叉点用膨胀合并成一簇（避免一个 X 拆成多个节点），链是节点之间的
    单像素折线。这样重叠图形的公共穿越点就被显式建模出来了。"""
    skel_bool: np.ndarray = skel > 0
    xnum: np.ndarray = crossing_number(skel_bool)
    junction: np.ndarray = (xnum >= 3) & skel_bool
    # 平缓交叉处的交叉点会分散成相距几个像素的一簇，用圆形膨胀把同一处
    # 交叉合并成一个节点，否则交叉点两侧会被误判成两个岔口
    zone_kernel: np.ndarray = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dilated: np.ndarray = cv2.dilate(junction.astype(np.uint8), zone_kernel)
    node_mask: np.ndarray = (dilated > 0) & skel_bool

    num_nodes, node_labels = cv2.connectedComponents(
        node_mask.astype(np.uint8), connectivity=8)
    nodes: list[dict] = []
    for i in range(1, num_nodes):
        ys, xs = np.nonzero(node_labels == i)
        nodes.append(dict(px=list(zip(ys.tolist(), xs.tolist())),
                          center=(float(xs.mean()), float(ys.mean()))))

    chain_mask: np.ndarray = skel_bool & ~node_mask
    num_chains, chain_labels = cv2.connectedComponents(
        chain_mask.astype(np.uint8), connectivity=8)
    chains: list[dict] = []
    for i in range(1, num_chains):
        ys, xs = np.nonzero(chain_labels == i)
        pix: list[tuple[int, int]] = list(zip(ys.tolist(), xs.tolist()))
        if len(pix) < 4:
            continue
        used: set[tuple[int, int]] = set()
        ends: list[tuple[int, int]] = [
            p for p in pix if len(_neighbors(p, chain_mask)) <= 1]
        for start in (ends if ends else [pix[0]]):
            if start in used:
                continue
            path: list[tuple[int, int]] = _walk_chain(start, chain_mask, used)
            if len(path) < 4:
                continue
            closed: bool = path[0] in _neighbors(path[-1], chain_mask)
            chains.append(dict(poly=path, closed=closed))
    return nodes, chains


def attach_chain_ends(chains: list[dict], nodes: list[dict],
                      radius: float = 8.0) -> None:
    """把每条链的两个端点登记到最近的交叉点节点（超出半径视为自由端）。"""
    for ch in chains:
        ends: list[tuple[Optional[int], float]] = []
        for e in (ch["poly"][0], ch["poly"][-1]):
            best, best_d = None, 1e9
            for ni, nd in enumerate(nodes):
                d: float = float(np.hypot(nd["center"][0] - e[1],
                                          nd["center"][1] - e[0]))
                if d < best_d:
                    best, best_d = ni, d
            ends.append((best if best_d <= radius else None, best_d))
        ch["ends"] = ends


def _tangent_away(poly: list[tuple[int, int]], end: int, k: int = 14) -> np.ndarray:
    """链端点处「离开节点」的单位切向量。"""
    seg = poly[:min(k, len(poly))] if end == 0 else poly[::-1][:min(k, len(poly))]
    p0 = np.array([seg[0][1], seg[0][0]], float)
    p1 = np.array([seg[-1][1], seg[-1][0]], float)
    v = p1 - p0
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def drop_duplicate_chains(chains: list[dict], tol: float = 6.5,
                          cover: float = 0.85) -> list[dict]:
    """去掉几乎重合的重复链（手绘回头重描会留下近乎平行的双线）。"""
    order: list[int] = sorted(range(len(chains)),
                              key=lambda i: -len(chains[i]["poly"]))
    kept: list[int] = []
    for i in order:
        a = np.array([[p[1], p[0]] for p in chains[i]["poly"]], float)
        duplicated: bool = False
        for j in kept:
            b = np.array([[p[1], p[0]] for p in chains[j]["poly"]], float)
            if abs(len(a) - len(b)) > 0.4 * max(len(a), len(b)):
                continue
            dist: np.ndarray = np.linalg.norm(
                a[:, None, :] - b[None, :, :], axis=2).min(axis=1)
            if float((dist < tol).mean()) > cover:
                duplicated = True
                break
        if not duplicated:
            kept.append(i)
    return [chains[i] for i in kept]


def pair_chain_ends(nodes: list[dict], chains: list[dict],
                    gap_radius: float = 40.0, gap_cost: float = 0.30) -> dict:
    """在每个交叉点上按「方向连续」两两配对链端点，再把靠得很近的自由端
    （笔迹断裂处）跨间隙接上，从而得到完整笔画的走向。"""
    pairing: dict[tuple[int, int], tuple[int, int]] = {}

    def match(items: list[tuple[int, int, np.ndarray]]):
        """返回最小总代价的两两匹配（允许舍掉一个端点）。"""
        if len(items) < 2:
            return [], 0.0
        best_pairs, best_cost = [], 1e18
        first = items[0]
        for j in range(1, len(items)):
            cost = 1.0 + float(np.dot(first[2], items[j][2]))
            rest = [x for t, x in enumerate(items) if t not in (0, j)]
            sub_pairs, sub_cost = match(rest)
            if cost + sub_cost < best_cost:
                best_cost = cost + sub_cost
                best_pairs = [(first, items[j])] + sub_pairs
        if len(items) % 2 == 1:
            for t in range(1, len(items)):
                rest = [x for t2, x in enumerate(items) if t2 != t]
                sub_pairs, sub_cost = match(rest)
                if sub_cost < best_cost:
                    best_cost, best_pairs = sub_cost, sub_pairs
        return best_pairs, best_cost

    for ni in range(len(nodes)):
        incident: list[tuple[int, int, np.ndarray]] = []
        for ci, ch in enumerate(chains):
            if ch["closed"]:
                continue
            for k in (0, 1):
                if ch["ends"][k][0] == ni:
                    incident.append((ci, k, _tangent_away(ch["poly"], k)))
        for a, b in match(incident)[0]:
            pairing[(a[0], a[1])] = (b[0], b[1])
            pairing[(b[0], b[1])] = (a[0], a[1])

    # 自由端跨间隙连接（手绘断笔、笔尖轻触断开的情况）
    free: list[tuple[int, int]] = []
    for ci, ch in enumerate(chains):
        if ch["closed"]:
            continue
        for k in (0, 1):
            if (ci, k) not in pairing:
                free.append((ci, k))
    gap_candidates: list[tuple[float, tuple[int, int], tuple[int, int]]] = []
    for i in range(len(free)):
        for j in range(i + 1, len(free)):
            ci, ki = free[i]
            cj, kj = free[j]
            if ci == cj:
                continue
            pi = chains[ci]["poly"][0] if ki == 0 else chains[ci]["poly"][-1]
            pj = chains[cj]["poly"][0] if kj == 0 else chains[cj]["poly"][-1]
            dist: float = float(np.hypot(pi[1] - pj[1], pi[0] - pj[0]))
            if dist > gap_radius:
                continue
            ui = _tangent_away(chains[ci]["poly"], ki)
            uj = _tangent_away(chains[cj]["poly"], kj)
            turn: float = 1.0 + float(np.dot(ui, uj))
            if turn > gap_cost:
                continue
            gap_candidates.append((turn + dist / gap_radius * 0.3,
                                   (ci, ki), (cj, kj)))
    for _, a, b in sorted(gap_candidates):
        if a in pairing or b in pairing:
            continue
        pairing[a] = b
        pairing[b] = a
    return pairing


def trace_strokes(chains: list[dict], pairing: dict) -> list[list[tuple[int, int]]]:
    """按配对关系把链串成完整笔画；闭合且面积不太小的就是图形轮廓。"""
    used: set[int] = set()
    loops: list[list[tuple[int, int]]] = []
    # 自身就是闭环的链（独立且不与任何图形相交）
    for ci, ch in enumerate(chains):
        if ch["closed"] and len(ch["poly"]) >= 8:
            loops.append(list(ch["poly"]))
            used.add(ci)
    for ci, ch in enumerate(chains):
        if ci in used:
            continue
        for start_end in (0, 1):
            if ci in used:
                break
            pts: list[tuple[int, int]] = []
            walked: list[int] = []
            cur, end = ci, start_end
            while True:
                walked.append(cur)
                poly = chains[cur]["poly"] if end == 0 else chains[cur]["poly"][::-1]
                pts.extend(poly if not pts else poly[1:])
                nxt = pairing.get((cur, 1 - end))
                if nxt is None or nxt[0] in walked:
                    break
                cur, end = nxt
                if cur == ci:
                    break
            used.update(walked)
            if len(pts) >= 8:
                loops.append(pts)
    return loops


# ============================ 几何计算工具 ============================

def angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    """计算两个向量夹角（度）。"""
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    cos = np.clip(cos, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def classify_triangle(approx: np.ndarray) -> str:
    """三角形 5 类细分：等边/等腰/直角/钝角/锐角。"""
    pts: np.ndarray = approx.reshape(3, 2).astype(np.float32)
    # 三边长
    sides: list[float] = sorted(np.linalg.norm(
        pts[(i + 1) % 3] - pts[i]) for i in range(3))
    a, b, c = sides  # a <= b <= c
    # 三个内角（用余弦定理）
    angles: list[float] = []
    for i in range(3):
        p0, p1, p2 = pts[i], pts[(i + 1) % 3], pts[(i + 2) % 3]
        v1: np.ndarray = p1 - p0
        v2: np.ndarray = p2 - p0
        angles.append(angle_between(v1, v2))
    max_angle: float = max(angles)
    min_side, max_side = sides[0], sides[2]

    # 优先级：等边 > 直角 > 钝角 > 等腰 > 锐角
    # 等边：三边变异系数（标准差/均值）足够小
    cv_sides: float = np.std(sides) / (np.mean(sides) + 1e-9)
    if cv_sides < 0.03:
        return "等边三角形"
    if abs(max_angle - 90) < 8:
        return "直角三角形"
    if max_angle > 90 + 12:
        return "钝角三角形"
    # 等腰：恰好两边等长（等边/直角/钝角已排除）
    ratios: list[float] = [sides[0] / sides[1],
                           sides[1] / sides[2], sides[0] / sides[2]]
    if any(0.9 < r < 1.1 for r in ratios):
        return "等腰三角形"
    return "锐角三角形"


def classify_quadrilateral(approx: np.ndarray) -> str:
    """四边形子分类：正方形/矩形/菱形/平行四边形/直角梯形/等腰梯形/普通梯形/四边形。"""
    pts: np.ndarray = approx.reshape(4, 2).astype(np.float32)
    # 四条边长度
    edges: list[float] = [np.linalg.norm(
        pts[(i + 1) % 4] - pts[i]) for i in range(4)]
    e0, e1, e2, e3 = edges
    max_e, min_e = max(edges), min(edges)
    # 四个内角
    angles: list[float] = []
    for i in range(4):
        v1: np.ndarray = pts[(i + 1) % 4] - pts[i]
        v2: np.ndarray = pts[(i - 1) % 4] - pts[i]
        angles.append(angle_between(v1, v2))
    has_right_angle: bool = all(abs(a - 90) < 15 for a in angles)
    all_sides_equal: bool = (max_e - min_e) / (min_e + 1e-9) < 0.15
    opposite_equal: bool = (abs(e0 - e2) / ((e0 + e2) / 2 + 1e-9) < 0.15
                            and abs(e1 - e3) / ((e1 + e3) / 2 + 1e-9) < 0.15)

    # 判断对边是否平行
    def is_parallel(a: int, b: int, c: int, d: int) -> bool:
        ang: float = angle_between(pts[b] - pts[a], pts[d] - pts[c])
        return ang < 15 or ang > 165

    p_top_bottom: bool = is_parallel(0, 1, 2, 3)
    p_left_right: bool = is_parallel(1, 2, 3, 0)

    if all_sides_equal and has_right_angle:
        return "正方形"
    if opposite_equal and has_right_angle:
        return "矩形"
    if all_sides_equal and not has_right_angle:
        return "菱形"
    if p_top_bottom and p_left_right:
        return "平行四边形"
    if p_top_bottom or p_left_right:
        # 梯形细分
        right_count: int = sum(1 for a in angles if abs(a - 90) < 15)
        if right_count >= 2:
            return "直角梯形"
        # 非平行边是否等长
        if p_top_bottom:
            leg_ratio: float = e1 / (e3 + 1e-9)
        else:
            leg_ratio: float = e0 / (e2 + 1e-9)
        if 0.9 < leg_ratio < 1.1:
            return "等腰梯形"
        return "普通梯形"
    return "四边形"


def find_corners(pts: np.ndarray, k: int = 8, threshold: float = 35.0,
                 min_sep: int = 12) -> list[int]:
    """在闭合轮廓上找尖角（转角突变的点），返回按顺序排列的下标。"""
    n: int = len(pts)
    if n < 4 * k:
        return []
    back: np.ndarray = pts - np.roll(pts, k, axis=0)
    fwd: np.ndarray = np.roll(pts, -k, axis=0) - pts
    denom: np.ndarray = (np.linalg.norm(back, axis=1)
                         * np.linalg.norm(fwd, axis=1) + 1e-9)
    cos: np.ndarray = np.clip((back * fwd).sum(axis=1) / denom, -1.0, 1.0)
    turn: np.ndarray = np.degrees(np.arccos(cos))
    corners: list[int] = []
    for i in np.argsort(-turn):
        if turn[i] < threshold:
            break
        if all(min(abs(int(i) - j), n - abs(int(i) - j)) >= min_sep for j in corners):
            corners.append(int(i))
    return sorted(corners)


def segment_bend(pts: np.ndarray, s: int, e: int) -> float:
    """轮廓上 s→e 段的拱度：该段到首尾弦的最大距离 / 弦长。"""
    n: int = len(pts)
    seg: np.ndarray = pts[s:e + 1] if e > s else np.vstack([pts[s:], pts[:e + 1]])
    a, b = pts[s % n], pts[e % n]
    chord: float = float(np.linalg.norm(b - a))
    if chord < 1e-6 or len(seg) < 2:
        return 0.0
    ab: np.ndarray = b - a
    proj: np.ndarray = np.clip(((seg - a) @ ab) / (chord * chord), 0.0, 1.0)
    closest: np.ndarray = a + proj[:, None] * ab
    return float(np.linalg.norm(seg - closest, axis=1).max()) / chord


def detect_sector(contour: np.ndarray, peri: float) -> Optional[str]:
    """扇形检测：边界由「一条笔直边 + 一段弧」或「两条笔直半径 + 一段弧」构成。

    手绘弧线既不圆也不规则，所以不用「共圆」判据，而是先用转角找尖角，
    再逐段衡量拱度：除了要么笔直要么拱起之外，不应出现更多棱边。"""
    if peri <= 0:
        return None
    pts: np.ndarray = contour.reshape(-1, 2).astype(np.float32)
    if len(pts) < 32:
        return None
    corners: list[int] = find_corners(pts)
    if len(corners) not in (2, 3):
        return None
    m: int = len(corners)
    bends: list[float] = [segment_bend(pts, corners[i], corners[(i + 1) % m])
                          for i in range(m)]
    straight: int = sum(1 for b in bends if b < 0.06)
    curved: int = sum(1 for b in bends if b > 0.10)
    if straight == m - 1 and curved == 1:
        return "扇形"
    return None


def classify_circle_or_ellipse(contour: np.ndarray, area: float, peri: float) -> str:
    """通过圆度 + 填充率 + 长短轴比综合判断圆形/椭圆。"""
    circularity: float = 4 * np.pi * area / (peri * peri) if peri > 0 else 0
    rect: tuple[tuple[float, float], tuple[float, float],
                float] = cv2.minAreaRect(contour)
    w, h = rect[1]
    if w == 0 or h == 0:
        return "其他"
    aspect: float = max(w, h) / (min(w, h) + 1e-9)
    fill_ratio: float = area / (w * h + 1e-9)
    # 外接圆半径 / 近似内切圆半径（用短边一半）
    _, r_outer = cv2.minEnclosingCircle(contour)
    r_inner: float = min(w, h) / 2.0
    concentric_ratio: float = r_outer / (r_inner + 1e-9)

    is_circle: bool = (circularity > 0.85 and fill_ratio > 0.75
                       and concentric_ratio < 1.15 and aspect < 1.3)
    if is_circle:
        return "圆形"
    if aspect > 1.3 and circularity > 0.6:
        return "椭圆"
    return "其他"


def classify_shape(points: np.ndarray) -> str:
    """对一条闭合笔画（(N,2) 的 (x,y) 点序列）做形状分类。

    与旧版的区别：这里吃的是拆分后的单个图形轮廓，因此重叠图形
    也能各自独立判断，而不是被当成一个整体的外轮廓。"""
    contour: np.ndarray = points.reshape(-1, 1, 2).astype(np.int32)
    area: float = abs(cv2.contourArea(contour))
    if area < 1:
        return "其他"
    peri: float = cv2.arcLength(contour, True)
    hull: np.ndarray = cv2.convexHull(contour)
    hull_area: float = abs(cv2.contourArea(hull)) + 1e-9
    solidity: float = area / hull_area
    circularity: float = 4 * np.pi * area / (peri * peri + 1e-9)

    # 1) 圆 / 椭圆：凸、接近正圆
    if solidity > 0.92 and circularity > 0.80:
        name: str = classify_circle_or_ellipse(contour, area, peri)
        if name != "其他":
            return name

    # 2) 扇形：两条半径夹一段弧
    if solidity > 0.90:
        sector: Optional[str] = detect_sector(contour, peri)
        if sector:
            return sector

    # 3) 明显凹陷又不是扇形的，不在本脚本识别的图形范围内
    if solidity < 0.85:
        return "其他"

    # 4) 多边形：按顶点数细分
    hull_peri: float = cv2.arcLength(hull, True)
    approx: np.ndarray = cv2.approxPolyDP(hull, 0.015 * hull_peri, True)
    approx = merge_close_vertices(approx, threshold=max(3.0, hull_peri * 0.005))
    vertices: int = len(approx)
    if vertices == 3:
        return classify_triangle(approx)
    if vertices == 4:
        return classify_quadrilateral(approx)
    if vertices == 5:
        return "五边形"
    if vertices == 6:
        return "六边形"
    if vertices == 7:
        return "七边形"
    if vertices == 8:
        return "八边形"
    return classify_circle_or_ellipse(hull, area, peri)


# ============================ 可视化 ============================

SHAPE_COLORS = {
    # 三角形（暖色系）
    "等边三角形": (0, 165, 255),
    "等腰三角形": (0, 255, 255),
    "直角三角形": (0, 255, 128),
    "钝角三角形": (0, 200, 200),
    "锐角三角形": (0, 220, 220),
    # 平行四边形类
    "正方形": (0, 255, 0),
    "矩形": (0, 200, 0),
    "菱形": (255, 0, 255),
    "平行四边形": (255, 200, 0),
    # 梯形（青蓝色系）
    "直角梯形": (0, 200, 255),
    "等腰梯形": (0, 150, 255),
    "普通梯形": (0, 220, 220),
    "四边形": (0, 150, 150),
    # 多边形
    "五边形": (255, 100, 0),
    "六边形": (100, 0, 255),
    "七边形": (200, 0, 150),
    # 曲线类
    "圆形": (0, 0, 255),
    "椭圆": (255, 0, 100),
    "扇形": (0, 140, 255),
    "其他": (128, 128, 128),
}


def draw_stats_panel(img: np.ndarray, stats: dict[str, int], font: ImageFont) -> np.ndarray:
    """在右上角叠加半透明统计信息面板。"""
    h, w = img.shape[:2]
    panel_w = 200
    line_h = 26
    panel_h = 36 + (len(stats) + 1) * line_h
    x0, y0 = w - panel_w - 10, 10
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w,
                  y0 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    img = put_chinese_text(img, "识别统计", (x0 + 12, y0 + 6),
                           font, color=(255, 255, 255))
    total = 0
    for i, (k, v) in enumerate(stats.items()):
        total += v
        color = SHAPE_COLORS.get(k, (255, 255, 255))
        img = put_chinese_text(
            img, f"{k}: {v}", (x0 + 12, y0 + 32 + i * line_h), font, color=color)
    img = put_chinese_text(
        img, f"总计: {total}", (x0 + 12, y0 + panel_h - line_h), font, color=(0, 255, 255))
    return img


# ============================ 主识别流程 ============================

def find_shape_loops(img: np.ndarray, min_area_ratio: float = 0.001
                     ) -> list[list[tuple[int, int]]]:
    """识别流程：笔迹二值化 → 细化 → 拆笔画链 → 按方向连续性重新组装成
    完整闭合笔画。重叠处交叉的线条会在交叉点被正确分流，因此每个图形
    都能独立得到自己的轮廓。"""
    h, w = img.shape[:2]
    img_area: float = float(h * w)
    binary: np.ndarray = binarize_strokes(img, img_area)
    skel: np.ndarray = skeletonize(binary)
    nodes, chains = build_stroke_graph(skel)
    attach_chain_ends(chains, nodes)
    chains = drop_duplicate_chains(chains)
    attach_chain_ends(chains, nodes)
    pairing: dict = pair_chain_ends(nodes, chains)
    loops: list[list[tuple[int, int]]] = trace_strokes(chains, pairing)

    min_area: float = img_area * min_area_ratio
    result: list[list[tuple[int, int]]] = []
    for pts in loops:
        contour = np.array([[p[1], p[0]] for p in pts], np.int32).reshape(-1, 1, 2)
        area: float = abs(cv2.contourArea(contour))
        if area < min_area:
            continue  # 交叉点残留的小环、笔尖回勾等噪声
        peri: float = cv2.arcLength(contour, True)
        if peri > 0 and area / (peri * peri) < 1e-4:
            continue  # 极端狭长的细条
        result.append(pts)
    return result


def detect_shapes(image_path: str, min_area_ratio: float = 0.001,
                  save: bool = False, show: bool = True) -> None:
    # 1. 读取图像
    img = cv2.imread(image_path)
    if img is None:
        print(f"错误：无法读取图像文件 '{image_path}'")
        return
    output_img = img.copy()
    font = get_chinese_font(size=22)
    small_font = get_chinese_font(size=18)

    # 2. 拆分笔画，得到每个图形自己的闭合轮廓
    loops = find_shape_loops(img, min_area_ratio=min_area_ratio)

    stats: dict[str, int] = {}
    for pts in loops:
        points: np.ndarray = np.array([[p[1], p[0]] for p in pts], np.int32)
        shape_name: str = classify_shape(points)
        if shape_name == "其他":
            continue  # 不属于可识别图形，不输出
        stats[shape_name] = stats.get(shape_name, 0) + 1

        # 3. 绘制轮廓与标签
        color: tuple[int, int, int] = SHAPE_COLORS.get(shape_name, (0, 255, 0))
        cv2.polylines(output_img, [points.reshape(-1, 1, 2)], True, color, 2)
        x, y, bw, bh = cv2.boundingRect(points.reshape(-1, 1, 2))
        ty: int = max(y - 26, 18)
        output_img = put_chinese_text(
            output_img, shape_name, (x, ty), font,
            color=color, bg_color=(255, 255, 255)
        )

    # 4. 叠加统计面板
    output_img: np.ndarray = draw_stats_panel(output_img, stats, small_font)

    # 5. 打印统计
    print("--- 识别统计结果 ---")
    total = 0
    for k, v in stats.items():
        print(f"{k}: {v} 个")
        total += v
    print(f"总计: {total} 个")
    print("--------------------")

    # 6. 保存 / 显示
    if save:
        base, ext = os.path.splitext(image_path)
        out_path = f"{base}_result{ext}"
        cv2.imwrite(out_path, output_img)
        print(f"结果已保存到: {out_path}")

    if show:
        try:
            cv2.imshow("Shape Detection", output_img)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except cv2.error:
            print("警告：无法显示窗口（可能无 GUI），结果已自动保存。")
            if not save:
                base, ext = os.path.splitext(image_path)
                out_path: str = f"{base}_result{ext}"
                cv2.imwrite(out_path, output_img)
                print(f"结果已自动保存到: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="几何形状识别（支持相互重叠的图形）")
    parser.add_argument("image", nargs="?", default="test.png", help="输入图像路径")
    parser.add_argument("--save", action="store_true", help="保存结果图像")
    parser.add_argument("--min-area-ratio", type=float, default=0.001,
                        help="最小面积占图像面积比例（默认 0.001）")
    parser.add_argument("--no-show", action="store_true", help="不显示窗口")
    args: argparse.Namespace = parser.parse_args()
    detect_shapes(
        args.image,
        min_area_ratio=args.min_area_ratio,
        save=args.save,
        show=not args.no_show,
    )
