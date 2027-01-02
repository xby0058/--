from typing import *
import os
import sys
import glob
import math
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
    """在 OpenCV 图像上绘制中文文字，可选背景框提高可读性。"""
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


def binarize_strokes(img: np.ndarray, img_area: float) -> np.ndarray:
    """提取笔迹二值图（255=笔画）。

    用「局部纸面亮度 − 像素灰度」的对比度判定笔迹，而不是固定灰度阈值：
    同一张照片里笔压轻重差别很大（淡的那条边比浓的那条浅几十个灰阶），
    全局阈值要么漏掉淡笔迹、要么把纸上深浅不均的阴影整片当笔迹。局部背景
    用大核中值滤波估计，纸张明暗渐变被抵消掉。"""
    gray: np.ndarray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    background: np.ndarray = cv2.medianBlur(gray, 31)
    contrast: np.ndarray = background.astype(np.int16) - gray.astype(np.int16)
    # 参考强度取高分位：最浓的笔迹与纸面反光的对比度，阈值取其一部分
    reference: float = float(np.percentile(contrast, 99.5))
    # 双阈值（滞回）：强像素作种子，弱像素只要与种子连通就保留。既收得住淡
    # 到快看不见的一段边（它一定连着浓的那部分），又不会把纸面纹理、擦过的
    # 铅笔痕这类「局部偏暗但从头到尾都不浓」的区域收进来
    strong: np.ndarray = contrast > max(24.0, 0.55 * reference)
    weak: np.ndarray = contrast > max(14.0, 0.18 * reference)
    num_w, weak_labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    seeded: np.ndarray = np.zeros(num_w, bool)
    seeded[np.unique(weak_labels[strong])] = True
    seeded[0] = False
    binary: np.ndarray = np.where(seeded[weak_labels], 255, 0).astype(np.uint8)
    # 笔压不匀时笔画会断成一串米粒状的小段，先做一次很小的闭运算把 1~2px 的
    # 缝隙接上，否则骨架化后每条边都碎成几十段，配对无从下手
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    # 去掉纸面噪点（小连通域）与整片深色区域（书脊、桌面、浓重阴影不是笔迹）
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    min_noise: float = img_area * 5e-5
    thickness: np.ndarray = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    clean: np.ndarray = np.zeros_like(binary)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < min_noise:
            continue
        comp: np.ndarray = labels == i
        # 笔迹半宽只有几个像素；半宽很大的是成片深色区域，骨架化后会在其内部
        # 的亮缝上绕出假轮廓（例如拍进画面的书脊、桌面）
        if float(thickness[comp].max()) > 14.0:
            continue
        clean[comp] = 255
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

    交叉点用圆形膨胀合并成一簇（一个 X 交叉只算一个节点），链是节点之间
    的单像素折线。重叠图形的公共穿越点因此被显式建模出来。"""
    skel_bool: np.ndarray = skel > 0
    xnum: np.ndarray = crossing_number(skel_bool)
    junction: np.ndarray = (xnum >= 3) & skel_bool
    # 平缓交叉处的交叉点会分散成相距几个像素的一簇，先合并成一个节点，
    # 否则交叉点两侧会被误判成两个岔口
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
        # 闭环没有端点，只能从任意一点出发单向走，遇到对角捷径抄近路时会提前
        # 停下，剩下的残段要么漏掉要么接不上；这里把没走到的像素继续走完
        for start in pix:
            if start in used:
                continue
            path = _walk_chain(start, chain_mask, used)
            if len(path) < 4:
                continue
            closed = path[0] in _neighbors(path[-1], chain_mask)
            chains.append(dict(poly=path, closed=closed))
    return nodes, chains


def _merge_close_nodes(nodes: list[dict], max_dist: float = 14.0) -> list[dict]:
    """把相距很近的交叉点合成一个。

    两条笔画以小角度相交、或者相交处有毛刺时，同一个交叉会被切成相距十来个
    像素的两三个小簇，每个簇只剩两条链：这种「两链节点」谁也不会分流，两个
    图形就被串成一条环。合成一个节点，四条链才在同一张桌子上配对。"""
    merged: list[dict] = []
    for nd in nodes:
        for other in merged:
            d: float = float(np.hypot(nd["center"][0] - other["center"][0],
                                      nd["center"][1] - other["center"][1]))
            if d <= max_dist:
                other["px"].extend(nd["px"])
                other["center"] = (float(np.mean([p[1] for p in other["px"]])),
                                   float(np.mean([p[0] for p in other["px"]])))
                break
        else:
            merged.append(dict(px=list(nd["px"]), center=tuple(nd["center"])))
    return merged


def _merge_tiny_connector_nodes(nodes: list[dict], chains: list[dict],
                                max_chain_len: float = 18.0,
                                max_dist: float = 25.0) -> list[dict]:
    """把被极短链连着的近节点合成一个交叉区。

    密集交叉处一个交叉区会被切成相距十几二十像素的两三个小节点，节点之间只剩
    一条几像素长的链（16.jpg 的圆/六边形/四边形交会处）。这种短链不是真实的
    笔画，而是交叉区里的骨架残留；先合并节点，随后 drop_spur_chains 会把两端
    落在同一节点的短链剔掉，配对才能按各图形自己的走向分流。只合并「短链相连
    且整簇节点都很紧凑」的节点，避免把沿一条边排开的多个独立交叉点并在一起。"""
    parent: list[int] = list(range(len(nodes)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for ch in chains:
        ni = ch["ends"][0][0]
        nj = ch["ends"][1][0]
        if ni is None or nj is None or ni == nj:
            continue
        pts: np.ndarray = np.array([[p[1], p[0]] for p in ch["poly"]], float)
        length: float = float(
            np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        if length > max_chain_len:
            continue
        d: float = float(np.hypot(
            nodes[ni]["center"][0] - nodes[nj]["center"][0],
            nodes[ni]["center"][1] - nodes[nj]["center"][1]))
        if d > max_dist:
            continue
        ra, rb = find(ni), find(nj)
        if ra != rb:
            parent[rb] = ra
    groups: dict[int, list[int]] = {}
    for i in range(len(nodes)):
        groups.setdefault(find(i), []).append(i)
    # 只有整簇节点都挤在一小块地方（任意两中心距都不超过 max_dist）才是「一个
    # 交叉区被切碎」；沿一条边串成一长串的多节点不能并（17.jpg 的平行四边形
    # 就是 4 个节点沿边排开，并掉会丢两个图形）
    def compact(members: list[int]) -> bool:
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                ca = nodes[members[a]]["center"]
                cb = nodes[members[b]]["center"]
                if float(np.hypot(ca[0] - cb[0], ca[1] - cb[1])) > max_dist:
                    return False
        return True

    merge_roots = {root for root, members in groups.items()
                   if len(members) >= 2 and compact(members)}
    if not merge_roots:
        return nodes
    merged: list[dict] = []
    for root, members in groups.items():
        if root not in merge_roots:
            for i in members:
                merged.append(dict(px=list(nodes[i]["px"]),
                                   center=nodes[i]["center"]))
            continue
        px: list[tuple[int, int]] = []
        for i in members:
            px.extend(nodes[i]["px"])
        merged.append(dict(
            px=px,
            center=(float(np.mean([p[1] for p in px])),
                    float(np.mean([p[0] for p in px])))))
    return merged


def attach_chain_ends(chains: list[dict], nodes: list[dict],
                      radius: float = 22.0) -> None:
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


def _tangent_away(poly: list[tuple[int, int]], end: int, k: int = 10,
                  node_center: Optional[tuple[float, float]] = None
                  ) -> np.ndarray:
    """链端点处「离开节点」的单位切向量。

    节点区被膨胀过，链端常停在节点区外沿、离节点中心十几到二十像素；这时
    链会从节点区里穿过再露出一小截。按端点倒推的方向指向节点，正好反了，
    会让同一笔的两半被配到别的图形上去（23.jpg 的圆弧）。若节点中心在链上
    的最近点明显不在端点，说明端点越过了节点，方向取反。切线窗口取 10 个点：
    窗口太长会把拐角附近另一条笔画的走向平均进来（1.jpg 的半圆会被配到别处）。"""
    seg = poly[:min(k, len(poly))] if end == 0 else poly[::-1][:min(k, len(poly))]
    p0 = np.array([seg[0][1], seg[0][0]], float)
    p1 = np.array([seg[-1][1], seg[-1][0]], float)
    v = p1 - p0
    if node_center is not None:
        pts = np.array([[p[1], p[0]] for p in poly], float)
        dist = np.linalg.norm(pts - np.array(node_center, float), axis=1)
        j = int(np.argmin(dist))
        end_idx = 0 if end == 0 else len(poly) - 1
        if j != end_idx and abs(j - end_idx) >= 8 \
                and dist[end_idx] - dist[j] > 8.0:
            v = -v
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


def drop_spur_chains(chains: list[dict], max_len: float = 20.0) -> list[dict]:
    """去掉挂在交叉点上的短须（笔锋冲出拐角留下的小尾巴、骨架毛刺）。

    短须的方向常常正好对着某条主笔画，会在配对时把「该接哪条链」的决定抢走，
    让主轮廓在拐角处断开；它的自由端还会被跨间隙桥接拉成穿越图形内部的弦。
    两头落在两个不同交叉点上的短链是真正的连接件，保留；两头都落在同一个
    节点上的短链是交叉区里被切碎的骨架残片，会抢走配对，剔除。"""
    kept: list[dict] = []
    for ch in chains:
        poly = np.array([[p[1], p[0]] for p in ch["poly"]], float)
        length: float = float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum())
        free: int = sum(1 for end in ch["ends"] if end[0] is None)
        ends = [ch["ends"][0][0], ch["ends"][1][0]]
        same_node: bool = ends[0] is not None and ends[0] == ends[1]
        if not ch["closed"] and length < max_len and (free >= 1 or same_node):
            continue
        kept.append(ch)
    return kept


def pair_chain_ends(nodes: list[dict], chains: list[dict],
                    gap_radius: float = 40.0, gap_cost: float = 0.30) -> dict:
    """在每个交叉点上按「方向连续」两两配对链端点，再把靠得很近的自由端
    （笔迹断裂处）跨间隙接上，从而还原出完整笔画的走向。"""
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
                    incident.append((ci, k, _tangent_away(
                        ch["poly"], k, node_center=nodes[ni]["center"])))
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
            # 断口在拐角上时两条边的方向本来就差很多（直角处差 90°），离得近的
            # 断口不能只认「方向几乎共线」，否则每个拐角断笔都会让轮廓闭不上
            limit: float = gap_cost if dist > 25.0 else 1.40
            if turn > limit:
                continue
            gap_candidates.append((turn + dist / gap_radius * 0.3,
                                   (ci, ki), (cj, kj)))
    for _, a, b in sorted(gap_candidates):
        if a in pairing or b in pairing:
            continue
        pairing[a] = b
        pairing[b] = a
    # 兜底：细长三角形的尖端两条边几乎平行，方向判据认不出来，但两个端点
    # 只差十几个像素，那就是同一个角的收笔处，直接接上
    rest: list[tuple[tuple[int, int], tuple[int, int], float]] = []
    for i in range(len(free)):
        for j in range(i + 1, len(free)):
            ci, ki = free[i]
            cj, kj = free[j]
            if ci == cj or (ci, ki) in pairing or (cj, kj) in pairing:
                continue
            pi = chains[ci]["poly"][0] if ki == 0 else chains[ci]["poly"][-1]
            pj = chains[cj]["poly"][0] if kj == 0 else chains[cj]["poly"][-1]
            dist = float(np.hypot(pi[1] - pj[1], pi[0] - pj[0]))
            if dist <= 18.0:
                rest.append(((ci, ki), (cj, kj), dist))
    for a, b, _ in sorted(rest, key=lambda r: r[2]):
        if a in pairing or b in pairing:
            continue
        pairing[a] = b
        pairing[b] = a
    return pairing


def trace_strokes(chains: list[dict], pairing: dict,
                  close_tol: float = 36.0) -> list[list[tuple[int, int]]]:
    """按配对关系把链串成完整笔画，返回每笔画的有序像素序列。

    只有首尾真正接上的轨迹才算闭合图形：手绘漏笔、配对失败都会留下走不到
    起点的开口轨迹，把这种开口轨迹当成闭合轮廓会用一条弦横穿图形，凭空造出
    三角形、扇形一类的假图形。"""
    used: set[int] = set()
    loops: list[list[tuple[int, int]]] = []
    # 自身就是闭环的链（不与任何图形相交的独立轮廓）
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
            used.update(walked)
            if len(pts) < 8:
                continue
            gap: float = float(np.hypot(pts[0][1] - pts[-1][1],
                                        pts[0][0] - pts[-1][0]))
            # 允许小缺口：手绘收笔总会差几个像素，重叠处分流也可能漏一小段。
            # 缺口只占周长很小一部分时补一条短弦影响不大；缺口很大则说明这条
            # 轨迹根本没走完一圈，补弦会横穿图形内部、凭空造出假图形。
            span: float = float(np.linalg.norm(np.diff(
                np.array([[p[1], p[0]] for p in pts], float), axis=0),
                axis=1).sum()) if len(pts) > 1 else 0.0
            if gap <= max(close_tol, 0.18 * span):
                loops.append(pts)
    return loops


# ============================ 几何计算工具 ============================

def angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    """计算两个向量夹角（度）。"""
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    cos = np.clip(cos, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def side_lengths(pts: np.ndarray) -> list[float]:
    """多边形的边长列表。"""
    n: int = len(pts)
    return [float(np.linalg.norm(pts[(i + 1) % n] - pts[i])) for i in range(n)]


def interior_angles(pts: np.ndarray) -> list[float]:
    """多边形的内角列表（度）。"""
    n: int = len(pts)
    angles: list[float] = []
    for i in range(n):
        v1: np.ndarray = pts[(i + 1) % n] - pts[i]
        v2: np.ndarray = pts[(i - 1) % n] - pts[i]
        angles.append(angle_between(v1, v2))
    return angles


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


# ============================ 形状分类（含细分与特性） ============================

TRIANGLE_TRAITS: dict[str, str] = {
    "等边": "三条边相等，三个内角都是 60°",
    "等腰": "两条边相等，两个底角相等",
    "直角": "有一个内角是 90°",
    "钝角": "有一个内角大于 90°",
    "锐角": "三个内角都小于 90°",
}

QUAD_TRAITS: dict[str, str] = {
    "正方形": "四边相等，四个内角都是直角",
    "长方形": "对边相等，四个内角都是直角",
    "菱形": "四边相等，对角相等",
    "平行四边形": "两组对边分别平行且相等",
    "等腰梯形": "两腰相等，同一底上的两个底角相等",
    "直角梯形": "有一条腰垂直于上、下底",
    "普通梯形": "只有一组对边平行",
    "四边形": "一般四边形",
}


def triangle_traits(sides: list[float], angles: list[float]) -> list[str]:
    """三角形特性：等边 / 等腰 / 直角 / 钝角 / 锐角（可组合）。"""
    s: list[float] = sorted(sides)
    cv_sides: float = float(np.std(s) / (np.mean(s) + 1e-9))
    max_angle: float = max(angles)
    traits: list[str] = []
    is_equilateral: bool = cv_sides < 0.05
    if is_equilateral:
        traits.append("等边")
        return traits
    # 等腰：存在两边之比接近 1。
    # 直角三角形的两条直角边常常一长一短（690 vs 283），但斜边与长边的
    # 偏差可能也只有 7%（690 vs 639），被误判成「等腰直角」。改用严格的
    # 对称检测：最短边与中间边接近（底等腰），或最长边与中间边接近（顶等腰），
    # 且偏差 < 5% 才算等腰。
    def _close(a: float, b: float) -> bool:
        return abs(a - b) / ((a + b) / 2) < 0.05
    if _close(s[0], s[1]) or _close(s[1], s[2]):
        traits.append("等腰")
    if abs(max_angle - 90) <= 6:
        traits.append("直角")
    elif max_angle > 96:
        traits.append("钝角")
    elif max_angle < 84:
        traits.append("锐角")
    if not traits:
        traits.append("锐角")
    return traits


def classify_quadrilateral(pts: np.ndarray, right_tol: float = 10.0,
                           parallel_tol: float = 15.0,
                           comp_tol: float = 12.0,
                           photo: bool = False) -> str:
    """四边形子分类：正方形/长方形/菱形/平行四边形/直角梯形/等腰梯形/普通梯形/四边形。

    right_tol / parallel_tol / comp_tol 是直角、平行与「对角互补」的容差：手绘
    按 10°/15°/12°，照片里的实物被透视拉过，容差要放宽。"""
    edges: list[float] = side_lengths(pts)
    e0, e1, e2, e3 = edges
    max_e, min_e = max(edges), min(edges)
    angles: list[float] = interior_angles(pts)
    has_right_angle: bool = all(abs(a - 90) < right_tol for a in angles)
    all_sides_equal: bool = (max_e - min_e) / (min_e + 1e-9) < 0.15
    opposite_equal: bool = (abs(e0 - e2) / ((e0 + e2) / 2 + 1e-9) < 0.18
                            and abs(e1 - e3) / ((e1 + e3) / 2 + 1e-9) < 0.18)
    # 平行四边形的对边必须基本等长：照片的平行容差放到 25° 后，直角梯形那条斜腰
    # 只差二十来度也会被当成平行，靠对边长度把两者分开
    opposite_close: bool = (abs(e0 - e2) / ((e0 + e2) / 2 + 1e-9) < 0.25
                            and abs(e1 - e3) / ((e1 + e3) / 2 + 1e-9) < 0.25)

    def is_parallel(a: int, b: int, c: int, d: int) -> bool:
        ang: float = angle_between(pts[b] - pts[a], pts[d] - pts[c])
        return ang < parallel_tol or ang > 180 - parallel_tol

    p01_23: bool = is_parallel(0, 1, 2, 3)
    p12_30: bool = is_parallel(1, 2, 3, 0)

    # 照片里长方形被斜着拍会「近大远小」：两对对边各自略收敛（都在平行容差内），
    # 但对边长度明显不等，角度也会被透视拉偏到 90°±二十度。这不是真的梯形，
    # 而是长方形的透视投影。真正的梯形只有一组对边平行；真正的平行四边形
    # 对边长度接近，另有分支判定。
    if photo and p01_23 and p12_30 and not opposite_close \
            and all(abs(a - 90.0) < 22.0 for a in angles):
        return "长方形"

    if all_sides_equal and has_right_angle:
        return "正方形"
    if opposite_equal and has_right_angle:
        return "长方形"
    if all_sides_equal and not has_right_angle:
        return "菱形"
    if p01_23 and p12_30 and opposite_close:
        return "平行四边形"
    if p01_23 or p12_30:
        right_count: int = sum(1 for a in angles if abs(a - 90) < right_tol)
        if right_count >= 2:
            return "直角梯形"
        # 只要有一组对边平行，两条腰两端的角就必然互补（平行线同旁内角），按相邻
        # 角判「存在互补角对」对任何梯形都成立，区分不了任何东西。等腰梯形真正的
        # 角度特征是圆内接四边形：两组「对角」互补（如 68+112=180），配合两腰等长
        # 才能判等腰。直角梯形不是圆内接四边形，对角互补这一条正好挡住腰长差了
        # 一成的直角梯形被 0.85~1.18 的腰长容差放进来。
        leg_ratio: float = (e1 / (e3 + 1e-9)) if p01_23 else (e0 / (e2 + 1e-9))
        diag_comp: list[bool] = [
            abs(angles[i] + angles[(i + 2) % 4] - 180.0) < comp_tol for i in range(2)]
        if 0.85 < leg_ratio < 1.18 and sum(diag_comp) >= 2:
            return "等腰梯形"
        # 照片倾斜会把直角梯形的底角拉成 74°/106°，落不进 ±right_tol 的直角容差。
        # 放宽到 18° 再数一次：直角梯形本来就有两个 90°（垂直于底的那条腰两端），
        # 倾斜后仍成对地靠近 90°；普通梯形的两条腰都不垂直，凑不出两个
        loose_right: int = sum(1 for a in angles if abs(a - 90) < 18.0)
        if loose_right >= 2:
            return "直角梯形"
        return "普通梯形"
    return "四边形"


def corner_interior_angle(pts: np.ndarray, idx: int, k: int = 20) -> float:
    """角点在轮廓上的内角（度）：用前后各 k 个点的方向估算。"""
    n: int = len(pts)
    v1: np.ndarray = pts[idx] - pts[(idx - k) % n]
    v2: np.ndarray = pts[(idx + k) % n] - pts[idx]
    return 180.0 - angle_between(v1, v2)


def detect_semicircle(pts: np.ndarray, corners: list[int],
                      area: float) -> Optional[dict]:
    """半圆检测：一条笔直的直径 + 一段以直径中点为圆心的半圆弧。

    只要两个角点（弧的两端），拱度接近 0.5（矢高约等于半个弦长）且弧上的点
    到弦中点距离都约等于半弦长。两条边夹成的尖角（比如三角形漏检了一个角）
    也会出现 0.5 左右的拱度，但它到弦中点的距离差得远，会被这一步挡掉。"""
    a, b = corners
    chord: float = float(np.linalg.norm(pts[b] - pts[a]))
    if chord < 16:
        return None
    bend_ab: float = segment_bend(pts, a, b)
    bend_ba: float = segment_bend(pts, b, a)
    arc_bend: float = max(bend_ab, bend_ba)
    if abs(arc_bend - 0.5) > 0.18:
        return None  # 不是半圆弧（更浅的是弓形，更深的是大半个圆）
    start, end = (a, b) if bend_ab >= bend_ba else (b, a)
    n: int = len(pts)
    if end < start:
        arc: np.ndarray = np.vstack([pts[start:], pts[:end + 1]])
    else:
        arc = pts[start:end + 1]
    center: np.ndarray = (pts[a] + pts[b]) / 2.0
    radius: float = chord / 2.0
    d: np.ndarray = np.linalg.norm(arc - center, axis=1)
    if float(np.mean(np.abs(d - radius))) / radius > 0.06:
        return None
    if abs(area - 0.5 * math.pi * radius * radius) / (area + 1e-9) > 0.18:
        return None
    return dict(center=center.tolist(), radius=radius, angle=180.0)


def detect_sector(contour: np.ndarray, area: float) -> Optional[dict]:
    """扇形检测：边界由「两条笔直半径 + 一段弧」构成（手绘弧可能并不圆）。

    先用转角找尖角，再逐段衡量拱度：除了一条边明显拱起，其余边应当笔直。
    窄扇形和三角形在轮廓上几乎一样（很窄的弧与它的弦只差几个像素），单看
    形状分不开，所以最后用「两条半径等长 + 面积等于 (1/2)r²θ」来把关：
    真扇形满足扇形面积公式，三角形只有它的一部分，差得很明显。"""
    pts: np.ndarray = contour.reshape(-1, 2).astype(np.float32)
    if len(pts) < 32:
        return None
    corners: list[int] = find_corners(pts)
    if len(corners) == 2:
        # 半圆：一条直径 + 一段半圆弧，等于圆心角 180° 的扇形
        return detect_semicircle(pts, corners, area)
    if len(corners) != 3:
        return None  # 扇形必然是「圆心 + 弧的两端」三个角点
    m: int = len(corners)
    bends: list[float] = [segment_bend(pts, corners[i], corners[(i + 1) % m])
                          for i in range(m)]
    straight: int = sum(1 for b in bends if b < 0.06)
    curved: int = sum(1 for b in bends if b > 0.10)
    if not (straight == m - 1 and curved == 1):
        return None
    # 圆心取内角最小的角点，半径取它到其余角点的距离
    angles: list[float] = [corner_interior_angle(pts, c) for c in corners]
    tip_pos: int = int(np.argmin(angles))
    if not (20.0 <= angles[tip_pos] <= 150.0):
        return None  # 圆心角过小/过大，不像扇形（尖角应该是能看出来的角）
    tip: int = corners[tip_pos]
    others: list[int] = [c for j, c in enumerate(corners) if j != tip_pos]
    radii: list[float] = [float(np.linalg.norm(pts[o] - pts[tip])) for o in others]
    radius: float = float(np.mean(radii))
    if min(radii) < 1e-6 or abs(radii[0] - radii[1]) / radius > 0.12:
        return None  # 两条半径长度差太多，不是同一个扇形的两条半径
    theta: float = math.radians(angles[tip_pos])
    sector_area: float = 0.5 * radius * radius * theta
    if abs(area - sector_area) / (area + 1e-9) > 0.15:
        return None  # 面积对不上扇形面积公式 → 其实是多边形
    return dict(center=pts[tip].tolist(), radius=radius, angle=angles[tip_pos])


def _window_bends(pts: np.ndarray, frac: float = 0.10,
                  samples: int = 72) -> list[float]:
    """轮廓上等长滑动窗口的拱度（窗口内点到两端连线的最大距离 / 弦长）。"""
    n: int = len(pts)
    span: int = max(8, int(round(n * frac)))
    if n < 3 * span:
        return []
    bends: list[float] = []
    for start in range(0, n, max(1, n // samples)):
        end: int = (start + span) % n
        seg: np.ndarray = (np.vstack([pts[start:], pts[:end]])
                           if start + span > n else pts[start:start + span + 1])
        a, b = pts[start], pts[end]
        chord: float = float(np.linalg.norm(b - a))
        if chord < 1e-6:
            continue
        ab: np.ndarray = b - a
        proj: np.ndarray = np.clip(((seg - a) @ ab) / (chord * chord), 0.0, 1.0)
        closest: np.ndarray = a + proj[:, None] * ab
        bends.append(float(np.linalg.norm(seg - closest, axis=1).max()) / chord)
    return bends


def _min_window_bend(pts: np.ndarray, frac: float = 0.10,
                     samples: int = 72) -> float:
    """轮廓上等长滑动窗口的最小拱度。

    圆处处弯曲；多边形必有笔直一段；长短轴比大的椭圆则在短轴附近近乎笔直
    （1.6:1 的椭圆能低到 0.019），所以门槛取 0.015：真的直边（多边形、灯罩
    边沿）都在 0.011 以下，椭圆还在门槛之上。"""
    bends: list[float] = _window_bends(pts, frac, samples)
    return min(bends) if bends else 1.0


def _circle_fit_error(pts: np.ndarray) -> float:
    """最小二乘圆拟合的平均径向误差（占半径的比例）。"""
    x, y = pts[:, 0], pts[:, 1]
    mat: np.ndarray = np.stack([2 * x, 2 * y, np.ones(len(pts))], axis=1)
    sol, *_ = np.linalg.lstsq(mat, x * x + y * y, rcond=None)
    cx, cy = float(sol[0]), float(sol[1])
    r: float = math.sqrt(max(float(sol[2]) + cx * cx + cy * cy, 1e-9))
    return float(np.abs(np.hypot(x - cx, y - cy) - r).mean() / r)


def _ellipse_fit_error(contour: np.ndarray) -> float:
    """椭圆拟合的平均径向误差：把轮廓点变换到拟合椭圆自身坐标系后衡量。

    fitEllipse 返回的长短轴与角度的对应关系在坐标系上容易搞反，两种配对
    都算一遍取最小误差。"""
    if len(contour) < 5:
        return 1.0
    (cx, cy), (w, h), ang = cv2.fitEllipse(contour)
    pts: np.ndarray = contour.reshape(-1, 2).astype(np.float64)
    best: float = 1e9
    for a_len, b_len in ((w, h), (h, w)):
        a: float = max(a_len / 2.0, 1e-6)
        b: float = max(b_len / 2.0, 1e-6)
        th: float = math.radians(ang)
        ct, st = math.cos(th), math.sin(th)
        dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        u: np.ndarray = dx * ct + dy * st
        v: np.ndarray = -dx * st + dy * ct
        rad: np.ndarray = np.sqrt((u / a) ** 2 + (v / b) ** 2)
        best = min(best, float(np.abs(rad - 1.0).mean()))
    return best


def classify_round_shape(contour: np.ndarray, area: float,
                         photo: bool = False) -> str:
    """判断闭合轮廓是否为圆形/椭圆：要求处处弯曲（没有笔直段）且拟合误差小。

    比「圆度 + 填充率」阈值稳健：手绘圆有个把凹口时圆度会掉到 0.84，用拟合
    残差仍然能认出来。"""
    pts: np.ndarray = contour.reshape(-1, 2).astype(np.float64)
    if len(pts) < 24:
        return "其他"
    # 细长椭圆的两端本来就可能接近直线：长短轴比 2:1 的手绘椭圆最小弯度
    # 只有 0.014 左右。拟合椭圆误差极小（<0.02）时放它过这关；多边形/直边
    # 图形拟合不成这么贴的椭圆。照片路线维持原门槛，避免影响实物判定。
    ell_err: float = _ellipse_fit_error(contour)
    if _min_window_bend(pts) < 0.015 \
            and (photo or ell_err >= 0.02):
        return "其他"  # 有明显的笔直段 → 直边图形或扇形
    rect = cv2.minAreaRect(contour)
    w, h = rect[1]
    if w <= 0 or h <= 0:
        return "其他"
    aspect: float = max(w, h) / (min(w, h) + 1e-9)
    circle_err: float = _circle_fit_error(pts)
    # 照片里球体/圆灯受阴影和反光影响，轮廓会比真实圆略扁一点（19.jpg 的
    # 金球长短轴比 1.15、圆拟合误差 0.077）；照片模式对近圆（aspect<1.2）把
    # 误差门槛放到 0.09，仍保留明显椭圆给「椭圆」分支。
    if aspect < 1.20 and (circle_err < 0.055
                          or (photo and circle_err < 0.09)):
        return "圆形"
    if 1.15 < aspect < 3.0 and ell_err < 0.07:
        return "椭圆"
    return "其他"


# ============================ 尺寸换算与详情生成 ============================

def fmt_len(px: float, scale: Optional[float]) -> str:
    return f"{px / scale:.2f} cm" if scale else f"{px:.0f} px"


def fmt_area(px2: float, scale: Optional[float]) -> str:
    return f"{px2 / (scale * scale):.2f} cm²" if scale else f"{px2:.0f} px²"


def fmt_len_list(values: list[float], scale: Optional[float]) -> str:
    return " / ".join(fmt_len(v, scale) for v in values)


def prune_collinear(verts: np.ndarray, angle_tol: float = 162.0,
                    area_tol: float = 0.03) -> np.ndarray:
    """去掉多余的顶点：近共线的顶点，以及「删掉后围成面积几乎不变」的顶点。

    手绘的直边有起伏，拟合会在同一条边上多切出顶点，顶点数一多就会把三角形
    当成四边形、把五边形当成六边形；两个图形在一点相切时，切点附近还会挤出
    几个像素的小尖角，造出一条几十像素的「短边」，让边长比失真。"""
    pts: list[np.ndarray] = [np.asarray(v, float) for v in verts]
    while len(pts) > 3:
        n: int = len(pts)
        angles: list[float] = []
        for i in range(n):
            v1: np.ndarray = pts[(i + 1) % n] - pts[i]
            v2: np.ndarray = pts[(i - 1) % n] - pts[i]
            angles.append(angle_between(v1, v2))
        i_max: int = int(np.argmax(angles))
        if angles[i_max] >= angle_tol:
            del pts[i_max]
            continue
        # 谁的三角形贡献面积最小，谁就是噪声（删掉它几乎不改变图形）
        poly = np.array(pts, np.float32).reshape(-1, 1, 2)
        total: float = abs(cv2.contourArea(poly))
        if total <= 0:
            break
        costs: list[float] = []
        for i in range(n):
            tri = np.array([pts[(i - 1) % n], pts[i], pts[(i + 1) % n]],
                           np.float32).reshape(-1, 1, 2)
            costs.append(abs(cv2.contourArea(tri)) / total)
        i_min: int = int(np.argmin(costs))
        if costs[i_min] > area_tol:
            break
        del pts[i_min]
    return np.array(pts, dtype=np.float32)


def extract_polygon(hull: np.ndarray, min_edge: float = 0.04,
                    max_vertices: int = 7,
                    angle_tol: float = 162.0) -> np.ndarray:
    """从凸包提取多边形顶点：精度由细到粗试。

    取第一个「顶点数在 3~max_vertices 且没有超短边」的结果：两个图形在一点
    相切时，切点附近会挤出几个像素的小尖角，细化成一个 5 边形，其中一条边
    只有几十像素，边长一悬殊就会把整个图形判成「其他」。短于周长 4% 的边按
    噪声处理，说明当前精度切得太细，换粗一档再试。"""
    peri: float = cv2.arcLength(hull, True)
    fallback: Optional[np.ndarray] = None
    for frac in (0.012, 0.018, 0.026, 0.036, 0.05):
        approx: np.ndarray = cv2.approxPolyDP(hull, frac * peri, True)
        approx = merge_close_vertices(approx, threshold=max(3.0, peri * 0.006))
        cand: np.ndarray = prune_collinear(
            approx.reshape(-1, 2).astype(np.float32), angle_tol=angle_tol)
        if not 3 <= len(cand) <= max_vertices:
            continue
        if fallback is None:
            fallback = cand
        if min(side_lengths(cand)) >= min_edge * peri:
            return cand
    return fallback if fallback is not None else cand


def merge_short_edges(verts: np.ndarray, ratio: float = 0.30) -> np.ndarray:
    """并掉圆角、倒角挤出来的短边（照片模式用）。

    实物轮廓的角是圆的，拟合时一个圆角上会切出两个顶点、夹出一条几十像素
    的短边；顶点数因此多一个，边长也悬殊，图形会被判成「其他」。把明显短于
    中位边长的边两端并成一个顶点即可。"""
    pts: list[np.ndarray] = [np.asarray(v, float) for v in verts.reshape(-1, 2)]
    for _ in range(4):
        n: int = len(pts)
        if n <= 3:
            break
        edges: list[float] = [float(np.linalg.norm(pts[(i + 1) % n] - pts[i]))
                              for i in range(n)]
        shortest: int = int(np.argmin(edges))
        if edges[shortest] >= ratio * float(np.median(edges)):
            break
        base: float = abs(cv2.contourArea(
            np.array(pts, np.float32).reshape(-1, 1, 2)))
        costs: list[float] = []
        for drop in (shortest, (shortest + 1) % n):
            trial = [pts[j] for j in range(n) if j != drop]
            trial_area: float = abs(cv2.contourArea(
                np.array(trial, np.float32).reshape(-1, 1, 2)))
            costs.append(abs(base - trial_area))
        target: int = shortest if costs[0] <= costs[1] else (shortest + 1) % n
        del pts[target]
    return np.array(pts, np.float32)


def _polyline_distance(points: np.ndarray, poly: np.ndarray) -> float:
    """轮廓点到闭合折线的平均距离。"""
    p: np.ndarray = np.asarray(points, float)
    q: np.ndarray = np.asarray(poly, float)
    dmin: np.ndarray = np.full(len(p), np.inf)
    for i in range(len(q)):
        a: np.ndarray = q[i]
        ab: np.ndarray = q[(i + 1) % len(q)] - a
        t: np.ndarray = np.clip(((p - a) @ ab) / (ab @ ab + 1e-9), 0.0, 1.0)
        dmin = np.minimum(dmin, np.linalg.norm(p - (a + t[:, None] * ab), axis=1))
    return float(dmin.mean())


def _fit_regular_polygon(points: np.ndarray, n: int
                         ) -> tuple[float, np.ndarray]:
    """把轮廓拟合成同面积、同中心的正 n 边形，返回归一化偏差与拟合顶点。

    实物轮廓的角被圆滑、被透视拉过之后，顶点数常在真值上下跳一格。用
    「整条轮廓离正 n 边形有多远」定边数，比只看顶点个数稳。"""
    poly: np.ndarray = points.reshape(-1, 1, 2).astype(np.int32)
    area: float = abs(cv2.contourArea(poly))
    if area <= 0 or n < 3:
        return 1e9, np.zeros((0, 2), np.float32)
    moments = cv2.moments(poly)
    if moments["m00"] > 0:
        center = np.array([moments["m10"] / moments["m00"],
                           moments["m01"] / moments["m00"]], float)
    else:
        center = np.asarray(points, float).mean(axis=0)
    radius: float = math.sqrt(2.0 * area / (n * math.sin(2 * math.pi / n)))
    base_angles: np.ndarray = 2 * math.pi * np.arange(n) / n
    p: np.ndarray = np.asarray(points, float)
    best_err, best_verts = 1e9, np.zeros((0, 2), np.float32)
    for k in range(18):
        theta: float = k * (2 * math.pi / n) / 18.0
        verts: np.ndarray = center + radius * np.stack(
            [np.cos(base_angles + theta), np.sin(base_angles + theta)], axis=1)
        err: float = _polyline_distance(p, verts)
        if err < best_err:
            best_err, best_verts = err, verts
    return best_err / radius, best_verts.astype(np.float32)


def _long_thin_rect(contour: np.ndarray, area: float,
                    solidity: float) -> Optional[tuple[float, float]]:
    """细长实物（尺子、长条盒）判成长方形，返回 (长边, 短边)。

    细长条的轮廓两端常被画面裁掉、被圆角削掉，拟合出的顶点会让边长悬殊，
    按多边形判会被当成「其他」；这类东西直接用最小外接矩形更稳。"""
    if solidity < 0.90:
        return None
    (_, (w, h), _) = cv2.minAreaRect(contour)
    long_side, short_side = max(w, h), min(w, h)
    if short_side <= 1 or long_side / short_side < 3.0:
        return None
    if area / (w * h + 1e-9) < 0.78:
        return None
    return float(long_side), float(short_side)


def _smooth_perimeter(points: np.ndarray) -> float:
    """沿平滑后的轮廓量周长，用来判圆度。

    骨架化后的轮廓是像素台阶：斜边被切成锯齿，弧长会被抬高 5% 上下（圆的面积
    却只差千分之几），圆度 4πA/P² 跟着掉到 0.68，长宽比稍大的椭圆就被挤出
    圆形/椭圆分支、退化成六边形七边形。周长报给用户时仍用真实轮廓，这里只做
    一次环形滑动平均把台阶噪声压掉。"""
    pts: np.ndarray = np.asarray(points, np.float64).reshape(-1, 2)
    n: int = len(pts)
    if n < 16:
        return float(cv2.arcLength(pts.reshape(-1, 1, 2).astype(np.int32), True))
    k: int = max(3, int(round(n * 0.02))) | 1     # 奇数窗口
    kernel: np.ndarray = np.ones(k, np.float64) / k
    ext: np.ndarray = np.vstack([pts[-k:], pts, pts[:k]])
    sm: np.ndarray = np.stack([np.convolve(ext[:, i], kernel, mode="same")[k:k + n]
                               for i in range(2)], axis=1)
    closed: np.ndarray = np.vstack([sm, sm[:1]])
    return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())


def analyze_shape(points: np.ndarray, scale: Optional[float],
                  photo: bool = False) -> dict:
    """对一条闭合笔画做识别：返回图形类别、细分特性与尺寸信息。

    points: (N,2) 的 (x,y) 有序轮廓点；scale: 每厘米对应的像素数（None 表示
    未标定比例尺，尺寸以像素为单位输出）；photo=True 表示轮廓来自实物照片，
    此时放宽顶点判定（实物有圆角、有透视）。"""
    contour: np.ndarray = points.reshape(-1, 1, 2).astype(np.int32)
    area: float = abs(cv2.contourArea(contour))
    peri: float = cv2.arcLength(contour, True)
    hull: np.ndarray = cv2.convexHull(contour)
    hull_area: float = abs(cv2.contourArea(hull)) + 1e-9
    solidity: float = area / hull_area
    peri_smooth: float = _smooth_perimeter(points)
    circularity: float = 4 * np.pi * area / (peri_smooth * peri_smooth + 1e-9)

    def result(name: str, group: str, lines: list[str]) -> dict:
        return dict(name=name, group=group, lines=lines, contour=points)

    def unknown_result() -> dict:
        """认不出来的图形：统一报「未知」（标注图里用灰色），尺寸照常给出。

        形状名识别不了不等于量不出来：轮廓是闭合的，面积和周长总能算，只是
        没法说清它叫什么，所以照样把这两个数报出来供参考。"""
        if area <= 0 or peri <= 0:
            return result("未知", "未知", ["面积/周长无法测量（轮廓退化）"])
        return result("未知", "未知", [
            f"周长≈ {fmt_len(peri, scale)}",
            f"面积≈ {fmt_area(area, scale)}",
            "说明 形状无法归类，尺寸按轮廓实测",
        ])

    # 1) 圆 / 椭圆
    if solidity > 0.92 and circularity > 0.72:
        # 用平滑后的浮点轮廓而不是取整后的轮廓：小物体（圆径只有几十像素）上
        # 取整会把圆弧压成一段段同 x/同 y 的台阶，拱度算出来是 0，圆形被判成
        # 多边形。面积、周长仍用取整轮廓，数值更接近像素统计
        name: str = classify_round_shape(
            points.reshape(-1, 1, 2).astype(np.float32), area, photo=photo)
        if name in ("圆形", "椭圆"):
            # 再跟折线拟合比一次：真的圆/椭圆用七八段弦去逼近，误差要比椭圆
            # 自身大一个量级；直边图形反过来——六边形、正方形用折线拟合几乎
            # 零误差。折线明显更贴就说明这是多边形，交给后面的分支
            verts: np.ndarray = merge_short_edges(extract_polygon(
                hull, max_vertices=8 if photo else 7, angle_tol=150.0))
            if len(verts) >= 3:
                poly_err: float = _polyline_distance(points, verts)
                ell_err: float = (_ellipse_fit_error(contour)
                                  * math.sqrt(area / math.pi))
                if poly_err < 0.8 * ell_err:
                    name = ""  # 折线更贴：不是圆/椭圆，交给后面的多边形分支
        if name == "圆形":
            moments = cv2.moments(contour)
            if moments["m00"] > 0:
                c = np.array([moments["m10"] / moments["m00"],
                              moments["m01"] / moments["m00"]], float)
            else:
                c = np.array(cv2.minEnclosingCircle(contour)[0], float)
            r: float = float(np.linalg.norm(
                contour.reshape(-1, 2) - c, axis=1).mean())
            return result("圆形", "圆形", [
                f"半径 {fmt_len(r, scale)}",
                f"直径 {fmt_len(2 * r, scale)}",
                f"周长 {fmt_len(2 * math.pi * r, scale)}",
                f"CV周长 {fmt_len(peri, scale)}",
                f"面积 {fmt_area(math.pi * r * r, scale)}",
                f"CV面积 {fmt_area(area, scale)}"
            ])
        if name == "椭圆":
            if len(contour) >= 5:
                (_, (ma, mi), _) = cv2.fitEllipse(contour)
                a, b = max(ma, mi) / 2.0, min(ma, mi) / 2.0
            else:
                rect = cv2.minAreaRect(contour)
                a, b = max(rect[1]) / 2.0, min(rect[1]) / 2.0
            p_ellipse: float = math.pi * (3 * (a + b) - math.sqrt(
                (3 * a + b) * (a + 3 * b)))
            return result("椭圆", "椭圆", [
                f"长半轴 {fmt_len(a, scale)}，短半轴 {fmt_len(b, scale)}",
                f"长轴 {fmt_len(2 * a, scale)}，短轴 {fmt_len(2 * b, scale)}",
                f"周长≈ {fmt_len(p_ellipse, scale)}",
                f"CV周长 {fmt_len(peri, scale)}",
                f"面积 {fmt_area(math.pi * a * b, scale)}",
                f"CV面积 {fmt_area(area, scale)}"
            ])

    # 2) 扇形
    if solidity > 0.90:
        sector = detect_sector(contour, area)
        if sector:
            r = float(sector["radius"])
            theta = float(sector["angle"])
            # 半圆的两条「半径」其实是同一条直径，周长减去两条半径会偏小
            arc_len: float = (math.pi * r if theta >= 179.0
                              else max(peri - 2 * r, 0.0))
            return result("扇形", "扇形", [
                f"半径 {fmt_len(r, scale)}",
                f"圆心角 {theta:.1f}°",
                f"弧长≈ {fmt_len(arc_len, scale)}"
                + ("（半圆，半周长）" if theta >= 179.0 else "（周长减去两条半径）"),
                f"周长 {fmt_len(peri, scale)}",
                f"面积 {fmt_area(area, scale)}",
            ])

    # 3) 明显凹陷且不是扇形 → 未知
    if solidity < 0.85:
        return unknown_result()

    # 4) 多边形：按顶点数细分，n<8 报 n 边形
    #    照片模式下实物有圆角、有透视：先试「细长长方形」，再用较宽的共线
    #    容差取顶点、并掉圆角挤出的短边，最后用正多边形拟合校正边数
    if photo:
        thin = _long_thin_rect(contour, area, solidity)
        if thin is not None:
            long_side, short_side = thin
            return result("长方形", "四边形", [
                f"长 {fmt_len(long_side, scale)}，宽 {fmt_len(short_side, scale)}",
                f"长宽比 {long_side / (short_side + 1e-9):.2f}",
                f"周长 {fmt_len(peri, scale)}",
                f"面积 {fmt_area(area, scale)}",
                "说明 细长轮廓按最小外接矩形测量（两端可能被画面裁掉）",
            ])

    verts: np.ndarray = extract_polygon(
        hull, max_vertices=8 if photo else 7,
        angle_tol=150.0 if photo else 162.0)
    if photo:
        verts = merge_short_edges(verts)
        if 5 <= len(verts) <= 8:
            best_n, best_err = len(verts), _fit_regular_polygon(points, len(verts))[0]
            for n in (6, 8):
                if n == len(verts):
                    continue
                err, fit_verts = _fit_regular_polygon(points, n)
                if err < 0.05 and err < best_err * 0.75:
                    best_n, best_err, verts = n, err, fit_verts
    n_vertices: int = len(verts)
    sides: list[float] = side_lengths(verts)
    # 拟合出的多边形到底跟轮廓贴不贴合：轮廓点到多边形的平均距离（按物体尺度
    # 归一化）。照片里常把弯曲边界间的缝隙、树冠围出的天空硬塞成四边形，这时
    # 残差很大；真实直边物体（牌子、盒子）残差很小
    resid: float = (_polyline_distance(points, verts)
                    / math.sqrt(max(area, 1.0))) if photo else 0.0

    # 照片模式下多边形对不上轮廓（残差超过物体尺度的 4.5%）就别硬套形状名：
    # 照片里这种「轮廓」多半是两道弯曲边界夹出的缝、树叶围出的天空
    if photo and resid > 0.045 and n_vertices <= 4:
        return unknown_result()

    if n_vertices == 3:
        angles: list[float] = interior_angles(verts)
        traits: list[str] = triangle_traits(sides, angles)
        name = "".join(traits) + "三角形"
        return result(name, "三角形", [
            f"边长 {fmt_len_list(sides, scale)}",
            f"内角 {' / '.join(f'{a:.1f}°' for a in angles)}",
            f"特性 {TRIANGLE_TRAITS.get(traits[-1], '')}"
            if len(traits) == 1 else
            f"特性 {'；'.join(TRIANGLE_TRAITS[t] for t in traits)}",
            f"周长 {fmt_len(peri, scale)}",
            f"面积 {fmt_area(area, scale)}",
        ])

    if n_vertices == 4:
        # 照片里的实物被透视拉过：直角、平行的容差都放宽一档
        name = (classify_quadrilateral(verts, right_tol=12.0, parallel_tol=25.0,
                                       comp_tol=16.0, photo=True)
                if photo else classify_quadrilateral(verts))
        angles = interior_angles(verts)
        if photo and name == "长方形" \
                and not all(abs(a - 90.0) < 12.0 for a in angles):
            return result(name, "四边形", [
                f"边长 {fmt_len_list(sides, scale)}",
                f"内角 {' / '.join(f'{a:.1f}°' for a in angles)}",
                "说明 拍摄角度造成近大远小，按长方形归类",
                f"周长 {fmt_len(peri, scale)}",
                f"面积 {fmt_area(area, scale)}",
            ])
        return result(name, "四边形", [
            f"边长 {fmt_len_list(sides, scale)}",
            f"内角 {' / '.join(f'{a:.1f}°' for a in angles)}",
            f"特性 {QUAD_TRAITS.get(name, '')}",
            f"周长 {fmt_len(peri, scale)}",
            f"面积 {fmt_area(area, scale)}",
        ])

    if 5 <= n_vertices <= (8 if photo else 7):
        if photo:
            # 圆滑的实物（圆顶收纳盒、圆角盒子）用几段弦也总能凑出一个多边形，
            # 但这些「边」其实是圆弧的弦。只有折线比椭圆解释得更贴时，顶点才
            # 真的落在直边上，报 n 边形才成立
            poly_err: float = _polyline_distance(points, verts)
            ell_err: float = _ellipse_fit_error(contour) * math.sqrt(area / math.pi)
            if poly_err > 1.5 * ell_err:
                return unknown_result()
        if max(sides) / (min(sides) + 1e-9) > 3.5:
            # 边长悬殊到这个程度，基本是几条笔画在交叉点串错了拼出来的假多边形
            if photo:
                # 实物轮廓的角被圆滑、被阴影啃过之后边长会很不均，改用正多边形
                # 拟合再判一次（正六边形、正八边形这类物体的边长本来就相等）
                fits = [(n,) + _fit_regular_polygon(points, n) for n in range(5, 9)]
                fits = [f for f in fits if f[1] < 0.08]
                best_n, best_err, best_verts = 0, 0.08, None
                if fits:
                    lowest = min(f[1] for f in fits)
                    # 圆角和阴影只会吃掉顶点、不会凭空造出顶点，误差接近时取边数
                    # 多的那一档（八边形盒子的一个角被阴影啃掉后只拟合出七个）
                    for n, err, fit_verts in fits:
                        if err <= lowest * 1.08 and n > best_n:
                            best_n, best_err, best_verts = n, err, fit_verts
                if best_n:
                    sides = side_lengths(best_verts)
                    angles = interior_angles(best_verts)
                    return result(["", "", "", "", "", "五边形", "六边形", "七边形",
                                   "八边形"][best_n], "多边形", [
                        f"边数 {best_n}",
                        f"边长 {fmt_len_list(sides, scale)}（按正多边形拟合）",
                        f"内角和 {sum(angles):.1f}°",
                        f"周长 {fmt_len(peri, scale)}",
                        f"面积 {fmt_area(area, scale)}",
                    ])
                if resid < 0.02:
                    # 拟合不出正多边形，但多边形本身贴得很准：边长不均只是因为
                    # 它不是等边图形（直边长的卡片、带切角的标签），边数可信，
                    # 照实报 n 边形
                    angles = interior_angles(verts)
                    return result(["", "", "", "", "", "五边形", "六边形", "七边形",
                                   "八边形"][n_vertices], "多边形", [
                        f"边数 {n_vertices}",
                        f"边长 {fmt_len_list(sides, scale)}",
                        f"内角和 {sum(angles):.1f}°",
                        f"周长 {fmt_len(peri, scale)}",
                        f"面积 {fmt_area(area, scale)}",
                    ])
            return unknown_result()
        name = ["", "", "", "三角形", "四边形", "五边形", "六边形", "七边形",
                "八边形"][n_vertices]
        angles = interior_angles(verts)
        return result(name, "多边形", [
            f"边数 {n_vertices}",
            f"边长 {fmt_len_list(sides, scale)}",
            f"内角和 {sum(angles):.1f}°",
            f"周长 {fmt_len(peri, scale)}",
            f"面积 {fmt_area(area, scale)}",
        ])

    return unknown_result()


# ============================ 可视化 ============================

GROUP_COLORS: dict[str, tuple[int, int, int]] = {
    "三角形": (0, 0, 255),
    "四边形": (0, 160, 0),
    "圆形": (255, 0, 0),
    "椭圆": (255, 0, 200),
    "扇形": (0, 140, 255),
    "多边形": (200, 90, 0),
    "未知": (120, 120, 120),
}


def wrap_text(text: str, font: ImageFont, max_width: int) -> list[str]:
    """按像素宽度折行（中英文混排）。"""
    lines: list[str] = []
    current: str = ""
    for ch in text:
        if font.getlength(current + ch) > max_width and current:
            lines.append(current)
            current = ch
        else:
            current += ch
    if current:
        lines.append(current)
    return lines


def build_result_canvas(img: np.ndarray, results: list[dict],
                        font: ImageFont, small_font: ImageFont,
                        scale: Optional[float]) -> np.ndarray:
    """左侧标注图形，右侧生成尺寸详情面板。"""
    canvas: np.ndarray = img.copy()
    for i, res in enumerate(results):
        color: tuple[int, int, int] = GROUP_COLORS.get(res["group"], (0, 255, 0))
        pts: np.ndarray = res["contour"].reshape(-1, 1, 2)
        if pts.dtype != np.int32:
            pts = pts.astype(np.int32)  # 照片模式的轮廓是浮点（做过平滑）
        cv2.polylines(canvas, [pts], True, color, 2)
        x, y, bw, bh = cv2.boundingRect(pts)
        label: str = f"{i + 1}. {res['name']}"
        canvas = put_chinese_text(canvas, label, (x, max(y - 26, 18)), font,
                                  color=color, bg_color=(255, 255, 255))

    # 右侧详情面板
    panel_w: int = 430
    line_h: int = 24
    pad: int = 14
    body: list[tuple[str, tuple[int, int, int], int]] = []
    body.append((f"识别结果（比例尺：{'1 cm = %.1f px' % scale if scale else '未标定，尺寸为像素'}）",
                 (30, 30, 30), pad))
    for i, res in enumerate(results):
        color = GROUP_COLORS.get(res["group"], (0, 0, 0))
        body.append((f"{i + 1}. {res['name']}", color, 6))
        for line in res["lines"]:
            for piece in wrap_text("· " + line, small_font, panel_w - 2 * pad - 12):
                body.append((piece, (60, 60, 60), 4))

    need_h: int = pad + sum(line_h + extra for _, _, extra in body) + pad
    canvas_h: int = max(img.shape[0], need_h)
    canvas_w: int = img.shape[1] + panel_w
    out: np.ndarray = np.full((canvas_h, canvas_w, 3), 255, np.uint8)
    out[:img.shape[0], :img.shape[1]] = canvas

    y: int = pad
    for text, color, extra in body:
        use_font: ImageFont = font if extra >= 6 else small_font
        out = put_chinese_text(out, text, (img.shape[1] + pad, y), use_font,
                               color=color)
        y += line_h + extra
    return out


# ============================ 比例尺标定（鼠标点击） ============================

def calibrate_scale_interactive(img: np.ndarray, font: ImageFont) -> Optional[float]:
    """在窗口中点击相距 1 厘米的两点，返回每厘米像素数；ESC 或无法弹窗时返回 None。"""
    win: str = "Scale - click 2 points = 1cm (ESC to skip)"
    picked: list[tuple[int, int]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(picked) < 2:
            picked.append((int(x), int(y)))

    try:
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, on_mouse)
    except cv2.error:
        print("警告：无法创建窗口，跳过比例尺标定（可用 --px-per-cm 指定）。")
        return None

    hint: str = "请点击两点：它们在图中相距 1 厘米（ESC 跳过标定）"
    while True:
        view: np.ndarray = img.copy()
        view = put_chinese_text(view, hint, (16, 16), font,
                                color=(0, 0, 255), bg_color=(255, 255, 255))
        for p in picked:
            cv2.circle(view, p, 5, (0, 0, 255), -1)
        if len(picked) == 2:
            cv2.line(view, picked[0], picked[1], (255, 0, 0), 2)
            d: float = math.hypot(picked[0][0] - picked[1][0],
                                  picked[0][1] - picked[1][1])
            view = put_chinese_text(view, f"{d:.1f} 像素 = 1 厘米，按任意键确认",
                                    (16, 50), font, color=(0, 0, 255),
                                    bg_color=(255, 255, 255))
        cv2.imshow(win, view)
        key: int = cv2.waitKey(30) & 0xFF
        if key == 27:
            picked.clear()
            cv2.destroyWindow(win)
            return None
        # 用户直接关掉窗口时也算取消
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            cv2.destroyAllWindows()
            return None
        if len(picked) == 2 and key != 255:
            d = math.hypot(picked[0][0] - picked[1][0],
                           picked[0][1] - picked[1][1])
            cv2.destroyWindow(win)
            if d < 1:
                print("警告：两点距离过近，忽略比例尺标定。")
                return None
            return d


# ============================ 主识别流程 ============================

def _loop_iou(a: np.ndarray, b: np.ndarray) -> float:
    """两个闭合轮廓所围区域（填充）的交并比。"""
    pad: int = 2
    x0: int = int(min(a[:, 0].min(), b[:, 0].min())) - pad
    y0: int = int(min(a[:, 1].min(), b[:, 1].min())) - pad
    x1: int = int(max(a[:, 0].max(), b[:, 0].max())) + pad
    y1: int = int(max(a[:, 1].max(), b[:, 1].max())) + pad
    w, h = x1 - x0 + 1, y1 - y0 + 1
    if w <= 0 or h <= 0:
        return 0.0
    mask_a: np.ndarray = np.zeros((h, w), np.uint8)
    mask_b: np.ndarray = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask_a, [(a - [x0, y0]).astype(np.int32)], 255)
    cv2.fillPoly(mask_b, [(b - [x0, y0]).astype(np.int32)], 255)
    inter: int = int(np.count_nonzero(mask_a & mask_b))
    union: int = int(np.count_nonzero(mask_a | mask_b))
    return inter / union if union else 0.0


def drop_duplicate_loops(loops: list[np.ndarray], iou: float = 0.80
                         ) -> list[np.ndarray]:
    """同一个图形被描出多条近乎重合的环（重复环）时只保留一条。

    重叠图形在交叉点分流失败会同时走出「原图」和「抄近路」两条痕迹几乎一样
    的环，它们描述的是同一个图形，必须去重，否则会重复报同一形状。
    去重时优先保留填充更饱满（凸性更好）的那条，避免把干净轮廓丢掉、留下
    被别的笔画带偏的脏轮廓。"""
    def quality(loop: np.ndarray) -> tuple[float, float]:
        contour = loop.astype(np.float32).reshape(-1, 1, 2)
        area: float = abs(cv2.contourArea(contour))
        hull_area: float = abs(cv2.contourArea(cv2.convexHull(contour))) + 1e-9
        return (area / hull_area, area)

    order: list[int] = sorted(range(len(loops)), key=lambda i: quality(loops[i]),
                              reverse=True)
    kept: list[np.ndarray] = []
    kept_areas: list[float] = []
    for i in order:
        a: np.ndarray = loops[i].astype(float)
        area_a: float = abs(cv2.contourArea(loops[i].astype(np.float32)))
        duplicated: bool = False
        for b, area_b in zip(kept, kept_areas):
            if not 0.5 < area_a / (area_b + 1e-9) < 2.0:
                continue
            if _loop_iou(a, b.astype(float)) > iou:
                duplicated = True
                break
        if not duplicated:
            kept.append(loops[i])
            kept_areas.append(area_a)
    return kept


def _cluster_ring_indices(indices: np.ndarray, n: int,
                          gap: int = 4) -> list[np.ndarray]:
    """把环上的下标聚类成若干连续片段，首尾相接的两段合并成一段。"""
    groups: list[list[int]] = []
    for idx in indices.tolist():
        if groups and idx - groups[-1][-1] <= gap:
            groups[-1].append(idx)
        else:
            groups.append([idx])
    if len(groups) > 1 and groups[0][0] <= gap and groups[-1][-1] >= n - 1 - gap:
        groups[0] = groups.pop() + groups[0]
    return [np.array(g) for g in groups]


def split_at_junctions(pts: list[tuple[int, int]], nodes: list[dict],
                       tol: float = 16.0, min_arc: float = 0.10,
                       depth: int = 2) -> list[list[tuple[int, int]]]:
    """环两次经过同一个交叉点时，在那里把环断成两条。

    两个图形只在一个顶点相切时，该顶点处有 4 条链，按方向配对会把它们串成
    一条 8 字形环：沿一个图形走一圈再沿另一个走一圈，两块面积方向相反、互相
    抵消，整条环既不是任何一个图形，面积还小于自身凸包，最后被丢掉。把环在
    「同一个交叉点被经过两次」的位置断开，就还原成两个独立图形。"""
    arr: np.ndarray = np.array([[p[1], p[0]] for p in pts], float)
    n: int = len(arr)
    if depth <= 0 or n < 16:
        return [pts]
    min_gap: int = max(16, int(n * min_arc))
    best: Optional[tuple[float, int, int]] = None
    for nd in nodes:
        center = np.array(nd["center"], float)
        d: np.ndarray = np.linalg.norm(arr - center, axis=1)
        near: np.ndarray = np.nonzero(d <= tol)[0]
        if len(near) < 2:
            continue
        groups: list[np.ndarray] = _cluster_ring_indices(near, n)
        if len(groups) < 2:
            continue
        reps: list[int] = [int(g[np.argmin(d[g])]) for g in groups]
        for a in range(len(reps)):
            for b in range(a + 1, len(reps)):
                i, j = sorted((reps[a], reps[b]))
                if min(j - i, n - (j - i)) < min_gap:
                    continue
                score: float = float(d[i] + d[j])
                if best is None or score < best[0]:
                    best = (score, i, j)
    if best is None:
        return [pts]
    _, i, j = best
    parts: list[list[tuple[int, int]]] = [pts[i:j + 1], pts[j:] + pts[:i + 1]]
    out: list[list[tuple[int, int]]] = []
    for part in parts:
        if len(part) >= 8:
            out.extend(split_at_junctions(part, nodes, tol, min_arc, depth - 1))
    return out


def split_at_pinches(pts: list[tuple[int, int]], tol: float = 6.5,
                     min_arc: float = 0.15,
                     depth: int = 2) -> list[list[tuple[int, int]]]:
    """在「捏合点」处把一个自相交的环拆成两个环。

    两个图形在一个点上相切时，按方向连续会把两者串成一条 8 字形环：这条环
    谁都不像，面积还会超过自身凸包而被丢掉。捏合点的特征是环上两处相隔很远
    （沿轮廓走很长一段）、坐标却几乎重合。"""
    arr: np.ndarray = np.array([[p[1], p[0]] for p in pts], float)
    n: int = len(arr)
    if depth <= 0 or n < 16:
        return [pts]
    sep_min: int = max(12, int(n * min_arc))
    step: int = max(1, n // 600)  # 抽稀找捏合点，避免 O(n^2) 太大了
    sample: np.ndarray = arr[::step]
    idx: np.ndarray = np.arange(len(sample)) * step
    diff: np.ndarray = sample[:, None, :] - sample[None, :, :]
    dist: np.ndarray = np.linalg.norm(diff, axis=2)
    gap: np.ndarray = np.abs(idx[:, None] - idx[None, :])
    gap = np.minimum(gap, n - gap)
    cand: np.ndarray = np.argwhere((dist < tol) & (gap > sep_min))
    if len(cand) == 0:
        return [pts]
    pair: tuple[int, int] = min(cand, key=lambda ab: dist[ab[0], ab[1]])
    i, j = int(idx[pair[0]]), int(idx[pair[1]])
    if i > j:
        i, j = j, i
    if j - i < sep_min or n - (j - i) < sep_min:
        return [pts]
    first: list[tuple[int, int]] = pts[i:j + 1]
    second: list[tuple[int, int]] = pts[j:] + pts[:i + 1]
    out: list[list[tuple[int, int]]] = []
    for part in (first, second):
        if len(part) >= 8:
            out.extend(split_at_pinches(part, tol, min_arc, depth - 1))
    return out


def find_shape_loops(img: np.ndarray, min_area_ratio: float = 0.001
                     ) -> list[np.ndarray]:
    """笔迹二值化 → 细化 → 拆笔画链 → 按方向连续性还原成完整闭合笔画。

    重叠处交叉的线条会在交叉点被正确分流，因此每个图形都能独立得到
    自己的轮廓，而不是被当成一个整体的外轮廓。"""
    h, w = img.shape[:2]
    img_area: float = float(h * w)
    binary: np.ndarray = binarize_strokes(img, img_area)
    skel: np.ndarray = skeletonize(binary)
    nodes, chains = build_stroke_graph(skel)
    nodes = _merge_close_nodes(nodes)
    attach_chain_ends(chains, nodes)
    nodes = _merge_tiny_connector_nodes(nodes, chains)
    attach_chain_ends(chains, nodes)
    chains = drop_duplicate_chains(chains)
    attach_chain_ends(chains, nodes)
    chains = drop_spur_chains(chains)
    pairing: dict = pair_chain_ends(nodes, chains)
    loops: list[list[tuple[int, int]]] = trace_strokes(chains, pairing)

    min_area: float = img_area * min_area_ratio
    result: list[np.ndarray] = []
    for pts in loops:
        for piece in split_at_junctions(pts, nodes):
            for sub in split_at_pinches(piece):
                contour = np.array([[p[1], p[0]] for p in sub],
                                   np.int32).reshape(-1, 1, 2)
                area: float = abs(cv2.contourArea(contour))
                if area < min_area:
                    continue  # 交叉点残留的小环、笔尖回勾等噪声
                peri: float = cv2.arcLength(contour, True)
                if peri <= 0:
                    continue
                hull_area: float = abs(cv2.contourArea(cv2.convexHull(contour)))
                if area > hull_area * 1.02:
                    continue  # 自相交的乱环（面积超过自身凸包）
                if 2.0 * area / peri < 8.0:
                    continue  # 过窄的细条、碎片（笔迹缝隙、页边阴影挤出的小环）
                result.append(contour.reshape(-1, 2))
    return drop_duplicate_loops(result)


# ============================ 照片模式：实物前景分割 ============================

def _photo_background_cues(lab: np.ndarray) -> tuple[float, float, float, float]:
    """用画面边框像素统计背景的亮度/彩度分布，给出强弱两组阈值。

    照片里的桌面、墙面本身有明暗渐变和反光，固定阈值会把亮反光当成物体。
    画面最外圈几乎一定是背景，用它的分位数定阈值，阈值就能随每张照片的
    拍摄条件自适应。"""
    L: np.ndarray = lab[:, :, 0]
    chroma: np.ndarray = np.sqrt((lab[:, :, 1] - 128.0) ** 2
                                 + (lab[:, :, 2] - 128.0) ** 2)
    h, w = L.shape
    band: int = max(3, int(0.015 * min(h, w)))
    ring: np.ndarray = np.zeros((h, w), bool)
    ring[:band, :] = True
    ring[-band:, :] = True
    ring[:, :band] = True
    ring[:, -band:] = True
    lum_hi: float = max(120.0, float(np.percentile(L[ring], 99.5)) + 8.0)
    lum_lo: float = max(90.0, float(np.percentile(L[ring], 92.0)) + 8.0)
    chr_hi: float = max(20.0, float(np.percentile(chroma[ring], 99.0)) + 5.0)
    chr_lo: float = max(14.0, float(np.percentile(chroma[ring], 95.0)) + 3.0)
    return lum_hi, lum_lo, chr_hi, chr_lo


def _fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """填掉掩码内部的洞（物体表面的暗纹、图案会在掩码里挖出大量小洞）。"""
    flooded: np.ndarray = mask.copy()
    pad: np.ndarray = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), np.uint8)
    cv2.floodFill(flooded, pad, (0, 0), 255)
    return mask | cv2.bitwise_not(flooded)


def _keep_main_part(mask: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """只保留与 ref 重叠最多的那块连通域。"""
    num, labels, _, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best, best_overlap = 0, -1
    for i in range(1, num):
        overlap: int = int(((labels == i) & (ref > 0)).sum())
        if overlap > best_overlap:
            best, best_overlap = i, overlap
    if best == 0:
        return mask
    return (labels == best).astype(np.uint8) * 255


def _photo_foreground(small: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """「比背景亮」或「比背景鲜艳」的区域当作物体候选，双阈值滞回提取。

    单阈值会把物体身上淡的半透明部分切掉、把桌面的亮反光收进来；滞回让
    弱阈值区域只要和强阈值的核心连通就保留，物体能被完整地连成一片。"""
    lab: np.ndarray = cv2.cvtColor(cv2.medianBlur(small, 5),
                                   cv2.COLOR_BGR2LAB).astype(np.float32)
    L: np.ndarray = lab[:, :, 0]
    chroma: np.ndarray = np.sqrt((lab[:, :, 1] - 128.0) ** 2
                                 + (lab[:, :, 2] - 128.0) ** 2)
    lum_hi, lum_lo, chr_hi, chr_lo = _photo_background_cues(lab)
    strong: np.ndarray = ((L > lum_hi) | (chroma > chr_hi)).astype(np.uint8)
    weak: np.ndarray = ((L > lum_lo) | (chroma > chr_lo)).astype(np.uint8)
    num_weak, weak_labels = cv2.connectedComponents(weak, connectivity=8)
    seeded: np.ndarray = np.zeros(num_weak, bool)
    seeded[np.unique(weak_labels[strong > 0])] = True
    seeded[0] = False
    mask: np.ndarray = np.where(seeded[weak_labels], 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return mask, lab


def _split_core_by_shade(core: np.ndarray, chroma: np.ndarray, L: np.ndarray,
                         chr_hi: float, lum_hi: float
                         ) -> list[np.ndarray]:
    """把一个核心按更严的彩度/亮度阈值再切细，返回核心自身或它的几片。

    两张同色贴纸、一摞卡片贴在一起时，前景掩码和强阈值核心都连成一片，但它们
    的印刷色、新旧程度仍有深浅差：阈值往严里慢慢拧，几张纸就依次分开。球面、
    圆顶这类单个物体的明暗渐变也会被切，但切出来总是一大一小（亮的那侧只是一
    条月牙），所以要求每片都占核心的 12% 以上、最大的一片不超过 75%、几片合
    起来还要占核心的 60%，不满足就原样返回；几步里切得最细的那一档优先。"""
    area: float = float((core > 0).sum())
    if area <= 0:
        return [core]
    best: list[np.ndarray] = []
    for arr, base, step in ((chroma, chr_hi, 4.0), (L, lum_hi, 8.0)):
        for k in range(1, 7):
            level: float = base + step * k
            if level >= 254.0:
                break
            sub: np.ndarray = ((core > 0) & (arr > level)).astype(np.uint8)
            num, labels, stats, _ = cv2.connectedComponentsWithStats(
                sub, connectivity=8)
            pieces: list[np.ndarray] = [(labels == i).astype(np.uint8) * 255
                                        for i in range(1, num)
                                        if stats[i, cv2.CC_STAT_AREA] >= area * 0.12]
            if not 2 <= len(pieces) <= 4 or len(pieces) <= len(best):
                continue
            sizes: list[float] = [float((p > 0).sum()) for p in pieces]
            if max(sizes) > area * 0.75 or sum(sizes) < area * 0.60:
                continue
            best = pieces
    return best or [core]


def _split_touching_objects(mask: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """把被闭运算粘成一片的多个物体按各自的核心拆开。

    一排贴纸、一摞卡片之间只隔十来像素，前景掩码的闭运算会把它们连成一整块；
    整块的轮廓既不是长方形也不是任何单一形状，只能当「其他」丢掉。这里用强
    阈值核心（鲜艳或明显更亮的主体）当分水岭种子做最近核心划分，再各自内缩
    一像素断开。

    判定要不要拆：一块里有 3 个以上核心直接拆；只有 2 个核心时，先看两个
    核心的「分界线」是不是一道细腰——粘在一起的两张贴纸在接缝处只有几个
    像素厚，而一个物体身上两块亮斑之间是宽厚的实体，不该被切开。同色的几张
    纸连成一个核心时，先在核心内部按更严的阈值再分一次（见 _split_core_by_shade），
    分出来的两片就直接当两块拆。"""
    area_img: float = float(mask.size)
    lum_hi, _, chr_hi, _ = _photo_background_cues(lab)
    L: np.ndarray = lab[:, :, 0]
    chroma: np.ndarray = np.sqrt((lab[:, :, 1] - 128.0) ** 2
                                 + (lab[:, :, 2] - 128.0) ** 2)
    strong: np.ndarray = ((L > lum_hi) | (chroma > chr_hi)).astype(np.uint8)
    num_s, strong_labels, stats_s, _ = cv2.connectedComponentsWithStats(
        strong, connectivity=8)
    seeds: list[int] = [i for i in range(1, num_s)
                        if stats_s[i, cv2.CC_STAT_AREA] >= area_img * 0.005]
    if len(seeds) < 3:
        return mask
    # 种子：(核心掩码, 是否是由细分得到的)。细分得到的种子只要两片就足以拆开
    seed_masks: list[tuple[np.ndarray, bool]] = []
    for s in seeds:
        core: np.ndarray = (strong_labels == s).astype(np.uint8) * 255
        pieces: list[np.ndarray] = _split_core_by_shade(core, chroma, L,
                                                        chr_hi, lum_hi)
        if len(pieces) > 1:
            seed_masks.extend((p, True) for p in pieces)
        else:
            seed_masks.append((core, False))
    num, labels, _, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out: np.ndarray = mask.copy()
    kernel: np.ndarray = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    for i in range(1, num):
        comp: np.ndarray = labels == i
        inside: list[int] = [k for k, (sm, _) in enumerate(seed_masks)
                             if np.any((sm > 0) & comp)]
        # 只有 3 个以上核心才拆：一个物体上偶尔有第二块亮斑，两个都能凑巧，
        # 但「一块里挤着三四个各自独立的核心」基本就是一堆挨着的物体了。
        # 细分核心里分出来的两片是例外：同色物体上深浅的接缝已经过一轮筛选
        if len(inside) < 3 and not (len(inside) == 2
                                    and all(seed_masks[k][1] for k in inside)):
            continue
        best_d: np.ndarray = np.full(mask.shape, np.inf, np.float32)
        best_k: np.ndarray = np.zeros(mask.shape, np.int32)
        for k, idx in enumerate(inside):
            # 到第 k 个核心的最近距离：核心之外的距离场，核心内部为 0
            free: np.ndarray = np.where(seed_masks[idx][0] > 0, 0, 255).astype(np.uint8)
            dist: np.ndarray = cv2.distanceTransform(free, cv2.DIST_L2, 5)
            closer: np.ndarray = comp & (dist < best_d)
            best_d[closer] = dist[closer]
            best_k[closer] = k + 1
        out[comp] = 0
        for k in range(1, len(inside) + 1):
            piece: np.ndarray = (comp & (best_k == k)).astype(np.uint8) * 255
            piece = cv2.erode(piece, kernel)  # 内缩一像素，保证彼此不再连通
            out[piece > 0] = 255
    return out


def _drop_glare_lobe(mask: np.ndarray, lab: np.ndarray,
                     grad: np.ndarray) -> np.ndarray:
    """按物体自身的彩度建前景模型，去掉连在物体边上的「灰白反光块」。

    台面是一块上过漆的板子，对面光会照出一大片灰白反光；反光块和物体
    一样亮甚至更亮，亮度和彩度都分不开它，于是被并进物体轮廓，把方形
    盖子判成五边形。物体本身是鲜艳的（彩度 37 而反光只有 6），所以用
    物体内核的彩度当中位数作模型：彩度远低于它的像素不算物体。白色、
    灰色物体（白盘、白开关）内核彩度本来就低，直接跳过。

    但「彩度低」也可能是物体的另一半（八边形盒子的米色外沿就是浅色），
    所以再加一条：只有这块低彩度区域的**外边界没有真实边缘**（只是反光
    的柔和过渡，梯度远低于物体边界的梯度）时才去掉它。"""
    core: np.ndarray = cv2.erode(
        (mask > 0).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    if core.sum() < 100:
        return mask
    chroma: np.ndarray = np.sqrt((lab[:, :, 1] - 128.0) ** 2
                                 + (lab[:, :, 2] - 128.0) ** 2)
    core_chroma: float = float(np.median(chroma[core > 0]))
    if core_chroma < 20.0:
        return mask  # 物体本身是白的/灰的，谈不上「反光比物体淡」
    loose: np.ndarray = (mask > 0) & (chroma < 0.40 * core_chroma)
    ratio: float = float(loose.sum()) / max(1.0, float((mask > 0).sum()))
    if not 0.05 < ratio < 0.5:
        return mask
    kept: np.ndarray = (mask > 0) & ~loose
    if kept.sum() < 100:
        return mask
    ring_kernel: np.ndarray = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    outside: np.ndarray = (cv2.dilate(mask, ring_kernel) > 0) & (mask == 0)
    near_loose: np.ndarray = outside & (cv2.dilate(loose.astype(np.uint8),
                                                   ring_kernel) > 0)
    near_kept: np.ndarray = outside & (cv2.dilate(kept.astype(np.uint8),
                                                  ring_kernel) > 0)
    if not near_loose.any() or not near_kept.any():
        return mask
    loose_edge: float = float(grad[near_loose].mean())
    kept_edge: float = float(grad[near_kept].mean())
    if loose_edge > 0.55 * kept_edge:
        return mask  # 低彩度那块自己也有真实边界，是物体的另一半
    trimmed: np.ndarray = np.where(kept, 255, 0).astype(np.uint8)
    return _fill_mask_holes(_keep_main_part(trimmed, mask))


def _prune_thin_parts(mask: np.ndarray, max_radius: int = 5) -> np.ndarray:
    """剪掉细长突起：吊线、引线、笔尖这类东西会把轮廓拉成畸形。"""
    area: float = float((mask > 0).sum())
    radius: int = int(min(max_radius, max(3, round(0.012 * math.sqrt(area)))))
    kernel: np.ndarray = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    opened: np.ndarray = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if not opened.any():
        return mask
    return _keep_main_part(opened, mask)


def _mask_solidity(mask: np.ndarray) -> float:
    """掩码主体轮廓的填充率（面积 / 凸包面积）。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0
    contour: np.ndarray = max(contours, key=cv2.contourArea)
    return float(abs(cv2.contourArea(contour))
                 / (abs(cv2.contourArea(cv2.convexHull(contour))) + 1e-9))


def _overexposed_fraction(img: np.ndarray, mask: np.ndarray,
                          level: int = 235) -> float:
    """掩码内「三个通道都快顶到 255」的像素占比。

    信号灯、路灯这类发光体在照片里是一片过曝的白，轮廓只反映光晕，不反映
    物体本身的边；被闪光灯打爆的高光同理。一整块过曝区域谈不上形状。"""
    clipped: np.ndarray = img.min(axis=2) >= level
    body: np.ndarray = mask > 0
    if not body.any():
        return 0.0
    return float(clipped[body].mean())


def _is_surface_glare(mask: np.ndarray, lab: np.ndarray,
                      grad: np.ndarray) -> bool:
    """这块区域是不是「同一块台面被照亮」而不是一个独立物体。

    木桌面上的反光斑只看亮度和彩度分不开：它比周围亮一大截，但因为照亮的
    还是同一块木头，彩度和周围几乎一样；真实物体换了材质，彩度通常差很多
    或明显更低（白纸、白面板反而是更淡）。再加一条「边界弱」——反光斑没有
    真正的边，只有亮度的柔和过渡。三个条件同时成立才当成反光。"""
    body: np.ndarray = mask > 0
    if body.sum() < 100:
        return False
    small_k: np.ndarray = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ring_k: np.ndarray = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    ring: np.ndarray = (cv2.dilate(mask, ring_k) > 0) & ~(cv2.dilate(mask, small_k) > 0)
    if ring.sum() < 50:
        return False
    chroma: np.ndarray = np.sqrt((lab[:, :, 1] - 128.0) ** 2
                                 + (lab[:, :, 2] - 128.0) ** 2)
    L: np.ndarray = lab[:, :, 0]
    in_l: float = float(L[body].mean())
    out_l: float = float(L[ring].mean())
    in_c: float = float(chroma[body].mean())
    out_c: float = float(chroma[ring].mean())
    if in_l - out_l < 25.0:
        return False
    if not 0.75 <= in_c / (out_c + 1e-6) <= 1.20:
        return False
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return False
    band: np.ndarray = np.zeros_like(mask)
    cv2.polylines(band, [max(contours, key=cv2.contourArea)], True, 255, 3)
    return float(grad[band > 0].mean()) < 70.0


def _refine_with_grabcut(img: np.ndarray, mask: np.ndarray,
                        erode_px: int = 5, iters: int = 5,
                        block: Optional[np.ndarray] = None) -> np.ndarray:
    """GrabCut 精修：掩码内核作确定前景，画面边框作确定背景。

    阈值掩码只能保证「大致在物体上」，边界会被阴影、反光啃掉几块。让
    GrabCut 按颜色模型重新分配一次，边界会贴回真实的物体轮廓。

    block 是「别的候选块」占住的像素，一律当确定背景：一排同色贴纸彼此只隔
    十来像素，不拦住的话 GrabCut 会顺着颜色把它们串成一大块。"""
    h, w = mask.shape
    core: np.ndarray = cv2.erode(
        (mask > 0).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1,) * 2))
    if core.sum() < 50:
        core = (mask > 0).astype(np.uint8)
    gc: np.ndarray = np.full((h, w), cv2.GC_PR_BGD, np.uint8)
    gc[core > 0] = cv2.GC_FGD
    band: int = max(3, int(0.012 * min(h, w)))
    gc[:band, :] = cv2.GC_BGD
    gc[-band:, :] = cv2.GC_BGD
    gc[:, :band] = cv2.GC_BGD
    gc[:, -band:] = cv2.GC_BGD
    if block is not None:
        gc[block > 0] = cv2.GC_BGD
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, gc, None, bg_model, fg_model, iters,
                    cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return mask
    refined: np.ndarray = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
                           ).astype(np.uint8) * 255
    num, labels, _, _ = cv2.connectedComponentsWithStats(refined, connectivity=8)
    best, best_overlap = 0, -1
    for i in range(1, num):
        overlap: int = int(((labels == i) & (core > 0)).sum())
        if overlap > best_overlap:
            best, best_overlap = i, overlap
    if best == 0:
        return mask
    return (labels == best).astype(np.uint8) * 255


def _smooth_contour(contour: np.ndarray, samples: int = 240,
                    sigma_frac: float = 0.008) -> np.ndarray:
    """按弧长重采样并做周期性高斯平滑。

    掩码边界是逐像素的，直接拟合多边形会在一堆锯齿上切出多余的顶点；
    沿弧长平滑能把锯齿抹平，同时保留真实拐角。"""
    pts: np.ndarray = contour.reshape(-1, 2).astype(np.float32)
    if len(pts) < 8:
        return pts
    closed: np.ndarray = np.vstack([pts, pts[:1]])
    step: np.ndarray = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s: np.ndarray = np.concatenate([[0.0], np.cumsum(step)])
    if s[-1] <= 0:
        return pts
    t: np.ndarray = np.linspace(0.0, s[-1], samples, endpoint=False)
    resampled: np.ndarray = np.stack([
        np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], axis=1)
    sigma: float = max(1.0, sigma_frac * samples)
    radius: int = int(3 * sigma)
    kernel: np.ndarray = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    out: np.ndarray = np.empty_like(resampled)
    for d in range(2):
        padded: np.ndarray = np.concatenate(
            [resampled[-radius:, d], resampled[:, d], resampled[:radius, d]])
        out[:, d] = np.convolve(padded, kernel, "same")[radius:-radius]
    return out.astype(np.float32)


def _cut_weak_boundary(mask: np.ndarray, grad: np.ndarray,
                       ratio: float = 0.30, min_run: float = 0.22,
                       rounds: int = 3) -> np.ndarray:
    """把「边界上没有真实边缘」的一段换成一条弦。

    桌面上一块亮反光、一片阴影会和物体连成一片，多出来的那块和物体之间
    并没有真正的边，只是亮度渐变；识别出的轮廓在那一段的梯度支持很弱。
    找到最长的一段弱边界，用弦把它切掉，物体轮廓就恢复了。"""
    h, w = mask.shape
    for _ in range(rounds):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        if not contours:
            return mask
        contour = max(contours, key=cv2.contourArea)
        pts: np.ndarray = _smooth_contour(contour)
        xs: np.ndarray = np.clip(pts[:, 0].round().astype(int), 0, w - 1)
        ys: np.ndarray = np.clip(pts[:, 1].round().astype(int), 0, h - 1)
        support: np.ndarray = grad[ys, xs].astype(np.float64)
        k: np.ndarray = np.ones(7) / 7.0
        support = np.convolve(np.concatenate([support[-3:], support, support[:3]]),
                              k, "same")[3:-3]
        weak: np.ndarray = support < ratio * float(np.median(support))
        n: int = len(weak)
        if weak.sum() < min_run * n:
            return mask
        doubled: np.ndarray = np.concatenate([weak, weak])
        best_len, best_start = 0, 0
        run_start, run_len = 0, 0
        for j in range(2 * n):
            if doubled[j]:
                if run_len == 0:
                    run_start = j
                run_len += 1
                if run_len > best_len and run_len <= n:
                    best_len, best_start = run_len, run_start
            else:
                run_len = 0
        if best_len < min_run * n:
            return mask
        i0: int = best_start % n
        i1: int = (best_start + best_len - 1) % n
        if i1 <= i0:
            keep: np.ndarray = np.arange(i1 + 1, i0 + 1)
        else:
            keep = np.concatenate([np.arange(i1 + 1, n), np.arange(0, i0 + 1)])
        poly: np.ndarray = pts[keep].reshape(-1, 1, 2).astype(np.int32)
        if len(poly) < 5:
            return mask
        cut: np.ndarray = np.zeros((h, w), np.uint8)
        cv2.fillPoly(cut, [poly], 255)
        if (cut > 0).sum() < 0.5 * (mask > 0).sum():
            return mask
        mask = _fill_mask_holes(cut)
    return mask


def _edge_closed_shapes(small: np.ndarray, grad: np.ndarray,
                        min_ratio: float) -> list[np.ndarray]:
    """被强边缘围住的区域也算物体（物体和背景一样白/一样暗时用）。

    白色开关面板贴在同样的白墙上，亮度和彩度都和背景没差别，阈值分割
    完全分不开；但面板的边框、缝隙在梯度图上是很清楚的闭合边。"""
    h, w = small.shape[:2]
    area_img: float = float(h * w)
    # 取梯度的高分位做阈值：物体的边框、缝隙是画面里最强的一批边缘
    threshold: float = max(18.0, float(np.percentile(grad, 92.0)))
    edges: np.ndarray = (grad > threshold).astype(np.uint8) * 255
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    free: np.ndarray = cv2.bitwise_not(edges)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    shapes: list[np.ndarray] = []
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < area_img * max(0.01, min_ratio):
            continue
        x, y, bw, bh = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                        stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue  # 贴着画面边缘的是背景本身
        if bw > w * 0.85 and bh > h * 0.85:
            continue  # 两个方向都几乎铺满画面：树叶围出的天空这类背景残留
        comp: np.ndarray = _fill_mask_holes((labels == i).astype(np.uint8) * 255)
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour: np.ndarray = max(contours, key=cv2.contourArea)
        edge_band: np.ndarray = np.zeros_like(comp)
        cv2.polylines(edge_band, [contour], True, 255, 3)
        if float(grad[edge_band > 0].mean()) < 40.0:
            continue
        comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        # 边缘围出的区域常被内部的按钮、螺丝切出缺口，平滑要更狠一些
        shapes.append(_smooth_contour(max(contours, key=cv2.contourArea),
                                      sigma_frac=0.02))
    shapes.sort(key=lambda p: -abs(cv2.contourArea(
        p.reshape(-1, 1, 2).astype(np.int32))))
    return shapes


def _dense_edge_shapes(small: np.ndarray, grad: np.ndarray,
                       min_ratio: float = 0.05) -> list[np.ndarray]:
    """密集细线连成一片的区域也算物体（百叶风口、格栅、条纹盒子）。

    风口和它所在的墙一样白，但格栅是密密麻麻的短直线，梯度图上一片「繁荣」；
    墙面则是平的。把边缘按高分位二值化，再用较大的核闭运算把相邻线条粘成
    一整块，外轮廓就是风口的外框。面积门槛要高：镜头光斑、灯串这类小面积
    的高频区域也会结块，但它们远小于「一个物件该占的画面比例」。"""
    h, w = small.shape[:2]
    area_img: float = float(h * w)
    threshold: float = max(18.0, float(np.percentile(grad, 92.0)))
    edges: np.ndarray = (grad > threshold).astype(np.uint8) * 255
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    blob: np.ndarray = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(blob, connectivity=8)
    shapes: list[np.ndarray] = []
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < area_img * min_ratio:
            continue
        x, y, bw, bh = (stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                        stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT])
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue  # 贴边的是背景里的树冠、楼房
        if bw > w * 0.85 and bh > h * 0.85:
            continue
        comp: np.ndarray = _fill_mask_holes((labels == i).astype(np.uint8) * 255)
        if _overexposed_fraction(small, comp) > 0.08:
            # 亮着的灯具：灯罩本体是方形，但光晕射线也是细密高梯度线，被这
            # 条路线连成一大块，轮廓被射线拉成长条/尖角（9.jpg 的两盏方灯）。
            # 先用大一点的椭圆核做开运算，细射线直接被剥掉；剥完剩下的灯罩
            # 本体按最小外接矩形量外框——实物有圆角和透视，矩形拟合比逐点
            # 多边形更接近人工标注的外框（和 _long_thin_rect 是同一思路）。
            radius: int = int(round(0.10 * min(bw, bh)))
            opened: np.ndarray = cv2.morphologyEx(
                comp, cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                          (2 * radius + 1, 2 * radius + 1)))
            if opened.any():
                opened = _keep_main_part(opened, comp)
                ys, xs = np.nonzero(opened)
                rect = cv2.minAreaRect(
                    np.column_stack([xs, ys]).astype(np.float32))
                (_, (rw, rh), _) = rect
                rect_area: float = float(rw * rh)
                body_area: float = float((opened > 0).sum())
                if (rect_area >= area_img * min_ratio and rect_area > 0
                        and 0.60 <= body_area / rect_area
                        and max(rw, rh) / (min(rw, rh) + 1e-9) < 2.5):
                    shapes.append(cv2.boxPoints(rect).astype(np.float32))
                    continue
                comp = opened
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        shapes.append(_smooth_contour(max(contours, key=cv2.contourArea),
                                      sigma_frac=0.02))
    shapes.sort(key=lambda p: -abs(cv2.contourArea(
        p.reshape(-1, 1, 2).astype(np.int32))))
    return shapes


def _mask_component_shapes(small: np.ndarray, mask: np.ndarray, lab: np.ndarray,
                           grad: np.ndarray, min_ratio: float
                           ) -> list[np.ndarray]:
    """把一张前景掩码里的每个连通块逐个细化、量出轮廓（坐标仍按 small 尺寸）。"""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    area_img: float = float(mask.size)
    small_h, small_w = small.shape[:2]
    shapes: list[np.ndarray] = []
    big_blocks: int = int(sum(1 for i in range(1, num)
                              if stats[i, cv2.CC_STAT_AREA] >= area_img * min_ratio))
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < area_img * min_ratio:
            continue
        comp: np.ndarray = _fill_mask_holes((labels == i).astype(np.uint8) * 255)
        # 画面里有一堆大小相近的候选块（一排贴纸）时，别的块占住的像素不许长进来：
        # 一排同色贴纸彼此只隔十来像素，不设这个限制 GrabCut 会顺着颜色串成一大块
        others: Optional[np.ndarray] = None
        if big_blocks >= 3:
            others = mask.copy()
            others[labels == i] = 0
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour: np.ndarray = max(contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw > small_w * 0.85 and bh > small_h * 0.85:
            continue  # 两个方向都几乎铺满画面：整片背景（天空、墙面）的残留
        edge_band: np.ndarray = np.zeros_like(comp)
        cv2.polylines(edge_band, [contour], True, 255, 3)
        if float(grad[edge_band > 0].mean()) < 40.0:
            continue  # 轮廓上没有真实边缘：只是桌面的明暗分界
        comp = _prune_thin_parts(comp)
        erode_px: int = int(np.clip(0.025 * min(bw, bh), 3, 9))
        comp = _refine_with_grabcut(small, comp, erode_px=erode_px,
                                    block=others)
        # GrabCut 会顺着颜色把吊线、挂绳这类细东西一起长回来，剪一遍再分析轮廓。
        # 只有剪完「更像一整块」时才采用：剪掉的若是物体本身的薄边（橡皮露头这种），
        # 填充率反而会掉，那就保留原掩码
        pruned: np.ndarray = _prune_thin_parts(comp)
        if _mask_solidity(pruned) > _mask_solidity(comp) + 0.05:
            comp = pruned
        if _overexposed_fraction(small, comp) > 0.08:
            continue  # 主体大面积三通道过曝：是发光的路灯/信号灯，不是能测边的实物
        comp = _drop_glare_lobe(comp, lab, grad)
        comp = _cut_weak_boundary(comp, grad)
        if _is_surface_glare(comp, lab, grad):
            continue  # 台面反光斑：亮但彩度与周围一致、边界又软，不是物体
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        smoothed: np.ndarray = _smooth_contour(
            max(contours, key=cv2.contourArea))
        if abs(cv2.contourArea(smoothed.reshape(-1, 1, 2).astype(np.int32))) \
                < area_img * min_ratio:
            continue
        shapes.append(smoothed)
    return shapes


def _surface_dominates(lab: np.ndarray, shapes: list[np.ndarray]) -> bool:
    """最大的一块是不是「一整片浅色平面」（背景），而不是物体本身。

    楼梯、墙面、天花板这类浅色平面在照片里又亮又大，前景分割会把整片平面切成
    一块，贴在平面上的小物体反而被吞在里面。判据：这块占画面 15% 以上，平均彩度
    还低于背景的彩度阈值——物体多少带点颜色，浅色平面没有。"""
    if not shapes:
        return True
    big: np.ndarray = max(shapes, key=lambda c: abs(cv2.contourArea(
        c.reshape(-1, 1, 2).astype(np.int32))))
    region: np.ndarray = np.zeros(lab.shape[:2], np.uint8)
    cv2.drawContours(region, [big.reshape(-1, 1, 2).astype(np.int32)], -1, 255, -1)
    sel: np.ndarray = region > 0
    if float(sel.sum()) < 0.15 * float(sel.size):
        return False
    chroma: np.ndarray = np.sqrt((lab[:, :, 1] - 128.0) ** 2
                                 + (lab[:, :, 2] - 128.0) ** 2)
    _, _, chr_hi, _ = _photo_background_cues(lab)
    return float(chroma[sel].mean()) < chr_hi


def _saturated_color_mask(lab: np.ndarray) -> np.ndarray:
    """只留「比背景鲜艳得多」的色块。

    背景是浅色平面（楼梯、墙面、天花板）时，前景掩码会把整片平面收进来，贴在
    平面上的小物体反而被吞掉。平面的彩度水平取自画面边框，阈值往上提一档，剩
    下的就是黄底警示贴、彩色标签这类物体。"""
    chroma: np.ndarray = np.sqrt((lab[:, :, 1] - 128.0) ** 2
                                 + (lab[:, :, 2] - 128.0) ** 2)
    _, _, chr_hi, _ = _photo_background_cues(lab)
    level: float = max(chr_hi * 1.5, chr_hi + 10.0)
    mask: np.ndarray = (chroma > level).astype(np.uint8) * 255
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))


# ============================ 照片模式：同色区域归并成图形 ============================

def _lab_bg_color(lab: np.ndarray) -> np.ndarray:
    """画面最外一圈像素的 Lab 中位颜色，作为整幅背景的颜色模型。

    颜色路线把「离背景色足够远的同色块」当图形候选：照片里画面边缘几乎
    一定是桌面、墙面或天空，拿它的中位数当背景色，什么颜色算背景就能随
    每张照片的拍摄条件自适应（和 _photo_background_cues 用边框估亮度、
    彩度阈值是同一个思路，这里要的是完整的颜色向量）。"""
    h, w = lab.shape[:2]
    band: int = max(3, int(0.015 * min(h, w)))
    ring: np.ndarray = np.zeros((h, w), bool)
    ring[:band, :] = True
    ring[-band:, :] = True
    ring[:, :band] = True
    ring[:, -band:] = True
    return np.asarray(np.median(lab[ring], axis=0), np.float64)


def _same_material(c1: np.ndarray, c2: np.ndarray, l_tol: float = 105.0,
                   chroma_tol: float = 26.0) -> bool:
    """两种主色是不是同一材质：色度几乎一样、亮度差在光照渐变范围内。

    k 均值常把同一个物体按受光面/背光面拆成两个颜色簇（亮绿 + 暗绿），
    色度相同、只是亮度差了一截；这类直接相邻的块应当并回同一个图形，否则
    圆润的塑料盒会被高光线切成两半。黑与白虽然色度都接近 0，亮度却差 200
    以上，不会被误判成同一材质。"""
    return bool(abs(float(c1[0]) - float(c2[0])) <= l_tol
               and math.hypot(float(c1[1]) - float(c2[1]),
                              float(c1[2]) - float(c2[2])) <= chroma_tol)


def _dominant_shape_colors(lab: np.ndarray, bg: np.ndarray,
                           min_pixels: int) -> list[dict]:
    """k 均值找主色，留下能当图形候选的（占比够大、离背景色够远）。

    每个候选色带一个吸收半径：物体表面的明暗渐变、轻微反光都要落在半径
    内，图形才不会被照度不均切成碎片；半径同时受「到背景色的距离」约束，
    保证同色掩码不会顺着相近的颜色长进背景里。"""
    sample: np.ndarray = lab[::2, ::2].reshape(-1, 3).astype(np.float32)
    k: int = 8
    if len(sample) < 10 * k:
        k = max(2, len(sample) // 10)
    if k < 2:
        return []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(sample, k, None, criteria, 3,
                                    cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    order: list[int] = sorted(
        range(k), key=lambda i: -int(np.count_nonzero(labels == i)))
    picked: list[dict] = []
    for i in order:
        member: np.ndarray = sample[labels == i]
        if len(member) < min_pixels:
            continue
        center: np.ndarray = centers[i].astype(np.float64)
        if any(np.linalg.norm(center - p["color"]) < 14.0 for p in picked):
            continue  # 和已选主色几乎重合（k 切偏了），只留一个
        d_bg: float = float(np.linalg.norm(center - bg))
        if d_bg < 38.0:
            continue  # 与背景色分不开：桌面的阴影、木纹的深浅都算背景
        # 灰色簇对灰色背景：两边都不带颜色，只是同一块表面的照度、纹理差
        # （暗木桌上的划痕反光、纸面的阴影渐变），不构成「另一种颜色」。
        # 只有亮度差出 90 以上的（白纸压在深色桌上）才算独立的东西
        chroma_c: float = math.hypot(float(center[1]) - 128.0,
                                     float(center[2]) - 128.0)
        chroma_bg: float = math.hypot(float(bg[1]) - 128.0,
                                      float(bg[2]) - 128.0)
        if chroma_c < 22.0 and chroma_bg < 22.0 \
                and abs(float(center[0]) - float(bg[0])) < 90.0:
            continue
        spread: float = float(np.percentile(
            np.linalg.norm(member - center, axis=1), 95))
        radius: float = float(np.clip(1.5 * spread, 12.0, min(50.0, 0.55 * d_bg)))
        picked.append(dict(color=center, radius=radius))
    return picked


def _color_grad(lab: np.ndarray) -> np.ndarray:
    """Lab 三通道各自的 Sobel 梯度幅值取最大：等亮度但不同色的边界也看得见。

    find_photo_shapes 里的 grad 只算亮度通道，白贴纸贴在黄底上这类「亮度
    一样、颜色不同」的边界在亮度梯度图上几乎不可见；颜色路线恰恰要靠
    这种边界确认色块是真有边，所以 a、b 通道也要算一遍。"""
    mags: list[np.ndarray] = []
    for ch in range(3):
        mags.append(cv2.magnitude(
            cv2.Sobel(lab[:, :, ch], cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(lab[:, :, ch], cv2.CV_32F, 0, 1, ksize=3)))
    return np.maximum(np.maximum(mags[0], mags[1]), mags[2])


def _color_region_fragments(lab: np.ndarray, colors: list[dict],
                            frag_min: float) -> list[dict]:
    """每个候选颜色取「离它最近且在吸收半径内」的像素，拆成连通块。

    像素归属于距离最近的主色（而不是每个颜色各画各的掩码），几种颜色
    的块就不会互相重叠、重复报图形。"""
    h, w = lab.shape[:2]
    best: np.ndarray = np.full((h, w), np.inf, np.float32)
    best_idx: np.ndarray = np.zeros((h, w), np.int32)
    for i, c in enumerate(colors):
        d: np.ndarray = np.linalg.norm(
            lab - c["color"].astype(np.float32), axis=2)
        closer: np.ndarray = d < best
        best[closer] = d[closer]
        best_idx[closer] = i
    radii: np.ndarray = np.array([c["radius"] for c in colors], np.float32)
    labmap: np.ndarray = np.where(best < radii[best_idx], best_idx + 1, 0)
    labmap = labmap.astype(np.uint8)
    fragments: list[dict] = []
    for i in range(len(colors)):
        comp_mask: np.ndarray = (labmap == i + 1).astype(np.uint8) * 255
        comp_mask = cv2.morphologyEx(
            comp_mask, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        num, labels, stats, _ = cv2.connectedComponentsWithStats(
            comp_mask, connectivity=8)
        for j in range(1, num):
            if stats[j, cv2.CC_STAT_AREA] < frag_min:
                continue
            fragments.append(dict(
                color=i, mask=(labels == j).astype(np.uint8) * 255,
                area=float(stats[j, cv2.CC_STAT_AREA])))
    return fragments


def _is_color_glow(img: np.ndarray, grad_c: np.ndarray,
                   mask: np.ndarray) -> bool:
    """这片同色区域是不是灯发出的彩色光斑，而不是鲜艳的实物。

    _is_light_source 是给回退路线用的：只要求「亮得发色 + 光斑内部平滑」。
    同色路线按颜色圈地，圈出来的常是颜色鲜艳的实物本身（亮黄的铁盒盖：
    三通道 245/225/90，也满足亮得发色、盖面上大片平滑），再套那两条会
    把真盖子当灯扔掉。灯的光斑还有一条实物给不出来的特征：至少一个通道
    整片顶到量程顶（250 以上）——灯的亮度是溢出的，颜料的艳是有限的。"""
    body: np.ndarray = mask > 0
    if body.sum() < 50:
        return False
    px: np.ndarray = img[body].astype(np.int16)
    high: np.ndarray = px.max(axis=1)
    low: np.ndarray = px.min(axis=1)
    colored: float = float(((high >= 240) & (high - low >= 40)).mean())
    if colored < 0.08:
        return False
    if float((high >= 250).mean()) < 0.40:
        return False
    core: np.ndarray = cv2.erode(
        (mask > 0).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    return bool(core.any()) and float(grad_c[core].mean()) < 20.0


def _fragment_nested(inner: dict, outer: dict) -> bool:
    """一块是不是嵌在另一块的洞里（补洞的不是拆开的）。

    黄圆盖坐在浅棕托盘的凹槽里：托盘的色块被盖子挖出一个洞，盖子恰好
    把洞补上。Lab 里棕色本来就是「暗一档的黄」，两者色度几乎一样，按
    同材质判据会被误归并成一个图形——但托盘的外轮廓圈着盖子、两者互
    不相连，这种嵌套关系说明它们是叠放的两个物体。受光不均拆开的明暗
    块只沿接缝相连，互不包含。"""
    filled: np.ndarray = _fill_mask_holes(outer["mask"])
    inner_pixels: float = float((inner["mask"] > 0).sum())
    if inner_pixels <= 0:
        return False
    overlap: float = float(((inner["mask"] > 0) & (filled > 0)).sum())
    return overlap >= 0.85 * inner_pixels


def _color_region_shapes(small: np.ndarray, lab: np.ndarray, grad: np.ndarray,
                         min_ratio: float) -> list[np.ndarray]:
    """同色区域路线：把「同一种颜色」当独立线索，同色相连或同色的多块
    区域归并成一个图形。

    亮度/彩度阈值分割只认「比背景亮或比背景鲜艳」的物体：黄圆盖嵌在浅棕
    托盘里、白眼球嵌在黑眼眶里，和背景谁也不比谁亮，阈值分割只能把它们
    连成托盘的外轮廓。颜色路线不看亮暗，直接按颜色圈地：k 均值找出占比
    够大、离背景色够远的主色，同色连通块就是图形候选；同色多块区域按
    「缝隙里是别的颜色（遮挡物）还是背景色（只是并排摆放）」决定要不要
    归并回一个图形——被遮挡拆开的碎块归并，并排的同色物体不归并；受光
    不均被拆开的同材质明暗块（同色度、亮度差一截）也归并。"""
    area_img: float = float(lab.shape[0] * lab.shape[1])
    min_area: float = area_img * min_ratio
    bg: np.ndarray = _lab_bg_color(lab)
    # 采样是隔行隔列抽的，样本数约为像素数的 1/4，门槛要换算回样本尺度
    colors: list[dict] = _dominant_shape_colors(
        lab, bg, min_pixels=max(400.0, 0.5 * min_area / 4.0))
    if not colors:
        return []
    # 比最小图形面积小得多的碎块单独够不成图形，但可以是遮挡拆开的残片
    frag_min: float = max(150.0, 0.18 * min_area)
    fragments: list[dict] = _color_region_fragments(lab, colors, frag_min)
    if not fragments:
        return []
    grad_c: np.ndarray = _color_grad(lab)

    # ---- 同色/同材质的相邻块归并（并查集） ----
    n: int = len(fragments)
    parent: list[int] = list(range(n))
    pair_gap: dict[int, float] = {}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    dists: list[np.ndarray] = [
        cv2.distanceTransform((f["mask"] == 0).astype(np.uint8),
                              cv2.DIST_L2, 3)
        for f in fragments]
    for a in range(n):
        for b in range(a + 1, n):
            fa, fb = fragments[a], fragments[b]
            gap: float = float(dists[a][fb["mask"] > 0].min())
            same_color: bool = fa["color"] == fb["color"]
            if same_color:
                # 同色：间隙按块的大小放宽——遮挡物通常比被挡的图形小一截；
                # 大小差出 12 倍以上的两块不会是一个图形被拆开的（大块旁边
                # 的反光碎屑、高光斑不该把大块拖进归并）
                if min(fa["area"], fb["area"]) < 0.08 * max(fa["area"],
                                                            fb["area"]):
                    continue
                limit: float = max(9.0, 0.30 * math.sqrt(min(fa["area"],
                                                             fb["area"])))
            elif _same_material(colors[fa["color"]]["color"],
                                colors[fb["color"]]["color"]):
                limit = 4.0  # 同材质明暗块：只接「直接相邻」的，远了就不是一块了
            else:
                continue
            if gap > limit:
                continue
            # 一块嵌在另一块的洞里（黄圆盖坐在浅棕托盘的凹槽里、卡纸的圆窗）
            # 是两个物体叠放，不是一个物体被拆开，不归并。受光不均拆开的
            # 明暗块沿接缝相连，互不包含
            if _fragment_nested(fa, fb) or _fragment_nested(fb, fa):
                continue
            if same_color or gap > 1.5:
                # 缝隙桥接带：到两块都足够近、又不属于任何一块的像素。缝隙里
                # 是别的颜色（遮挡物）才归并；露出来的是背景色，说明两块只是
                # 并排放在桌面上，不是一个图形被拆开了
                bridge: np.ndarray = ((dists[a] <= gap + 2.0)
                                      & (dists[b] <= gap + 2.0)
                                      & (fa["mask"] == 0) & (fb["mask"] == 0))
                if not bridge.any():
                    continue
                bridge_color: np.ndarray = np.median(lab[bridge], axis=0)
                if float(np.linalg.norm(bridge_color - bg)) < 28.0:
                    continue
            # 直接相邻（gap≈1）的同材质明暗块没有缝隙可查：接缝两侧本来
            # 就是同一个物体受光不均的两面，直接并回一个图形
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
                pair_gap[ra] = max(pair_gap.get(ra, 0.0),
                                  pair_gap.pop(rb, 0.0), gap)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    shapes: list[np.ndarray] = []

    def try_shape(members: list[int], close_gap: float) -> None:
        """一组块合成一个候选：过得了全部关口就把轮廓收进 shapes。"""
        union: np.ndarray = fragments[members[0]]["mask"].copy()
        for m in members[1:]:
            union |= fragments[m]["mask"]
        raw_pixels: float = float((union > 0).sum())
        if len(members) == 1:
            # 空心描边环（手绘轮廓、印刷边框）同色相连也围不成实心图形：
            # 块自身的像素占外轮廓围成面积的比例太低就跳过，仍归笔迹管线
            contours, _ = cv2.findContours(union, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_NONE)
            if not contours:
                return
            enclosed: float = abs(cv2.contourArea(
                max(contours, key=cv2.contourArea))) + 1e-9
            if raw_pixels / enclosed < 0.40:
                return
        else:
            # 归并块：碎片合起来应当还是紧凑的一团（被咬掉一块的圆仍占
            # 凸包的绝大部分；散落一桌的同色小物并起来空隙很大）
            m_contours, _ = cv2.findContours(union, cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_NONE)
            if not m_contours:
                return
            hull_area: float = abs(cv2.contourArea(cv2.convexHull(
                np.vstack(m_contours)))) + 1e-9
            if len(members) > 4 or raw_pixels / hull_area < 0.50 \
                    or hull_area > 0.50 * area_img:
                return
            # 按最大的缝隙做闭运算，把遮挡物咬开的口子桥接回一个整体
            k: int = int(min(61, max(5, 2 * math.ceil(close_gap) + 1)))
            union = cv2.morphologyEx(
                union, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        comp: np.ndarray = _fill_mask_holes(union)
        if float((comp > 0).sum()) < min_area:
            return
        if _is_color_glow(small, grad_c, comp):
            return  # 发着彩色光、光斑内部又平滑的：灯芯光晕，不是能测边的实物
        if _is_surface_glare(comp, lab, grad):
            return  # 台面/木纹上的反光斑：比周围亮一截但彩度一样、边又软
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        if not contours:
            return
        contour: np.ndarray = max(contours, key=cv2.contourArea)
        edge_band: np.ndarray = np.zeros_like(comp)
        cv2.polylines(edge_band, [contour], True, 255, 3)
        if float(grad_c[edge_band > 0].mean()) < 30.0:
            return  # 边界上没有颜色差：只是照度渐变切出来的色块
        # 最后再验一次实心度：k 均值按亮度拆物体时，两块物体的碎片会交错
        # 连成月牙形、回旋镖形的怪轮廓，实心度低得离谱的不是图形
        solidity: float = abs(cv2.contourArea(contour)) / (
            abs(cv2.contourArea(cv2.convexHull(contour))) + 1e-9)
        if solidity < 0.55:
            return
        # 贴着画面边缘的色块是被画面裁了一半的东西，形状本身已不可考
        # （桌面沿、墙沿、伸出画面的立柱），不按图形报
        x, y, bw, bh = cv2.boundingRect(contour)
        if x <= 2 or y <= 2 or x + bw >= comp.shape[1] - 2 \
                or y + bh >= comp.shape[0] - 2:
            return
        shapes.append(_smooth_contour(contour))

    for root, members in groups.items():
        if len(members) == 1:
            try_shape(members, 0.0)
            continue
        # 先按归并块试；归并不成立（合起来不紧凑、块数太多）时退回逐块
        # 单独成图，别让一个坏的归并把本来好好的单块也搭进去
        union: np.ndarray = fragments[members[0]]["mask"].copy()
        for m in members[1:]:
            union |= fragments[m]["mask"]
        m_contours, _ = cv2.findContours(union, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_NONE)
        compact: bool = False
        if m_contours:
            hull_area: float = abs(cv2.contourArea(cv2.convexHull(
                np.vstack(m_contours)))) + 1e-9
            compact = (len(members) <= 4
                       and float((union > 0).sum()) / hull_area >= 0.50
                       and hull_area <= 0.50 * area_img)
        if compact:
            try_shape(members, pair_gap.get(root, 0.0))
        else:
            for m in members:
                try_shape([m], 0.0)
    shapes.sort(key=lambda p: -abs(cv2.contourArea(
        p.reshape(-1, 1, 2).astype(np.int32))))
    return shapes


def _drop_attached_regions(color_shapes: list[np.ndarray],
                           shapes: list[np.ndarray],
                           size: tuple[int, int]
                           ) -> tuple[list[np.ndarray], set[int]]:
    """去掉「阈值路线已经圈住的图形」所涵盖的同色块，只留真正的内部图形。

    同色路线按颜色核心圈地，轮廓缩在物体物理边缘的内侧：同一个图形两
    边都找到时，它的轮廓既和已有识别大面积重叠（IoU 高），或者整个
    落在已有识别的里面（色块是物体的印刷面、编号区——橡皮的蓝纸套、
    表盘的数字圈）。这类块不再补报，一个物体也不被拆成两半；只有阈值
    路线完全没看见的图形（整面墙里单独的一排色条、夜里立在路边的金属
    立柱）才会作为新图形加进来。

    反方向的情况也要处理：阈值路线把物体和贴在旁边的强反光/灯罩并成一个大
    轮廓，同色路线却单独圈出了正确的图形（20.jpg 的红色圆形剪纸连同顶灯被
    圈成八边形，同色路线找到真正的圆形）。这时如果同色图形类别不同、几乎
    覆盖整个父轮廓（IoU≥0.85 且面积≥父轮廓 85%），就让同色图形替换父轮廓，
    而不是把正确图形当重复扔掉。"""
    # 但「落在已有识别里面」也可能是叠在另一个物体上的独立图形：黄圆盖
    # 坐在浅棕托盘的凹槽里，阈值路线只圈出整个托盘（八边形），同色路线
    # 圈出的圆盖被当成「托盘里面的印刷面」丢掉。区分靠类别：同一个物体的
    # 印刷面、受光面与整体外形同类（橡皮的蓝色标签和橡皮都是长方形、纸盒
    # 顶面和纸盒都是梯形、一排红卡的色块和红卡都是长方形），而独立叠放的
    # 图形多半是另一种几何类别（圆盖是圆形、托盘是八边形）。只有类别不同、
    # 又明显不是同一轮廓（IoU 没高到近似重合）的内部色块才恢复。
    parent_groups: list[str] = [
        analyze_shape(s, None, photo=True)["group"] for s in shapes]
    parent_ellipse_err: list[float] = [
        _ellipse_fit_error(s.reshape(-1, 1, 2).astype(np.int32))
        for s in shapes]
    if not shapes or not color_shapes:
        return color_shapes, set()
    h, w = size
    kept: list[np.ndarray] = []
    fills: list[np.ndarray] = []
    parent_areas: list[float] = []
    for s in shapes:
        pts: np.ndarray = s.reshape(-1, 1, 2).astype(np.int32)
        fill: np.ndarray = np.zeros((h, w), np.uint8)
        cv2.fillPoly(fill, [pts], 255)
        fills.append(fill)
        parent_areas.append(abs(cv2.contourArea(pts)))
    replacements: dict[int, tuple[float, np.ndarray]] = {}
    for c in color_shapes:
        pts = c.reshape(-1, 1, 2).astype(np.int32)
        area_c: float = abs(cv2.contourArea(pts))
        if area_c <= 0:
            continue
        fill_c: np.ndarray = np.zeros((h, w), np.uint8)
        cv2.fillPoly(fill_c, [pts], 255)
        redundant: bool = False
        replacement_parent: Optional[int] = None
        for idx, (s, fill_s, parent_group) in enumerate(
                zip(shapes, fills, parent_groups)):
            iou: float = _loop_iou(c, s)
            inside: bool = (
                float(((fill_c > 0) & (fill_s > 0)).sum()) >= 0.80 * area_c)
            if iou < 0.45 and not inside:
                continue
            group: str = analyze_shape(c, None, photo=True)["group"]
            if group == "未知" or parent_group == "未知":
                redundant = True
            elif group == parent_group:
                # 同一个圆被阈值路线圈进了旁边的大反光/灯罩（20.jpg 红色剪纸
                # 连同顶灯成了一个大圆），颜色路线却是干净的小圆：轮廓几乎
                # 重合、同色图形明显更圆时换掉父轮廓
                color_err: float = _ellipse_fit_error(
                    c.reshape(-1, 1, 2).astype(np.int32))
                if group in ("圆形", "椭圆") and iou >= 0.85 \
                        and parent_areas[idx] > 0 \
                        and area_c >= 0.85 * parent_areas[idx] \
                        and color_err < 0.02 \
                        and parent_ellipse_err[idx] - color_err > 0.02:
                    replacement_parent = idx
                else:
                    redundant = True
            elif iou < 0.85:
                redundant = False  # 叠在父物体上的独立内部图形，两个都留
            elif parent_areas[idx] > 0 \
                    and area_c >= 0.85 * parent_areas[idx]:
                replacement_parent = idx  # 父轮廓被旁边反光/背景撑大了，换掉
            else:
                redundant = True
            break
        if replacement_parent is not None:
            prev = replacements.get(replacement_parent)
            if prev is None or area_c > prev[0]:
                replacements[replacement_parent] = (area_c, c)
        elif not redundant:
            kept.append(c)
    for _, c in replacements.values():
        kept.append(c)
    return kept, set(replacements)


def _panel_rectangle(small: np.ndarray,
                     shape: np.ndarray) -> Optional[np.ndarray]:
    """从一块大到认不出形状的色块里找出它表面上边缘笔直的矩形面板。

    同色路线圈住的是「整块物体」：12.jpg 的垃圾桶整片深色被圈成一大块，
    但真正像图形的部分是正面那两块带门缝的双门面板，外框四边是笔直的横竖
    线。这里先找横/竖直线段候选，再挑「四条边都有边缘支撑、又基本落在色块
    里面」的最大矩形——色块顶上的拱形棚顶、侧边的栏杆都落在矩形外，不会被
    并进来。只对占画面 8% 以上、又认不出类别的色块调用（12.jpg 的垃圾桶），
    普通物体的同色块仍走原来的轮廓判定。"""
    h, w = small.shape[:2]
    pts: np.ndarray = shape.reshape(-1, 1, 2).astype(np.int32)
    x0, y0, bw, bh = cv2.boundingRect(pts)
    fill: np.ndarray = np.zeros((h, w), np.uint8)
    cv2.fillPoly(fill, [pts], 255)
    shape_area: float = float((fill > 0).sum())
    if shape_area < 0.08 * h * w:
        return None
    gray: np.ndarray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges: np.ndarray = cv2.Canny(
        cv2.GaussianBlur(gray, (5, 5), 0), 20, 60)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=25,
        minLineLength=max(15, int(0.08 * min(bw, bh))), maxLineGap=8)
    if lines is None:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        length: float = math.hypot(x2 - x1, y2 - y1)
        ang: float = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        if 78.0 <= ang <= 102.0 and length >= 0.20 * bh:
            mx: float = (x1 + x2) / 2.0
            if x0 - 3 <= mx <= x0 + bw + 3:
                xs.append(mx)
        elif (ang <= 12.0 or ang >= 168.0) and length >= 0.12 * bw:
            my: float = (y1 + y2) / 2.0
            if y0 - 3 <= my <= y0 + bh + 3:
                ys.append(my)

    def cluster(vals: list[float]) -> list[float]:
        vals = sorted(vals)
        groups: list[list[float]] = []
        for v in vals:
            if not groups or v - groups[-1][-1] > 4.0:
                groups.append([v])
            else:
                groups[-1].append(v)
        return [float(np.mean(g)) for g in groups]

    xs = cluster(xs)
    ys = cluster(ys)
    if len(xs) < 2 or len(ys) < 2:
        return None
    # 每条候选边的边缘支撑前缀和：边上有多少比例的像素真正踩在边缘上
    vpref: dict[float, np.ndarray] = {}
    for x in xs:
        xi: int = int(round(x))
        band: np.ndarray = (edges[:, max(0, xi - 2):min(w, xi + 3)]
                            .max(axis=1) > 0).astype(np.int32)
        vpref[x] = np.concatenate([[0], np.cumsum(band)])
    hpref: dict[float, np.ndarray] = {}
    for y in ys:
        yi: int = int(round(y))
        band = (edges[max(0, yi - 2):min(h, yi + 3), :]
                .max(axis=0) > 0).astype(np.int32)
        hpref[y] = np.concatenate([[0], np.cumsum(band)])
    fill_int: np.ndarray = cv2.integral((fill > 0).astype(np.uint8))
    best: Optional[list[float]] = None
    best_area: float = 0.0
    for i, xL in enumerate(xs):
        for xR in xs[i + 1:]:
            if xR - xL < 0.35 * bw:
                continue
            for j, yT in enumerate(ys):
                for yB in ys[j + 1:]:
                    if yB - yT < 0.35 * bh:
                        continue
                    area: float = (xR - xL) * (yB - yT)
                    if area <= best_area or area < 0.5 * shape_area:
                        continue
                    ix0, ix1 = int(round(xL)), int(round(xR))
                    iy0, iy1 = int(round(yT)), int(round(yB))
                    if ix0 < 0 or iy0 < 0 or ix1 >= w or iy1 >= h:
                        continue
                    total: int = (ix1 - ix0) * (iy1 - iy0)
                    if total <= 0:
                        continue
                    inside: float = float(
                        fill_int[iy1, ix1] - fill_int[iy0, ix1]
                        - fill_int[iy1, ix0] + fill_int[iy0, ix0])
                    if inside < 0.85 * total:
                        continue  # 矩形伸出了色块：把棚顶/栏杆圈进来了
                    cover: list[float] = [
                        float(vpref[xL][iy1] - vpref[xL][iy0])
                        / (iy1 - iy0 + 1e-9),
                        float(vpref[xR][iy1] - vpref[xR][iy0])
                        / (iy1 - iy0 + 1e-9),
                        float(hpref[yT][ix1] - hpref[yT][ix0])
                        / (ix1 - ix0 + 1e-9),
                        float(hpref[yB][ix1] - hpref[yB][ix0])
                        / (ix1 - ix0 + 1e-9),
                    ]
                    if min(cover) < 0.25:
                        continue
                    best = [xL, yT, xR, yB]
                    best_area = area
    if best is None:
        return None
    xL, yT, xR, yB = best
    return np.array([[xL, yT], [xR, yT], [xR, yB], [xL, yB]], np.float32)


def _panel_detail_shapes(small: np.ndarray, lab: np.ndarray,
                         panels: list[np.ndarray],
                         occupied: list[np.ndarray],
                         min_ratio: float) -> list[np.ndarray]:
    """恢复面板上的高亮印刷区（标志、文字），一组碎片算一个整体标志区域。

    白色回收标志和下面一行文字在深色桶门上各自面积都不大，同色路线会按
    颜色把它们拆成若干碎块、又因为每块都小于最小面积而丢掉。面板本身已经
    被识别出来时，问题就简单了：这块深色面板上「比面板亮一大截」的像素
    就是印刷区，连在一起的一组（标志 + 文字）本来就是一个标志区域。取这组
    像素的最小外接矩形报成长方形——标志的外框；圆形/椭圆这类本身就认得出
    的细节仍按原轮廓报，不强行拉成矩形。"""
    area_img: float = float(small.shape[0] * small.shape[1])
    min_area: float = area_img * min_ratio
    L: np.ndarray = lab[:, :, 0]
    occupied_masks: list[np.ndarray] = []
    for other in occupied:
        m: np.ndarray = np.zeros(small.shape[:2], np.uint8)
        cv2.drawContours(m, [other.reshape(-1, 1, 2).astype(np.int32)],
                         -1, 255, -1)
        occupied_masks.append(m)
    out: list[np.ndarray] = []
    for panel in panels:
        ppts: np.ndarray = panel.reshape(-1, 1, 2).astype(np.int32)
        x, y, bw, bh = cv2.boundingRect(ppts)
        panel_mask: np.ndarray = np.zeros(small.shape[:2], np.uint8)
        cv2.drawContours(panel_mask, [ppts], -1, 255, -1)
        inset: int = max(2, int(round(0.025 * min(bw, bh))))
        panel_mask = cv2.erode(
            panel_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                      (2 * inset + 1, 2 * inset + 1)))
        if not panel_mask.any():
            continue
        inside: np.ndarray = panel_mask > 0
        level: float = float(np.median(L[inside])) + 35.0
        detail: np.ndarray = ((L > level) & inside).astype(np.uint8) * 255
        detail = cv2.morphologyEx(
            detail, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        num, labels, stats, _ = cv2.connectedComponentsWithStats(
            detail, connectivity=8)
        for i in range(1, num):
            area: float = float(stats[i, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            comp: np.ndarray = (labels == i).astype(np.uint8) * 255
            if any(float(((comp > 0) & (m > 0)).sum()) >= 0.5 * area
                   for m in occupied_masks):
                continue  # 已经被别的识别结果圈住（右侧白标牌），不重复报
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            contour: np.ndarray = _smooth_contour(
                max(contours, key=cv2.contourArea), sigma_frac=0.02)
            group: str = analyze_shape(contour, None, photo=True)["group"]
            if group == "未知":
                # 标志由图形和文字拼成，逐点轮廓认不出类别，按最小外接矩形
                # 报整块标志区域；矩形填充率太低说明只是几笔散线，别硬套
                ys, xs = np.nonzero(comp)
                rect = cv2.minAreaRect(
                    np.column_stack([xs, ys]).astype(np.float32))
                (_, (rw, rh), _) = rect
                if (rw * rh > 0 and area / (rw * rh) >= 0.60
                        and max(rw, rh) / (min(rw, rh) + 1e-9) < 3.0):
                    contour = cv2.boxPoints(rect).astype(np.float32)
            out.append(contour)
    return out


def _same_color_small_shapes(small: np.ndarray, lab: np.ndarray,
                             grad: np.ndarray, shapes: list[np.ndarray],
                             min_ratio: float) -> list[np.ndarray]:
    """同色小图形补全：同一种颜色、同一类别的图形重复出现成一批时，该颜色的
    更小色块也算图形。

    17.jpg 是一整面红色卡片，大卡片已经被正常识别，小卡片低于照片路线 0.8%
    的面积下限，被当成背景碎片丢掉。直接全局降门槛会把 2.jpg 的幕墙、5.jpg
    灯管里的格栅碎片也收进来；这里的依据是「同色同类的图形已经重复出现至少
    5 个」——既然这个颜色确实是一批独立图形，该颜色的更小成员就按图形补全，
    单次出现的颜色（窗格、反光、背景文字）仍维持原门槛。补出来的色块要通过
    与同色路线同样的实心度、彩度边界、反光/发光检查，并排除已经被现有结果
    圈住的块；类别还必须与已识别的那批图形一致。"""
    if len(shapes) < 5:
        return []
    area_img: float = float(small.shape[0] * small.shape[1])
    min_area: float = area_img * min_ratio
    analyses = [analyze_shape(s, None, photo=True) for s in shapes]
    fills: list[np.ndarray] = []
    fill_areas: list[float] = []
    colors: list[Optional[np.ndarray]] = []
    for s, res in zip(shapes, analyses):
        m: np.ndarray = np.zeros(small.shape[:2], np.uint8)
        cv2.fillPoly(m, [s.reshape(-1, 1, 2).astype(np.int32)], 255)
        fills.append(m)
        fa: float = float((m > 0).sum())
        fill_areas.append(fa)
        if res["group"] == "未知" or fa <= 0:
            colors.append(None)
        else:
            colors.append(np.median(lab[m > 0], axis=0))
    # 找出「同色同类且至少 5 个」的颜色种子；相近颜色只留一个种子
    seeds: list[dict] = []
    for i, res in enumerate(analyses):
        col = colors[i]
        if col is None:
            continue
        same: list[int] = [
            j for j, other in enumerate(colors)
            if other is not None and analyses[j]["group"] == res["group"]
            and float(np.linalg.norm(col - other)) <= 25.0]
        if len(same) < 5:
            continue
        if any(float(np.linalg.norm(col - s["color"])) <= 15.0 for s in seeds):
            continue
        seeds.append(dict(color=col, groups={analyses[j]["group"]
                                             for j in same}))
    if not seeds:
        return []
    grad_c: np.ndarray = _color_grad(lab)

    def overlaps(comp: np.ndarray, ca: float, other_fills: list[np.ndarray],
                 other_areas: list[float]) -> bool:
        """补出来的块是否已经被已有/已补的结果圈住，或是同一个对象。"""
        for fm, fa in zip(other_fills, other_areas):
            inter: float = float(((comp > 0) & (fm > 0)).sum())
            if inter >= 0.80 * ca or inter / (ca + fa - inter + 1e-9) >= 0.45:
                return True
        return False

    new: list[np.ndarray] = []
    new_fills: list[np.ndarray] = []
    new_areas: list[float] = []
    for seed in seeds:
        dist: np.ndarray = np.linalg.norm(
            lab - seed["color"].astype(np.float32), axis=2)
        mask: np.ndarray = (dist < 25.0).astype(np.uint8) * 255
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        num, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=8)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                continue
            comp: np.ndarray = _fill_mask_holes(
                (labels == i).astype(np.uint8) * 255)
            ca: float = float((comp > 0).sum())
            if ca < min_area:
                continue
            if overlaps(comp, ca, fills, fill_areas):
                continue
            if _is_color_glow(small, grad_c, comp) \
                    or _is_surface_glare(comp, lab, grad):
                continue
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            contour: np.ndarray = _smooth_contour(
                max(contours, key=cv2.contourArea), sigma_frac=0.02)
            pts: np.ndarray = contour.reshape(-1, 1, 2).astype(np.int32)
            band: np.ndarray = np.zeros_like(comp)
            cv2.polylines(band, [pts], True, 255, 3)
            if float(grad_c[band > 0].mean()) < 30.0:
                continue
            hull_area: float = abs(cv2.contourArea(cv2.convexHull(pts)))
            if abs(cv2.contourArea(pts)) / (hull_area + 1e-9) < 0.55:
                continue
            x, y, bw, bh = cv2.boundingRect(pts)
            if x <= 2 or y <= 2 or x + bw >= small.shape[1] - 2 \
                    or y + bh >= small.shape[0] - 2:
                continue
            solidity: float = abs(cv2.contourArea(pts)) / (hull_area + 1e-9)
            rect = cv2.minAreaRect(contour.reshape(-1, 2).astype(np.float32))
            (_, (rw, rh), _) = rect
            rect_area = float(rw * rh)
            aspect: float = max(rw, rh) / (min(rw, rh) + 1e-9)
            rectangular: bool = (rect_area > 0 and ca / rect_area >= 0.75
                                 and solidity >= 0.85)
            res = analyze_shape(contour, None, photo=True)
            if (res["name"] in ("长方形", "正方形") and rectangular) \
                    or (res["group"] == "未知" and rectangular
                        and aspect >= 1.5):
                # 小卡片的圆角会让轮廓残差在放大后略超照片模式阈值（21" 卡
                # 放大后就会从长方形掉成未知），近似矩形且填得满时统一按最小
                # 外接矩形报，轮廓也更干净
                contour = cv2.boxPoints(rect).astype(np.float32)
                res = analyze_shape(contour, None, photo=True)
            if res["group"] == "未知" or res["group"] not in seed["groups"]:
                continue
            if overlaps(comp, ca, new_fills, new_areas):
                continue
            new.append(contour)
            new_fills.append(comp)
            new_areas.append(ca)
    return new


def _solid_blob_shapes(gray: np.ndarray, min_ratio: float
                       ) -> list[np.ndarray]:
    """白底上的实心深色图形（涂黑、印刷剪影）直接按连通域取外轮廓。

    这类图两条现有管线都看不见：笔迹管线专门把成片的深色当桌面阴影剔掉，照片
    管线找的是「比背景亮或更鲜艳」的像素，而实心图形又暗又不鲜艳。所以单独判
    一次：背景明显亮、前景成片暗的极值双峰图，就逐个取深色连通域的外轮廓。

    只收「实心」的块：外轮廓围出的面积里九成以上都是深色像素才算，空心描边的
    图形（连线图、手绘圆）体积占比很低，仍归笔迹管线量中线。"""
    bright: float = float((gray > 200).mean())
    dark: float = float((gray < 80).mean())
    if bright < 0.5 or not 0.005 < dark < 0.35:
        return []
    mask: np.ndarray = (gray < 110).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    area_img: float = float(gray.size)
    shapes: list[np.ndarray] = []
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < area_img * max(0.001, min_ratio):
            continue
        comp: np.ndarray = (labels == i).astype(np.uint8) * 255
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour: np.ndarray = max(contours, key=cv2.contourArea)
        enclosed: float = abs(cv2.contourArea(contour)) + 1e-9
        if stats[i, cv2.CC_STAT_AREA] < 0.90 * enclosed:
            continue  # 空心的描边环，交给笔迹管线
        shapes.append(_smooth_contour(contour))
    return shapes


def _drop_fake_photo_shapes(small: np.ndarray, grad: np.ndarray,
                            shapes: list[np.ndarray],
                            check_light: bool = False) -> list[np.ndarray]:
    """照片模式出口处统一剔除两类「像图形、其实是背景」的轮廓。

    一是贴着画面边缘、轮廓又凹成几瓣的区域：栏杆、窗棂、台阶缝这些背景碎片
    会被边缘回退圈成一整块（12.jpg 垃圾桶旁边的栏杆、13.jpg 整段楼梯），它
    既不是物体也不是图形。二是回退路线上漏进来的发光体：前景分割那条路有
    过曝检查，两条回退路线没有，绿灯的光斑会从那里漏进来（10.jpg 的绿灯）。"""
    h, w = small.shape[:2]
    margin: float = 0.015 * min(h, w)
    kept: list[np.ndarray] = []
    for contour in shapes:
        pts: np.ndarray = contour.astype(np.int32).reshape(-1, 1, 2)
        x, y, bw, bh = cv2.boundingRect(pts)
        near_border: bool = (x < margin or y < margin
                             or x + bw > w - margin or y + bh > h - margin)
        area: float = abs(cv2.contourArea(pts))
        solidity: float = area / (
            abs(cv2.contourArea(cv2.convexHull(pts))) + 1e-9)
        if near_border and solidity < 0.90:
            continue
        if check_light:
            mask: np.ndarray = np.zeros((h, w), np.uint8)
            cv2.drawContours(mask, [pts], -1, 255, -1)
            if _is_light_source(small, grad, mask):
                continue
        kept.append(contour)
    return kept


def _is_light_source(img: np.ndarray, grad: np.ndarray,
                     mask: np.ndarray) -> bool:
    """这块区域是不是一盏亮着的灯，而不是被照亮的物体。

    只看过曝分不清灯和白纸、白面板——三者都是三通道顶到 255。灯的特点一是
    亮得发色（绿灯光心以外是一大片高饱和的绿），二是光斑内部平滑、几乎没有
    纹理；白纸上的印刷图案、警示贴上的字都会在内部留下强梯度。"""
    body: np.ndarray = mask > 0
    if body.sum() < 50:
        return False
    px: np.ndarray = img[body].astype(np.int16)
    high: np.ndarray = px.max(axis=1)
    low: np.ndarray = px.min(axis=1)
    colored: float = float(((high >= 240) & (high - low >= 40)).mean())
    if colored < 0.08:
        return False
    core: np.ndarray = cv2.erode(
        (mask > 0).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    return bool(core.any()) and float(grad[core].mean()) < 20.0


def _round_top_circle(shape: np.ndarray, area_img: float
                      ) -> Optional[np.ndarray]:
    """纹理状未知物体的顶面若是可靠圆弧，返回它的圆形顶面。

    密集边线路线会把树桩这类上下同材质、表面纹理多的物体圈成整块轮廓；
    顶面本身常是圆的，但侧面连在一起，整体既不像圆也不像任何多边形（12.jpg
    的树桩）。取轮廓上半段做最小二乘圆拟合：树桩顶面的上沿是真实圆弧，拟合
    误差只有 0.026；再要求圆的顶部/左右边与轮廓外接框对齐、圆面积与轮廓面积
    相称，才用圆替换整块未知轮廓。只由密集边线兜底调用，不碰阈值/彩度路线
    得到的物体。"""
    pts: np.ndarray = shape.reshape(-1, 2).astype(np.float64)
    x, y, bw, bh = cv2.boundingRect(shape.reshape(-1, 1, 2).astype(np.int32))
    area: float = abs(cv2.contourArea(shape.reshape(-1, 1, 2).astype(np.int32)))
    if area < 0.05 * area_img or bw <= 0 or bh <= 0:
        return None
    upper: np.ndarray = pts[pts[:, 1] <= y + 0.5 * bh]
    if len(upper) < 20:
        return None
    X, Y = upper[:, 0], upper[:, 1]
    mat: np.ndarray = np.stack([2 * X, 2 * Y, np.ones(len(X))], axis=1)
    sol, *_ = np.linalg.lstsq(mat, X * X + Y * Y, rcond=None)
    cx, cy = float(sol[0]), float(sol[1])
    radius: float = math.sqrt(max(float(sol[2]) + cx * cx + cy * cy, 1e-9))
    err: float = float(
        np.abs(np.hypot(X - cx, Y - cy) - radius).mean() / radius)
    if err > 0.035:
        return None
    ratio: float = math.pi * radius * radius / (area + 1e-9)
    if not 0.6 <= ratio <= 1.2:
        return None
    # 圆应当正好落在轮廓的顶部、左右两边；偏出去说明只是某段纹理碰巧成弧
    if abs((cy - radius) - y) > 0.12 * bh:
        return None
    if abs((cx - radius) - x) > 0.12 * bw \
            or abs((cx + radius) - (x + bw)) > 0.12 * bw:
        return None
    if cy + radius > y + bh + 0.05 * bh:
        return None
    angle: np.ndarray = np.linspace(0.0, 2.0 * math.pi, 180,
                                    endpoint=False)
    return np.stack([cx + radius * np.cos(angle),
                     cy + radius * np.sin(angle)], axis=1).astype(np.float32)


def _refine_dense_shapes(shapes: list[np.ndarray],
                         area_img: float) -> list[np.ndarray]:
    """整理密集边线回退结果：树桩这类恢复圆顶，格栅/网格纸这类拟合矩形。

    密集边线路线只给了「高频区域」的外轮廓，像网格纸压缩后边缘会有小毛边，
    多边形拟合多出一个顶点就掉成未知；实心度和最小外接矩形填充率都够高时按
    矩形测量。圆顶（12.jpg 树桩）先走圆拟合，避免把圆顶硬套成矩形。"""
    refined: list[np.ndarray] = []
    for s in shapes:
        if analyze_shape(s, None, photo=True)["group"] == "未知":
            circle = _round_top_circle(s, area_img)
            if circle is not None:
                refined.append(circle)
                continue
            pts: np.ndarray = s.reshape(-1, 1, 2).astype(np.int32)
            area: float = abs(cv2.contourArea(pts))
            hull: float = abs(cv2.contourArea(cv2.convexHull(pts)))
            rect = cv2.minAreaRect(s.reshape(-1, 2).astype(np.float32))
            (_, (rw, rh), _) = rect
            rect_area: float = float(rw * rh)
            if hull > 0 and rect_area > 0 \
                    and area / (hull + 1e-9) >= 0.95 \
                    and area / rect_area >= 0.85:
                refined.append(cv2.boxPoints(rect).astype(np.float32))
                continue
        refined.append(s)
    return refined


def find_photo_shapes(img: np.ndarray, min_area_ratio: float = 0.006
                      ) -> list[np.ndarray]:
    """照片模式：把实物从桌面/墙面上分出来，取轮廓交给 analyze_shape。

    实物照片和手绘笔迹是两类问题：笔迹要细化成骨架再按交叉点拆笔画，而
    照片里物体是一整块比背景更亮/更鲜艳的区域，直接做前景分割即可。"""
    cv2.setRNGSeed(0)  # GrabCut 内部用 k-means，固定种子让结果可复现
    h, w = img.shape[:2]
    scale: float = min(1.0, 640.0 / max(h, w))
    small: np.ndarray = (cv2.resize(img, None, fx=scale, fy=scale,
                                    interpolation=cv2.INTER_AREA)
                         if scale < 1.0 else img.copy())
    mask, lab = _photo_foreground(small)
    mask = _split_touching_objects(mask, lab)
    L: np.ndarray = lab[:, :, 0]
    grad: np.ndarray = cv2.magnitude(
        cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3))
    min_ratio: float = max(0.008, min_area_ratio)
    shapes: list[np.ndarray] = _mask_component_shapes(small, mask, lab, grad,
                                                      min_ratio)
    if _surface_dominates(lab, shapes):
        # 整片浅色背景被当成一个物体切出来、贴在它上面的东西反而没了时，改用
        # 「比背景鲜艳得多」的色块再找一遍（浅色台阶上的黄色警示贴）
        extra: list[np.ndarray] = _mask_component_shapes(
            small, _saturated_color_mask(lab), lab, grad, min_ratio)
        if extra:
            shapes = drop_duplicate_loops(shapes + extra, iou=0.6)
    shapes = _drop_fake_photo_shapes(small, grad, shapes)
    if not shapes:
        # 白底实心深色图形（涂黑的三角形、圆）：前景掩码什么都分不出来。这种
        # 图是干净的图样，没有照片噪点要压，用调用方给的最小面积而不是照片下限
        shapes = _drop_fake_photo_shapes(small, grad, _solid_blob_shapes(
            cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), min_area_ratio),
            check_light=True)
    if not shapes:
        # 亮度和彩度都分不开（白面板贴白墙、透明玻璃球）时，改用边缘围出的区域
        edge_shapes: list[np.ndarray] = _drop_fake_photo_shapes(
            small, grad, _edge_closed_shapes(small, grad, min_ratio),
            check_light=True)
        area_img: float = float(small.shape[0] * small.shape[1])
        weak_edge: bool = bool(edge_shapes) and all(
            analyze_shape(s, None, photo=True)["group"] == "未知"
            and abs(cv2.contourArea(s.reshape(-1, 1, 2).astype(np.int32)))
            < 0.05 * area_img for s in edge_shapes)
        if edge_shapes and not weak_edge:
            shapes = edge_shapes
        else:
            # 连闭合边都没有、只有密集细线（百叶风口、格栅、网格纸）时，按
            # 高频区取外框。边缘闭路只找到一小块未知碎片时也试一次，选更大者。
            dense: list[np.ndarray] = _refine_dense_shapes(
                _drop_fake_photo_shapes(
                    small, grad, _dense_edge_shapes(small, grad),
                    check_light=True),
                area_img)
            if dense and edge_shapes:
                edge_max: float = max(
                    abs(cv2.contourArea(s.reshape(-1, 1, 2).astype(np.int32)))
                    for s in edge_shapes)
                dense_max: float = max(
                    abs(cv2.contourArea(s.reshape(-1, 1, 2).astype(np.int32)))
                    for s in dense)
                shapes = dense if dense_max > edge_max else edge_shapes
            else:
                shapes = dense or edge_shapes
    # 同色区域是独立于亮度的另一条线索：阈值分割把「颜色和背景一样亮」的
    # 图形（托盘里的黄圆盖、黑眼眶里的白眼球）连成别的物体的外轮廓，同色
    # 路线按颜色把它们单独圈出来。放在全部回退路线之后，只补充上面所有
    # 路线都没找到的图形：它的轮廓按颜色核心圈定，阴影里的边缘像素进不了
    # 色块，轮廓缩在物理边界内侧、顶点圆角跟着缩水（同一个八边形会被它描
    # 圆），所以与已有识别大面积重叠或整个落在其中的色块都不补报，一个
    # 物体也不被拆成两半
    color_shapes: list[np.ndarray] = _color_region_shapes(small, lab, grad,
                                                          min_ratio)
    color_shapes, replaced_parents = _drop_attached_regions(
        color_shapes, shapes, small.shape[:2])
    if replaced_parents:
        shapes = [s for i, s in enumerate(shapes)
                  if i not in replaced_parents]
    color_shapes = _drop_fake_photo_shapes(small, grad, color_shapes)
    # 大块又认不出类别的色块里，若藏着一块边缘笔直的矩形面板（12.jpg 垃圾桶
    # 的双门面板），用面板外框替换这块乱七八糟的轮廓；再把面板上亮于底色的
    # 印刷标志恢复出来（左侧回收标志和文字算一个整体标志区域）。
    panels: list[np.ndarray] = []
    rest_colors: list[np.ndarray] = []
    for cs in color_shapes:
        area_img: float = float(small.shape[0] * small.shape[1])
        if (abs(cv2.contourArea(cs.reshape(-1, 1, 2).astype(np.int32)))
                >= 0.08 * area_img
                and analyze_shape(cs, None, photo=True)["group"] == "未知"):
            rect = _panel_rectangle(small, cs)
            if rect is not None:
                panels.append(rect)
                continue
        rest_colors.append(cs)
    panels = _drop_fake_photo_shapes(small, grad, panels)
    details: list[np.ndarray] = []
    if panels:
        details = _panel_detail_shapes(small, lab, panels,
                                       shapes + rest_colors, min_ratio)
        details = _drop_fake_photo_shapes(small, grad, details)
    shapes += rest_colors + panels + details
    # 同色图形成批重复出现时，补齐低于常规面积下限的同色小图形（17.jpg 的红卡）
    shapes += _same_color_small_shapes(small, lab, grad, shapes,
                                       0.25 * min_ratio)
    shapes = [s / scale for s in shapes]  # 还原到原图坐标，尺寸才有意义
    shapes.sort(key=lambda p: -abs(cv2.contourArea(
        p.reshape(-1, 1, 2).astype(np.int32))))
    return shapes


def find_glass_circle(img: np.ndarray,
                      min_area_ratio: float = 0.02) -> list[np.ndarray]:
    """透明球体兜底：常规分割全空时，用 Hough 圆找一圈大的折射边缘。

    透明玻璃球和背景亮度、颜色几乎一样，阈值、彩度、边缘围区域都分不出实体；
    但球的折射外沿仍是一圈梯度，Hough 圆能找出来。只在照片路线没有其它候选
    且笔迹路线也没认出图形时调用；再用「圆周上至少三分之一有边缘」和面积
    下限确认不是背景里随便找的一个圆。"""
    h, w = img.shape[:2]
    if min(h, w) < 100:
        return []
    scale: float = min(1.0, 640.0 / max(h, w))
    small: np.ndarray = (cv2.resize(img, None, fx=scale, fy=scale,
                                    interpolation=cv2.INTER_AREA)
                         if scale < 1.0 else img.copy())
    gray: np.ndarray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur: np.ndarray = cv2.GaussianBlur(gray, (9, 9), 2)
    min_dim: float = float(min(small.shape[:2]))
    circles = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=max(20, int(0.15 * min_dim)),
        param1=80, param2=40,
        minRadius=max(8, int(0.06 * min_dim)),
        maxRadius=max(9, int(0.48 * min_dim)))
    if circles is None:
        return []
    edges: np.ndarray = cv2.Canny(blur, 50, 150)
    dist: np.ndarray = cv2.distanceTransform(
        (edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    area_img: float = float(small.shape[0] * small.shape[1])
    angles: np.ndarray = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
    candidates: list[tuple[float, float, float, float]] = []
    for x, y, r in circles[0]:
        area: float = math.pi * r * r
        if area < area_img * max(0.02, min_area_ratio):
            continue
        xs: np.ndarray = np.round(x + r * np.cos(angles)).astype(int)
        ys: np.ndarray = np.round(y + r * np.sin(angles)).astype(int)
        inside: np.ndarray = ((xs >= 0) & (xs < small.shape[1])
                              & (ys >= 0) & (ys < small.shape[0]))
        if float(inside.mean()) < 0.6:
            continue
        support: float = float(
            (dist[ys[inside], xs[inside]] <= 2.0).mean())
        if support < 0.075:
            continue
        candidates.append((float(x), float(y), float(r), support))
    strong: list[tuple[float, float, float, float]] = [
        c for c in candidates if c[3] >= 0.32]
    if not strong:
        return []
    # 相邻/重叠的另一个浅色椭圆可能很淡（压缩后 16.jpg 第二个白椭圆的圆周
    # 边缘支持率只有 0.083），但 Hough 仍给出了半径相近、圆心相邻的候选。
    # 只在这种候选紧挨着已确认的强圆时补上；孤立的弱圆不要。
    strong_support: float = max(c[3] for c in strong)
    chosen: list[tuple[float, float, float]] = []
    for x, y, r, support in candidates:
        if support < 0.32:
            if support < max(0.075, 0.15 * strong_support):
                continue
            if not any(
                    float(np.hypot(x - sx, y - sy)) <= (r + sr) * 1.05
                    and 0.6 <= r / (sr + 1e-9) <= 1.6
                    for sx, sy, sr, _ in strong):
                continue
        chosen.append((x, y, r))
    chosen = sorted(
        chosen, key=lambda c: c[2] * c[2], reverse=True)[:4]
    out: list[np.ndarray] = []
    angle: np.ndarray = np.linspace(0.0, 2.0 * math.pi, 180,
                                    endpoint=False)
    for cx, cy, radius in chosen:
        pts: np.ndarray = np.stack([cx + radius * np.cos(angle),
                                    cy + radius * np.sin(angle)], axis=1) / scale
        out.append(pts.astype(np.float32))
    return out


def _named(results: list[dict]) -> list[dict]:
    """只挑出真正认出了形状名的结果（不含「未知」）。

    「未知」在 auto 模式里用来判断哪条识别路线走通了：全是未知说明这条路
    没认出任何图形，不能算作「有结果」。"""
    return [res for res in results if res["name"] != "未知"]


def print_report(results: list[dict], scale: Optional[float]) -> None:
    print("--- 识别结果 ---")
    if scale:
        print(f"比例尺：1 cm = {scale:.1f} px")
    else:
        print("比例尺：未标定（尺寸以像素为单位）")
    for i, res in enumerate(results):
        print(f"{i + 1}. {res['name']}")
        for line in res["lines"]:
            print(f"     {line}")
    counts: dict[str, int] = {}
    for res in results:
        counts[res["name"]] = counts.get(res["name"], 0) + 1
    print("--- 统计 ---")
    for k, v in counts.items():
        print(f"{k}: {v} 个")
    print(f"总计: {len(results)} 个")
    print("--------------")


def detect_shapes(image_path: str, min_area_ratio: float = 0.001,
                  save: bool = False, show: bool = True,
                  px_per_cm: Optional[float] = None,
                  mode: str = "auto") -> list[dict]:
    # 1. 读取图像
    img = cv2.imread(image_path)
    if img is None:
        print(f"错误：无法读取图像文件 '{image_path}'")
        return []
    font: ImageFont = get_chinese_font(size=22)
    small_font: ImageFont = get_chinese_font(size=18)

    # 2. 比例尺：命令行指定，或在窗口中点选相距 1cm 的两点
    scale: Optional[float] = px_per_cm
    if scale is None and show:
        scale = calibrate_scale_interactive(img, font)
    elif scale is None:
        print("提示：未指定 --px-per-cm 且未显示窗口，尺寸将以像素为单位输出。")

    # 3. 拆分笔画，得到每个图形自己的闭合轮廓，再逐个识别
    #    认不出来的图形也保留，标成「未知」（灰色），面积、周长照样给
    #    手绘笔迹和实物照片是两类问题：笔迹细、要拆笔画；照片里物体是一大块
    #    色块。auto 用「照片模式能不能找到占画面 6% 以上的物体」来区分；照片里
    #    一堆小物件（贴纸墙、货架）单个都不到 6%，但笔迹那边一个都拆不出来，
    #    这种情况也归照片
    h, w = img.shape[:2]
    img_area: float = float(h * w)
    stroke_results: list[dict] = []
    if mode in ("auto", "stroke"):
        loops = find_shape_loops(img, min_area_ratio=min_area_ratio)
        stroke_results = [analyze_shape(pts, scale) for pts in loops]
    photo_results: list[dict] = []
    photo_is_photo: bool = False
    if mode in ("auto", "photo"):
        photo_loops = find_photo_shapes(img, min_area_ratio=min_area_ratio)
        if not photo_loops and not _named(stroke_results):
            photo_loops = find_glass_circle(img, min_area_ratio)
        photo_results = [analyze_shape(pts, scale, photo=True)
                         for pts in photo_loops]
        photo_is_photo = any(
            abs(cv2.contourArea(pts.reshape(-1, 1, 2).astype(np.int32)))
            > img_area * 0.06 for pts in photo_loops)
    # 选模式只看真正认出来的图形个数：全是「未知」的一边说明这条路没走通。
    # 笔迹路线在照片上也会沿窗框、砖缝凑出一堆「闭合」的小多边形（2.jpg 的
    # 玻璃幕墙一次凑出十二个三角形/梯形），所以照片路线一个都没认出来、笔迹
    # 路线又全是碎块（没有一个占到画面 2%）时，宁可什么都不报也不报这些
    stroke_strong: bool = any(
        abs(cv2.contourArea(res["contour"].reshape(-1, 1, 2).astype(np.int32)))
        > img_area * 0.02 for res in _named(stroke_results))
    if mode == "photo" or (mode == "auto"
                           and (photo_is_photo or not _named(stroke_results)
                                or (not stroke_strong
                                    and not _named(photo_results))
                                or len(_named(photo_results))
                                >= 2 * len(_named(stroke_results)))):
        results = photo_results
    else:
        results = stroke_results

    # 4. 控制台输出详情
    print_report(results, scale)

    # 5. 生成标注图（左侧标注 + 右侧尺寸面板）
    output_img: np.ndarray = build_result_canvas(img, results, font, small_font, scale)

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
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="几何图形识别（支持相互重叠的图形）")
    parser.add_argument("image", nargs="?", default="test.png", help="输入图像路径")
    parser.add_argument("--save", action="store_true", help="保存结果图像")
    parser.add_argument("--min-area-ratio", type=float, default=0.001,
                        help="最小面积占图像面积比例（默认 0.001）")
    parser.add_argument("--px-per-cm", type=float, default=None,
                        help="每厘米对应的像素数（给定后跳过鼠标点选比例尺）")
    parser.add_argument("--no-show", action="store_true", help="不显示窗口")
    parser.add_argument("--mode", choices=("auto", "stroke", "photo"),
                        default="auto",
                        help="识别模式：stroke 手绘笔迹（默认优先）、"
                             "photo 实物照片、auto 先笔迹后照片")
    args: argparse.Namespace = parser.parse_args()
    detect_shapes(
        args.image,
        min_area_ratio=args.min_area_ratio,
        save=args.save,
        show=not args.no_show,
        px_per_cm=args.px_per_cm,
        mode=args.mode,
    )
