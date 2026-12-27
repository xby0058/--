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

def auto_canny(image, sigma=0.33):
    """基于图像中值的自适应 Canny 阈值，避免硬编码上下限。"""
    v = np.median(image)
    if v < 1:
        v = 50  # 全黑图兜底
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    if upper - lower < 30:
        upper: int = min(255, lower + 50)
    return cv2.Canny(image, lower, upper)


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


def detect_sector(contour: np.ndarray, peri: float) -> str:
    """扇形检测：找一个尖角（圆心）+ 两条等长半径 + 弧上点共圆。
    圆心角需在 30°~300° 之间。返回 '扇形' 或 None。"""
    if peri <= 0:
        return None
    approx: np.ndarray = cv2.approxPolyDP(contour, 0.006 * peri, True)
    approx = merge_close_vertices(approx, threshold=max(5.0, peri * 0.005))
    n: int = len(approx)
    # n>=5: 圆心 + 至少3个弧上点，避免三角形/四边形被误判为扇形
    if n < 5 or n > 16:
        return None
    pts: np.ndarray = approx.reshape(n, 2).astype(np.float32)

    for i in range(n):
        center: tuple[int, int] = pts[i]
        # 两条相邻半径边
        next_p: tuple[int, int] = pts[(i + 1) % n]
        prev_p: tuple[int, int] = pts[(i - 1) % n]
        r1: float = np.linalg.norm(next_p - center)
        r2: float = np.linalg.norm(prev_p - center)
        if r1 < 1 or r2 < 1:
            continue
        r: float = (r1 + r2) / 2.0
        # 半径近似等长
        if not (0.85 < r1 / r2 < 1.15):
            continue
        # 圆心角
        angle: float = angle_between(next_p - center, prev_p - center)
        if not (30 < angle < 300):
            continue
        # 其余顶点应在弧上（到 center 距离接近 r）
        arc_ok: bool = True
        for j in range(n):
            if j == i:
                continue
            d: float = np.linalg.norm(pts[j] - center)
            if not (0.90 * r < d < 1.10 * r):
                arc_ok = False
                break
        if arc_ok:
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


def classify_shape(contour: np.ndarray, hull: np.ndarray, approx: np.ndarray, area: float, peri: float) -> str:
    """根据顶点数与几何特征综合分类。
    contour: 原轮廓（用于扇形检测）；hull/approx: 凸包拟合结果。"""
    # 扇形是凹形，凸包会丢失弧线特征，必须先基于原轮廓检测
    sector = detect_sector(contour, peri)
    if sector:
        return sector

    vertices = len(approx)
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

def detect_shapes(image_path: str, min_area_ratio: float = 0.001, save: bool = False, show: bool = True) -> None:
    # 1. 读取图像
    img = cv2.imread(image_path)
    if img is None:
        print(f"错误：无法读取图像文件 '{image_path}'")
        return
    output_img = img.copy()
    h, w = img.shape[:2]
    img_area = h * w
    font = get_chinese_font(size=22)
    small_font = get_chinese_font(size=18)

    # 2. 自适应预处理：CLAHE 对比度增强 + 高斯模糊 + 自适应 Canny + 形态学闭运算
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = auto_canny(blurred)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)  # 连接断裂边缘

    # 3. 寻找轮廓
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    stats: dict[str, int] = {}
    min_area: float = img_area * min_area_ratio

    for contour in contours:
        area: float = cv2.contourArea(contour)
        if area < min_area:
            continue
        peri: float = cv2.arcLength(contour, True)
        # 过滤极端狭长的噪点（面积/周长² 过小）
        if peri > 0 and area / (peri * peri) < 1e-4:
            continue

        # 4. 取凸包，避免凹陷干扰顶点判断
        hull: np.ndarray = cv2.convexHull(contour)
        hull_peri: float = cv2.arcLength(hull, True)

        # 5. 自适应多边形拟合 + 去重顶点
        epsilon: float = 0.015 * hull_peri
        approx: np.ndarray = cv2.approxPolyDP(hull, epsilon, True)
        approx: np.ndarray = merge_close_vertices(
            approx, threshold=max(3.0, hull_peri * 0.005))
        if len(approx) < 3:
            continue

        # 6. 形状分类（contour 用于扇形检测，hull/approx 用于多边形分类）
        shape_name: str = classify_shape(
            contour, hull, approx, area, hull_peri)
        stats[shape_name] = stats.get(shape_name, 0) + 1

        # 7. 绘制轮廓与标签
        x, y, bw, bh = cv2.boundingRect(approx)
        color: tuple[int, int, int] = SHAPE_COLORS.get(shape_name, (0, 255, 0))
        cv2.drawContours(output_img, [approx], -1, color, 2)
        output_img = put_chinese_text(
            output_img, shape_name, (x, y - 26), font,
            color=color, bg_color=(255, 255, 255)
        )

    # 8. 叠加统计面板
    output_img: np.ndarray = draw_stats_panel(output_img, stats, small_font)

    # 9. 打印统计
    print("--- 识别统计结果 ---")
    total = 0
    for k, v in stats.items():
        print(f"{k}: {v} 个")
        total += v
    print(f"总计: {total} 个")
    print("--------------------")

    # 10. 保存 / 显示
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
    parser = argparse.ArgumentParser(description="几何形状识别")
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
