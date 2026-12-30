# 数学：拍照 / 手绘几何图形识别

这是一个**纯规则实现**的几何图形识别程序，不依赖深度学习模型：
输入一张手绘图形或实物照片，程序先找出闭合轮廓，再根据顶点数、边、角、圆度等几何量判断类别，最后输出标注图和面积、周长。

本文档有两个原理版本：

- **白话版**：尽量不用术语，讲清楚程序在做什么、为什么这样做。
- **技术版**：按模块和函数讲实现、参数和算法细节，方便维护和继续调优。

---

## 一、快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

依赖为 `opencv-contrib-python`、`numpy`、`pillow`。
`opencv-contrib-python` 不能换成 `opencv-python`：程序做骨架细化时用到了 `cv2.ximgproc.thinning`。
Ubuntu 系统 Python 若提示 `externally-managed-environment`，可改用虚拟环境，或：

```bash
pip install -r requirements.txt --break-system-packages
```

### 2. 目录与数据

| 路径 | 内容 |
|---|---|
| `test.py` | 识别核心 + 命令行入口 |
| `auto_eval.py` | 随机合成图自动评测 |
| `manual_score.py` | 人工逐张打分（GUI） |
| `requirements.txt` | 运行依赖 |
| `draw_simple/` | 手绘简单图，24 张 |
| `draw_difficult/` | 手绘难图（含重叠、非标准图形），24 张 |
| `picture_simple/` | 实物照片简单图，10 张 |
| `picture_difficult/` | 实物照片难图，21 张 |
| `autotest/` | `auto_eval.py` 生成的合成图和真值（已在 `.gitignore` 中） |
| `score1.txt` | 历史人工评分存档 |
| `score.log` | `manual_score.py` 打分时生成/覆盖的当前评分日志 |

图片文件号与中文路径：本机 Ubuntu 下可以正常使用；**Windows 下 `cv2.imread/imwrite` 遇中文路径可能静默失败**，这是 OpenCV 的行为，本项目没有额外处理，建议把图片放到英文路径，或自行封装读取/写入函数。

### 3. 最常用命令

```bash
# 默认 auto 模式自动判断手绘/照片
python3 test.py picture_simple/3.jpg --no-show

# 明确指定路线（人工评分按批次使用路线：draw_* 用 stroke，picture_* 用 photo）
python3 test.py draw_simple/1.jpg --mode stroke --no-show
python3 test.py picture_simple/6.jpg --mode photo --no-show --save

# 指定比例尺（px/cm）；不给则尺寸按像素输出
python3 test.py some.jpg --px-per-cm 12.5 --no-show

# 随机合成图评测
python3 auto_eval.py -n 20 -s 3 -j 8

# 复用已有合成图与真值，只重跑识别评分
python3 auto_eval.py --score-only -j 8

# 人工逐张打分（GUI）
python3 manual_score.py
python3 manual_score.py picture_difficult
```

`test.py` 参数：

| 参数 | 说明 |
|---|---|
| `image` | 输入图片路径，默认 `test.png` |
| `--mode {auto,stroke,photo}` | 识别路线，默认 `auto` |
| `--min-area-ratio` | 最小面积占画面比例，默认 `0.001`；照片路线内部还有 0.008 下限（见技术版） |
| `--px-per-cm` | 每厘米像素数；不提供则不显示窗口时尺寸按像素 |
| `--save` | 保存标注结果 `原文件名_result.jpg` |
| `--no-show` | 不弹出 OpenCV 窗口 |

不提供 `--px-per-cm` 且允许显示窗口时，程序会要求用鼠标依次点击相距 1cm 的两点来标定比例尺。

---

# 二、白话版：程序到底怎么工作

## 1. 一句话概括

程序先**把图里的东西变成一个个闭合圈**，再用尺子量这个圈的“身高、边长、圆不圆、直不直”，最后按规则报出“这是圆形/三角形/梯形……”以及它的面积、周长。

关键点：程序不是“看颜色猜形状”，颜色只用来把物体从照片背景里分出来；**判断是什么图形主要看几何量**。

## 2. 手绘图：先把交叉的线拆开

手绘图有一个最大麻烦：几个图形可能重叠，线会交叉在一起。程序的做法像顺着一根根线走：

1. **找出笔迹**  
   用局部纸面亮度作参照，而不是固定灰度阈值：把“比周围纸面暗一截”的像素当笔迹。淡淡的铅笔线只要和浓的部分连通也会保留；纸面阴影、擦痕因为一整片都不够浓，会被挡住。

2. **把粗线变细**  
   笔迹细化成单像素的“骨架”，就像把一条高速公路缩成中线。

3. **找交叉点和线链**  
   骨架里分叉的地方叫“节点”，两个节点之间的线叫“链”。程序会给每个节点、每条链编号。

4. **重点修补交叉处**  
   真实手绘的交叉区常常很乱：一个交叉被切成两三个小节点，节点之间还夹着几像素的骨架碎屑。程序会：
   - 合并相距很近的节点；
   - 合并“短链连着、整体又挤在一小块”的节点群；
   - 去掉太短的毛刺、重复描的线；
   - 在每个节点处看两条链的“来向和去向”是否接得上，接得上就配成同一笔画。

   这一步决定了重叠图形能不能正确拆开：如果圆和四边形在交点处的线被配错，就会得到一个“圆形和四边形拼在一起”的怪图形。

5. **串成闭合圈**  
   按配对关系把链串成环。走不出一圈的开口轨迹会被丢掉；一个环两次经过同一个节点或者在一点捏在一起，会在那里被切开，避免两个图形被当成一个大环。

6. **最后清理**  
   太小的碎片、自相交的乱环、太窄的细条会被过滤；同一个图形被重复描出的两个近似环只保留一个。

这样得到的每个环，才是后续要量、要判断的图形。

## 3. 照片：先从背景里找物体

照片和手绘完全不同：没有“笔迹”，要找的是物体本身。程序会先把照片缩到最长边 640 像素来算（快、抗噪），然后按“先常用、后兜底”的顺序找候选物体：

1. **前景分割（主路线）**  
   用画面最外圈估计背景的亮度、彩度范围，把“比背景亮”或“比背景鲜艳”的区域提取出来，填掉物体表面的洞，去掉反光、过曝的灯，再用 GrabCut 修整边缘。  
   多个物体粘在一起时，会按更亮/更鲜艳的“核心”把它们分开。

2. **颜色差不多、亮暗也差不多时怎么办？**  
   主路线找不到时，依次换方法：
   - 白底上的深色实心图形（涂黑的三角形、圆）；
   - 由强边缘围起来的区域（白面板贴在白墙上、透明玻璃球）；
   - 密集细线连成的区域（百叶风口、格栅、网格纸）；
   - **同色区域路线**：把画面按颜色聚成几类，同一种颜色的连通块就是候选；同色但被遮挡拆开的块可能重新合并。
   - 如果边缘路线只找到一小块未知碎片，但细线高频区域能找到更大的整块（比如网格纸），还会再比较一次，取更大的候选。

3. **照片里的特殊兜底**  
   - **透明玻璃球**：常规分割全空时，用 Hough 圆找一圈大的折射边缘；太淡的相邻圆只在与已确认圆紧挨、半径相近时补上。
   - **圆顶物体**（如树桩）：整块纹理区域的上沿如果是可靠圆弧，就恢复圆顶。
   - **近矩形纹理块**（如网格纸）：实心度和最小外接矩形填充率够高时按矩形测量。
   - **照片被斜着拍**：长方形会变成近大远小的梯形。程序把“两对对边都接近平行、四个角接近直角、对边明显不等长”的情况按长方形处理，并注明“拍摄角度造成近大远小”；真正的梯形和明显的平行四边形保留原判。
   - **大色块里藏着小图形**：同色路线可能圈出大物体里的一块印刷面。如果这个小块和父轮廓类别不同、又几乎覆盖父轮廓，或明显更圆更干净，会用它替换被反光/灯罩撑大的父轮廓（例如 20.jpg 的红色剪纸和顶灯被圈成一块，替换成干净的圆形）。
   - **面板和标志**：大块未知深色区域若有边缘笔直的矩形面板（垃圾桶门），会找最大面板；面板上比底色亮 35 以上的印刷区（标志和文字）会整组恢复。
   - **成批同色小图形**：同色同类的图形已经重复出现至少 5 个时（如一片红卡），该颜色更小的色块也按图形补全。

4. **照片分割后的“是否物体”检查**  
   轮廓边上的梯度要足够强，实心度不能太低；贴边且不圆的碎片要剔除；过曝发光的灯、台面反光、和背景材质一样的亮斑要剔除；面积小于画面 0.8% 的候选也不收（同色补全等特殊路线除外）。

## 4. 看到轮廓后，怎么判断是什么形状

程序会量：

- **有多少个顶点、几条边**；
- 每条边长多少、每个内角多少；
- 面积 / 凸包面积（实心度）、圆度；
- 轮廓和拟合出来的圆、椭圆、直线的误差；
- 边是否平行、角是否接近直角、对边是否相等。

按下面顺序判断：

1. **圆形 / 椭圆**：很圆、填充率很高，并且拟合圆/椭圆的误差小。长短轴接近 1 时是圆；明显拉长时是椭圆。照片里的球体受阴影影响会略扁，照片模式允许略大的拟合误差。
2. **扇形 / 半圆**：两条直边从同一个圆心出发，第三条边是弧；面积还要符合扇形公式。半圆是圆心角 180° 的扇形。
3. **明显凹陷**：既不是圆形也不是扇形，实心度很低的，标“未知”。
4. **三角形**：三个顶点；再按边长和内角细分为等边、等腰、直角、锐角、钝角等。
5. **四边形**：四个顶点；细分为正方形、长方形、菱形、平行四边形、直角梯形、等腰梯形、普通梯形、一般四边形。照片模式对透视更宽容。
6. **五到八边形**：按顶点数报五/六/七/八边形；照片里会用正多边形拟合校正圆角或阴影吃掉的顶点。
7. **认不出来**：统一报“未知”，灰色标注，但仍然给出实测面积和周长。这是“承认不知道”，不是“什么都不输出”。

## 5. 结果怎么展示

- 每条结果有：名称、分组、说明行、轮廓。
- 左侧原图上画彩色轮廓并写“序号. 名称”；右侧是尺寸说明面板。
- 颜色只用于界面上区分分组：三角形、四边形、圆形、椭圆、扇形、多边形、未知各有颜色。
- 未标定比例尺时尺寸单位是像素；标定后换算成 cm/cm²。
- 手动打分程序会隐藏尺寸参数，只显示图形名称，避免“参数对了但形状认错了”影响打分。

## 6. 自动模式怎么选路线

`auto` 模式先两边都试一遍：

- 手绘路线能认出的图形个数更多时，优先手绘；
- 照片路线找到占画面 6% 以上的大物体时，认为这是照片；
- 如果照片路线一个都没认出来、手绘路线也全是碎块，则不硬报。

这个自动判断是启发式的，不是百分之百可靠。**人工打分程序按批次固定路线**：`draw_*` 用 `stroke`，`picture_*` 用 `photo`，所以人工评分不受自动选错路线的影响。

## 7. 两个评测工具

- `auto_eval.py`：生成白底黑线的随机几何图形（可重叠），同时保存真值，再用程序识别、按 IoU 配对、比较名称/面积/周长，算出自动分数。
- `manual_score.py`：逐张显示识别结果，用键盘或鼠标打分，记录到 `score.log`。

## 8. 白话版“现在能做什么、容易错什么”

**能做：**

- 手绘的单个图形和多数两三个图形重叠；
- 照片里的高对比物体、平面图形、圆/矩形/多边形、带透视的长方形；
- 透明玻璃球、圆形顶面、成批同色小图形、面板上的标志等特殊情形；
- 认不出的图形标未知并给出实测尺寸。

**容易错：**

- 多根线密集交叉、重叠很厉害的手绘；
- 非标准图形（月牙、弓形等）没有对应名称，只能报未知；
- 透明、强反光、极低对比、严重遮挡和严重透视的照片；
- 图片被压得很小（如长宽缩成四分之一）后，极细的边界和小物体会变难。

程序是规则系统，不是万能模型；`score1.txt`、`score.log` 和人工评分才是最终质量依据。

---

# 三、技术版：模块、函数与算法

## 3.1 代码结构

### `test.py`

从文件头和各大分段标题看，结构如下：

1. **字体与文字绘制**
   - `get_chinese_font(size)`：按系统可用字体选择中文字体，回退到 OpenCV 自带字体。
   - `put_chinese_text(img, text, position, font, color, bg_color)`：PIL 画中文，再转回 OpenCV 图像。

2. **预处理工具**
   - `merge_close_vertices`、`binarize_strokes`、`skeletonize`。

3. **骨架图**
   - `_neighbors`、`crossing_number`、`_walk_chain`、`build_stroke_graph`；
   - `_merge_close_nodes`、`_merge_tiny_connector_nodes`、`attach_chain_ends`、`_tangent_away`；
   - `drop_duplicate_chains`、`drop_spur_chains`、`pair_chain_ends`、`trace_strokes`。

4. **几何计算**
   - `angle_between`、`side_lengths`、`interior_angles`、`find_corners`、`segment_bend`；
   - `triangle_traits`、`classify_quadrilateral`、`corner_interior_angle`、`detect_semicircle`、`detect_sector`；
   - `_window_bends`、`_min_window_bend`、`_circle_fit_error`、`_ellipse_fit_error`、`classify_round_shape`；
   - `fmt_len`、`fmt_area`、`fmt_len_list`；
   - `prune_collinear`、`extract_polygon`、`merge_short_edges`、`_polyline_distance`、`_fit_regular_polygon`、`_long_thin_rect`、`_smooth_perimeter`；
   - `analyze_shape`：把所有几何量变成类别和说明。

5. **可视化与交互**
   - `wrap_text`、`build_result_canvas`、`calibrate_scale_interactive`。

6. **主识别流程**
   - 笔迹：`find_shape_loops`、`split_at_junctions`、`split_at_pinches`、`drop_duplicate_loops`、`_cluster_ring_indices`、`_loop_iou`；
   - 照片：从前景到各种兜底、同色路线、面板、标志、小图形、透明圆、圆顶等，最终由 `find_photo_shapes` 汇总；
   - 输出：`print_report`、`detect_shapes`、`analyze_shape`。

### `auto_eval.py`

- 几何工具：`_poly_area`、`_poly_peri`、`_rotate`、`_regular`、`_ellipse_pts`、`_ellipse_peri`。
- 图形生成器：`_make_square/rect/rhombus/parallelogram/trapezoid/equilateral/right_isosceles/circle/ellipse/pentagon/hexagon`。
- 出图：`_place`、`make_image`、`generate`。
- 并发识别：`_image_files`、`_detect_capture`、`_detect_one`、`_init_worker`、`run_detect`、`run_all`。
- 评分与报告：`_parse_metric`、`_iou`、`score_image`、`_fmt_err`、`report`、`evaluate`。

### `manual_score.py`

- `detect_without_params`：调用 `test.detect_shapes`，清空参数行，只留名称。
- GUI：`_build_image_canvas`、`_build_panel`、`show_and_score`。
- 批次：`natural_key`、`run_batch`。
- 日志：`write_log`。

## 3.2 数据结构和坐标约定

- 一条识别结果：

```python
{
    "name": "长方形",      # 类别名
    "group": "四边形",     # 绘图/统计分组
    "lines": [...],        # 说明行（面积、周长、边长……）
    "contour": np.ndarray, # 有序闭合轮廓点 (N,2)，原图坐标
}
```

- 轮廓点是有顺序的闭合多边形/曲线，面积用 `cv2.contourArea`，周长用 `cv2.arcLength(contour, True)`。
- 照片路线内部会把图缩到最长边不超过 640，最后再除回原图比例；笔迹路线直接在原图做二值化/骨架。
- 所有尺寸在 `analyze_shape` 里根据 `scale`（px/cm）换算：未标定输出 px/px²；标定后输出 cm/cm²。

## 3.3 手绘图路线

### 3.3.1 笔迹二值化 `binarize_strokes`

1. 转灰度、3×3 高斯模糊；
2. 用 31×31 中值滤波估计局部纸面亮度 `background`；
3. 计算 `contrast = background - gray`；
4. 参考强度 `reference = percentile(contrast, 99.5)`；
5. 双阈值：
   - 强种子：`contrast > max(24, 0.55 * reference)`；
   - 弱候选：`contrast > max(14, 0.18 * reference)`；
6. 弱候选只保留与强种子连通的区域（滞回）；
7. 3×3 椭圆闭运算连接小断口；
8. 删除面积小于 `img_area * 5e-5` 的噪声，以及最大距离变换值大于 14 的大片深色区域（桌面阴影、书脊、浓墨块等）。

### 3.3.2 骨架化

`skeletonize` 调用 `cv2.ximgproc.thinning`，得到单像素宽骨架。
因此运行环境必须是 `opencv-contrib-python`。

### 3.3.3 骨架图 `build_stroke_graph`

1. `crossing_number`：对每个骨架像素算 Rutovitz 交叉数，`>=3` 视为交叉点；
2. 用 9×9 椭圆核膨胀交叉点，和骨架求交得到节点区 `node_mask`；
3. 对节点区做 8 连通标号 → 节点，保存像素列表和中心；
4. `chain_mask = skel & ~node_mask`，做 8 连通标号 → 链；
5. 链太短（<4 像素）丢弃；
6. 从端点走到另一端点，记录 `poly`（(y,x) 序列）和 `closed`；闭环没有端点时从任意像素出发走，剩下的像素再补走。

节点结构：

```python
{"px": [(y,x), ...], "center": (cx, cy)}
```

链结构：

```python
{"poly": [(y,x), ...], "closed": bool, "ends": [(node_idx_or_None, dist), ...]}
```

### 3.3.4 节点、链端与配对

`find_shape_loops` 的调用顺序：

```python
nodes, chains = build_stroke_graph(skel)
nodes = _merge_close_nodes(nodes)          # 14px 内节点合并
attach_chain_ends(chains, nodes)           # 默认半径 22px
nodes = _merge_tiny_connector_nodes(nodes, chains)
attach_chain_ends(chains, nodes)
chains = drop_duplicate_chains(chains)      # 去重描线
attach_chain_ends(chains, nodes)
chains = drop_spur_chains(chains)           # 去短毛刺/同节点残片
pairing = pair_chain_ends(nodes, chains)
loops = trace_strokes(chains, pairing)
```

- `_merge_close_nodes(max_dist=14)`：中心距离 ≤14 的节点直接合并（把同一交叉抖动的多个小簇并为一个）。
- `_merge_tiny_connector_nodes(max_chain_len=18, max_dist=25)`：若节点间有一条 ≤18px 的极短链，且整簇节点任意两中心距 ≤25px，则合并这一簇。它专门处理密集交叉区被切碎成三四个小节点的情况；沿边排开的一长串多节点不会合并（例如 17.jpg 的平行四边形）。
- `attach_chain_ends(radius=22)`：链端到最近节点中心 ≤22px 就登记到该节点，否则视为自由端。
- `_tangent_away(k=10, node_center=...)`：取链端 10 个点估计“离开节点”的单位切向量。若节点中心在链上的最近点明显在链内部（端点离节点中心比最近点远 >8px，且下标差 ≥8），说明链尾越过了节点，切向量取反。窗口从 14 缩到 10 是为了避免把拐角处另一条笔画的走向平均进来。
- `drop_duplicate_chains(tol=6.5, cover=0.85)`：两条链长度相近且 85% 以上的点到另一条链的距离 <6.5px，判定为重描，只留一条。
- `drop_spur_chains(max_len=20)`：去掉长度 <20 且至少一个自由端的短须；去掉两端落在同一个节点的短骨架残片。两端落在不同节点的短链保留（是连接件）。
- `pair_chain_ends`：在每个节点上，把链端按切向量两两匹配，代价为 `1 + dot(u_i, u_j)`（方向越相反代价越小）；使用递归最小总代价匹配，允许奇数个端点舍掉一个。随后对剩余自由端做跨间隙连接：距离 ≤40，方向代价阈值 `gap_cost=0.30`；距离 ≤25 时放宽到 1.40，以照顾拐角断笔；最后还有距离 ≤18 的兜底配对。
- `trace_strokes`：沿配对关系串环。首尾距离 ≤`max(close_tol=36, 0.18*周长)` 时视为闭合；否则丢弃开口轨迹。
- `split_at_junctions(tol=16, min_arc=0.10, depth=2)`：一个环两次经过同一节点（相隔足够长）时，在该处拆成两段。
- `split_at_pinches(tol=6.5, min_arc=0.15, depth=2)`：一个自相交环上，环上相隔很远的两处坐标几乎重合时拆成两个环。
- 最终对每个环的每个拆分片段做过滤：
  - 面积 < `img_area * min_area_ratio`（命令行默认 0.001）丢弃；
  - 面积 > 凸包面积 × 1.02（自相交乱环）丢弃；
  - `2*面积/周长 < 8`（太窄）丢弃。
- `drop_duplicate_loops(iou=0.80)`：近似重合的环按“质量 = (面积/凸包面积, 面积)”排序后去重。

### 3.3.5 `find_shape_loops`

串联上述步骤，输出一组 `(N,2)` 闭合轮廓。`detect_shapes` 再对每条轮廓调用 `analyze_shape`。

## 3.4 照片路线

### 3.4.1 照片专用预处理

- 最长边缩到 ≤640（`scale = min(1, 640/max(h,w))`），面积、坐标最后再还原；
- `cv2.setRNGSeed(0)` 固定 GrabCut/k-means 的随机性；
- LAB 颜色空间：`_photo_background_cues` 从画面最外圈统计亮度/彩度：
  - `lum_hi = max(120, p99.5(L_ring)+8)`，`lum_lo = max(90, p92(L_ring)+8)`；
  - `chr_hi = max(20, p99(chroma_ring)+5)`，`chr_lo = max(14, p95(chroma_ring)+3)`。
- `_photo_foreground`：`(L > lum_hi) | (chroma > chr_hi)` 为强种子，`(L > lum_lo) | (chroma > chr_lo)` 为弱区，滞回保留与强种子连通的弱区，再做 11×11 闭运算、5×5 开运算。
- `_split_touching_objects`：用强阈值核心做分水岭式拆分：
  - 一个连通块里有 ≥3 个核心直接拆；
  - 只有 2 个核心时，若两个核心是同一核心按更严阈值细分出的两片才拆；
  - 用最近核心距离场划分，各片内缩 1 像素；
  - `_split_core_by_shade` 通过逐步加严彩度/亮度阈值，把印刷色有差别的两张同色贴纸/一叠卡片分开。

### 3.4.2 主候选：前景连通块 `_mask_component_shapes`

1. 面积达 `max(0.008, min_area_ratio)` 的连通块，填洞；
2. 轮廓边带上的亮度梯度均值 <40 视为没有真实边，丢弃；
3. `_prune_thin_parts` 剪掉细长突起；
4. `_refine_with_grabcut` 修边；若剪完更“实心”就采用剪后的结果；
5. `_overexposed_fraction > 0.08` 视为发光体，丢弃；
6. `_drop_glare_lobe` 去掉与物体相连的灰白反光块；
7. `_cut_weak_boundary` 用弦切掉边界上梯度很弱的一段；
8. `_is_surface_glare` 判台面反光；
9. 轮廓平滑，面积仍不足则丢弃。

### 3.4.3 回退路线与顺序 `find_photo_shapes`

1. 前景掩码；
2. 若 `_surface_dominates`（最大的块占画面 ≥15% 且平均彩度低于背景彩度阈值），再用 `_saturated_color_mask` 找更鲜艳的色块，和前面的结果去重合并；
3. 都不行时试 `_solid_blob_shapes`（白底实心深色图形）：仅当亮像素 >50%、暗像素占比在 0.5%~35% 之间，取面积达标的深色连通块，且自身像素占外接轮廓 ≥90%、边界有真实梯度、不过曝；
4. 都不行时试 `_edge_closed_shapes`（强边缘闭合区域）：梯度高分位阈值二值化→膨胀→取被边缘围住的自由区域；
5. **弱边缘条件**：如果边缘闭合只得到“全部未知且每个都小于画面 5%”的小碎片，则不再直接采用，而是继续试 `_dense_edge_shapes`，在边缘结果和密集边线结果中取面积更大的一组；
6. `_dense_edge_shapes`（密集细线）：梯度高分位→闭运算→连通块 → 外轮廓，面积门槛默认 0.05；给百叶风口、格栅、网格纸等用；
7. `_refine_dense_shapes` 对密集边线结果做两步：
   - `_round_top_circle`：若轮廓上半段做最小二乘圆拟合误差 ≤0.035、圆面积/轮廓面积在 0.6~1.2、圆顶/左右边与外接框对齐，则用圆替换（树桩 12.jpg）；
   - 否则若实心度 ≥0.95 且最小外接矩形填充率 ≥0.85，则按最小外接矩形替换（网格纸 18.jpg）。
8. 若最终仍空，`detect_shapes` 会调用 `find_glass_circle` 作为透明物体兜底（见 3.4.7）。

`_drop_fake_photo_shapes` 在入口统一剔除两类假轮廓：

- 贴着画面边缘（1.5% 边距内）且实心度 <0.90 的碎片；
- 在 `check_light=True` 时，`_is_light_source` 判为发光体的区域（高亮发色 + 内部平滑）。

### 3.4.4 同色区域路线

这是与亮度/彩度完全独立的另一条线索，用于“物体和背景一样亮、一样灰，但换个颜色”的情况。

- `_lab_bg_color`：画面最外圈 Lab 中位数。
- `_dominant_shape_colors`：
  - 隔行隔列采样，`cv2.kmeans` 取 k=8 个主色；
  - 过滤样本太少、与已选色距离 <14、离背景色 <38 的色；
  - 灰色簇对灰色背景：只有亮度差 ≥90 才保留；
  - 每个主色带一个吸收半径：`clip(1.5*95分位散布, 12, min(50, 0.55*离背景距离))`。
- `_color_region_fragments`：每个像素归到最近主色（距离在半径内才算），分连通块；
- `_same_material`：色度接近、亮度差 ≤105 判同材质；
- 归并（并查集）：
  - 同色块：面积差不能超过 12 倍，间隙 ≤`max(9, 0.30*sqrt(较小块面积))`；
  - 同材质不同色块：只接受间隙 ≤4 的直接相邻；
  - 一块嵌在另一块的洞里（`_fragment_nested`）不归并（物体叠放，不是被拆开）；
  - 同色或间隙 >1.5 时检查桥接带：若桥接像素的中位颜色离背景 <28，说明中间是背景、两块只是并排，不归并。
- 候选验收：合并后面积、实心度 ≥0.55、边界颜色梯度 ≥30、`_is_color_glow`（发光）和 `_is_surface_glare`（反光）检查、不贴边。
- `_is_color_glow`：至少一个通道 ≥240 且色差 ≥40 的比例 ≥8%、至少一个通道 ≥250 的比例 ≥40%、核心梯度均值 <20。
- `_is_surface_glare`：区域比外环亮 ≥25（能去掉木纹上的小亮斑）、内部/外环彩度比 0.75~1.20、边界带平均梯度 <70。

### 3.4.5 同色结果与其它结果的去重/替换

`_drop_attached_regions(color_shapes, shapes, size)` 返回 `(保留的颜色图形, 要删掉的父轮廓索引集合)`：

- 同色块被父轮廓覆盖：
  - 父/子类别不同、IoU <0.85 → 保留两个（独立叠放的内部图形，如托盘里的黄圆盖）；
  - 父/子类别不同、IoU ≥0.85、面积 ≥父轮廓 85% → 用颜色图形替换父轮廓（被旁边反光/灯罩撑大）；
  - 同类别为圆形/椭圆、IoU ≥0.85、面积 ≥父轮廓 85%，且颜色图形椭圆拟合误差 <0.02、比父轮廓小 ≥0.02 → 也用颜色图形替换（如 20.jpg 红色剪纸）；
  - 其它情况：颜色块当重复，丢弃。
- `find_photo_shapes` 按返回集合删除父轮廓。

### 3.4.6 面板、标志、小卡片

- `_panel_rectangle`：对占画面 ≥8%、类别未知的大色块，用 Canny+HoughLinesP 找横竖直线段，选取四边都有边缘支撑、矩形内部 85% 落在色块内的最大矩形（垃圾桶门面板）。
- `_panel_detail_shapes`：在面板内按“亮度 ≥ 面板中位亮度 +35”取印刷亮区，去掉已被其它结果圈住的部分；面积达最低门槛的块按整组恢复；若逐点轮廓是未知且近似矩形（填充率 ≥0.60、长宽比 <3），用最小外接矩形，否则保留原轮廓。
- `_same_color_small_shapes`：同类颜色/类别已经重复出现 ≥5 个（颜色距离 25 内，生成种子时再按 15 去重）时，对这类颜色把最小面积门槛降到常规的 1/4，并做与同色路线类似的实心度、颜色梯度、发光/反光、贴边、类别匹配和去重检查；对“近似矩形但未知”的小卡片用最小外接矩形修正。这样 17.jpg 的 24 张红卡能齐全，而 2.jpg 幕墙、picture_simple/5 的窗格不会因为全局降门槛被引入。

### 3.4.7 透明球兜底 `find_glass_circle`

- 在 `detect_shapes` 中，照片候选为空且手绘路线没有**已命名**结果时调用；
- `HoughCircles`：`dp=1.2`，`minDist=0.15*短边`，`param1=80`，`param2=40`，半径 6%~48% 短边；
- 圆周采样 360 点，以 Canny 边缘的距离变换统计“圆周上距边缘 ≤2px 的比例”作为支持率；
- 支持率 ≥0.32 为强圆；支持率 ≥max(0.075, 0.15*最强圆支持率)、且与强圆圆心距离 ≤1.05*(r+r强)、半径比在 0.6~1.6 的弱圆可补入（压缩后 16.jpg 的第二个浅色椭圆）；
- 最多取 4 个，按半径从大到小返回。

## 3.5 形状判定 `analyze_shape` 与几何分类

### 3.5.1 圆 / 椭圆

入口条件：`solidity > 0.92` 且圆度 `4πA/P² > 0.72`。
`classify_round_shape`：

- 计算轮廓的最小窗口弯度（`_min_window_bend`）；
- 椭圆拟合误差 `_ellipse_fit_error`；
- 若最小弯度 <0.015，通常判“其他”（有直边段）；但照片模式或椭圆拟合误差 <0.02 时放行（细长椭圆短轴附近也会近似直线）；
- `minAreaRect` 得长短轴比 `aspect`；
- 圆：`aspect < 1.20` 且圆拟合误差 <0.055；照片模式放宽到 <0.09（球体被阴影/反光压扁，19.jpg 金球误差 0.077，能归圆）；
- 椭圆：`1.15 < aspect < 3.0` 且椭圆拟合误差 <0.07。

`analyze_shape` 再做一次“折线拟合 vs 椭圆拟合”：若折线误差 <0.8×椭圆误差，说明是多边形的直边，放弃圆/椭圆走多边形分支。

测量输出：

- 圆：半径、直径、周长 `2πr`、面积 `πr²`；
- 椭圆：长/短半轴、长短轴、用 Ramanujan 近似公式算周长、面积 `πab`。

### 3.5.2 扇形 / 半圆

入口：`solidity > 0.90` 后调用 `detect_sector`：

- 通过 `find_corners` 找角点；
- 2 个角点：`detect_semicircle`：检查弦长、两段拱度最大值是否 ≈0.5、弧点到弦中点距离误差 ≤6%、面积是否接近半圆；
- 3 个角点：检查除一条弧外的两边是否笔直（`segment_bend <0.06`），两条半径是否等长（差 ≤12%），圆心角是否在 20°~150°，最后检查面积是否满足 `0.5 r²θ`（误差 ≤15%）。
- 输出扇形的半径、圆心角、弧长、周长、面积。

### 3.5.3 三角形

- `extract_polygon` 得到 3 个顶点；
- `triangle_traits`：按边/角判定等边、等腰、直角、锐角、钝角；
- 名称由 traits 连接 + “三角形”。

### 3.5.4 四边形

`classify_quadrilateral` 判定顺序：

1. 四边相等且有直角 → 正方形；
2. 对边相等且有直角 → 长方形；
3. 四边相等但无直角 → 菱形；
4. 两组对边平行且对边大致等长 → 平行四边形；
5. 只有一组对边平行 → 梯形分支：
   - 至少两个直角 → 直角梯形；
   - 对角互补且两腰长比 0.85~1.18 → 等腰梯形；
   - 直角放宽到 ±18° 仍能凑出两个 → 直角梯形；
   - 否则普通梯形；
6. 否则一般四边形。

**照片模式**：`right_tol=12°`、`parallel_tol=25°`、`comp_tol=16°`。另加**透视长方形**分支：两组对边都在平行容差内、`opposite_close` 不成立（对边明显不等）、四角都在 90°±22° 内，判长方形并注明“拍摄角度造成近大远小”。真正的梯形只有一组对边平行，真正的平行四边形对边长度接近，一般不会误入该分支。

### 3.5.5 多边形

- `extract_polygon(angle_tol=150/162, max_vertices=8/7)`：从凸包取主要拐点；
- 照片模式会 `merge_short_edges` 合并圆角挤出的短边；
- 5~8 边时可尝试 `_fit_regular_polygon`（正多边形拟合），误差 <0.05 且明显更好时采用，用于圆角实物校正边数；
- 轮廓到拟合多边形的平均距离除以 `sqrt(面积)` 为残差：照片模式残差 >0.045 且点数 ≤4 时判未知；
- 5~8 边时，照片模式还比较折线误差和椭圆误差：折线误差 >1.5×椭圆误差时说明是圆弧而非直边，判未知；
- 边长比 >3.5 的“多边形”常是交叉串错，照片模式会再试正多边形或要求残差 <0.02；
- 否则按顶点数返回五/六/七/八边形。

照片模式还先试 `_long_thin_rect`：实心度 ≥0.90、长宽比 ≥3、面积 / 外接矩形面积 ≥0.78 → 直接报长方形（细长尺子、盒子等）。

### 3.5.6 未知

`solidity <0.85`、圆/扇形/多边形都不成立、或轮廓退化时，返回“未知”，但仍给实测面积周长（退化轮廓才写无法测量）。

## 3.6 渲染、比例尺和 `detect_shapes`

- `get_chinese_font`/`put_chinese_text`：PIL 绘中文标签。
- `build_result_canvas`：左侧画每条轮廓（颜色按 group），上方标注“序号. 名称”；右侧 430px 面板写名称、说明行并自动换行。
- `GROUP_COLORS`：三角形红色、四边形绿色、圆形红色、椭圆品红、扇形蓝色、多边形橙褐色、未知灰色。
- `calibrate_scale_interactive`：鼠标依次点相距 1cm 的两点，返回像素距离。
- `detect_shapes` 流程：
  1. 读图；
  2. 比例尺标定（若需要）；
  3. 按 `mode` 跑手绘/照片路线；
  4. 自动模式选择（见下）；
  5. `print_report`；
  6. `build_result_canvas`、保存、显示。

自动选择规则：

- `photo_is_photo`：照片结果里有轮廓面积 > 画面 6% 的物体；
- `stroke_strong`：手绘结果里有已命名图形 > 画面 2%；
- 若 `mode=="photo"` 或（`auto` 且满足任一：`photo_is_photo`、手绘没有已命名图形、手绘不强且照片也没有已命名图形、照片已命名数 ≥2×手绘已命名数），用照片结果，否则用手绘结果。
- 全为“未知”不算“认出来”，所以两边都只剩未知时不会误以为某条路线成功。

## 3.7 自动评测 `auto_eval.py`

- 画布 800×600 白底，描边宽 4，离边至少 45px；
- 每张 1~4 个图形（权重 18/34/28/20），图形可重叠；
- 11 个生成器：正方形、长方形、菱形、平行四边形、梯形、等边三角形、等腰直角三角形、圆、椭圆、五边形、六边形；
- `generate` 删除旧 png/txt，写 `autotest/ground_truth.json`（名称、面积、周长、顶点、种子、容差）；
- `score_image`：
  - 识别结果为“未知”不参与配对（按漏识别）；
  - 用轮廓 IoU ≥0.30 贪心配对（IoU 大者优先）；
  - 每个配对看名称、面积误差 ≤5%、周长误差 ≤8%（`PERI_TOL`）；
  - 单图分数：全对 1.0；全部配对但至少一个参数不对 0.75；只识别一部分 0.5×正确比例；一个都没识别或全错 0.0；
- `run_all` 用 `concurrent.futures.ProcessPoolExecutor` 并发，`-j` 控制并发度；每个子进程 `cv2.setNumThreads(1)`，结果按输入路径顺序收集，日志顺序与串行一致；
- 报告写 `autotest/report.txt`，字段包括种子、图片数、图形数、容差、平均分、逐张明细、失分原因。

## 3.8 人工打分 `manual_score.py`

- 四个批次固定路线：
  - `draw_simple`、`draw_difficult` → `stroke`
  - `picture_simple`、`picture_difficult` → `photo`
- `detect_without_params`：调用 `test.detect_shapes`，清空 `lines`，隐藏参数；
- GUI：
  - 窗口名必须是 ASCII（`manual_score`），中文标题用 `setWindowTitle` 显示；避免 OpenCV Qt 后端按 UTF-8/Latin-1 注册/查找不一致导致鼠标回调失效；
  - 鼠标注册：直接注册 → 失败时先 `waitKey` 预热重试 → 仍失败则降级纯键盘；
  - 快捷键：`1`=1.00、`9`=0.90、`2`=0.75、`3`=0.50、`0`=0.00、`q`=跳过、`e`=结束当前批次；
  - 右侧按钮可用鼠标点击；
- `write_log` 写 `score.log`，格式为批次名、每张 `文件名: 分数`、平均值和准确率。

## 3.9 关键参数速查

| 参数 | 位置 | 当前值/含义 |
|---|---|---|
| 手绘最小面积 | `detect_shapes` → `find_shape_loops` | 命令行 `--min-area-ratio`，默认 0.001 |
| 照片最小面积 | `find_photo_shapes` | `max(0.008, min_area_ratio)`，默认 0.8% |
| 前景闭/开核 | `_photo_foreground` | 11×11 / 5×5 |
| 节点近距合并 | `_merge_close_nodes` | 14px |
| 紧簇节点合并 | `_merge_tiny_connector_nodes` | 短链 ≤18px、簇直径 ≤25px |
| 链端吸附半径 | `attach_chain_ends` | 22px |
| 切线窗口 | `_tangent_away` | 10 点 |
| 跨间隙配对 | `pair_chain_ends` | 半径 40、gap_cost 0.30 |
| 环闭合容差 | `trace_strokes` | 36px 或周长 18% |
| 拆分深度 | `split_at_junctions/pinches` | 2 |
| 圆判定 | `classify_round_shape` | aspect<1.2、圆误差<0.055；照片<0.09 |
| 椭圆判定 | `classify_round_shape` | 1.15<aspect<3、椭圆误差<0.07 |
| 四边形容差（手绘/照片） | `classify_quadrilateral` | 直角 10/12°，平行 15/25°，对角互补 12/16° |
| 透视长方形角度 | `classify_quadrilateral` | 90°±22° |
| 表面反光亮度差 | `_is_surface_glare` | 25 |
| 同色最小簇 | `_same_color_small_shapes` | 同色同类 ≥5 个，面积门槛降到 1/4 |
| 圆形兜底 | `find_glass_circle` | 强支持率 0.32，弱支持 0.075，最多 4 个圆 |
| 自动评测容差 | `auto_eval.py` | IoU ≥0.30，面积 5%，周长 8% |

## 3.10 依赖与跨平台注意

- Python 3.9+；本机验证环境为 Python 3.14、OpenCV 5.1。
- 依赖：`opencv-contrib-python`（`cv2.ximgproc.thinning` 必需）、`numpy`、`pillow`。
- headless OpenCV 没有窗口：此时 `test.py` 应加 `--no-show`；`manual_score.py` 需要带 GUI 的 OpenCV。
- Windows 中文路径：`cv2.imread/imwrite` 对中文路径可能静默失败。本机 Ubuntu 下已验证；Windows 用户建议使用英文路径或自行封装。OpenCV 窗口标题也必须使用 ASCII（代码已用 `setWindowTitle` 显示中文）。

## 3.11 当前测试状态与已知限制

最后一次四批人工模式回归（draw_* 用 stroke，picture_* 用 photo）：

- 图片 16-21 压缩到 1/4 后，专门修复了低分辨率问题：
  - `picture_difficult/16.jpg`：Hough 兜底从 1 个圆恢复为 2 个圆；
  - `picture_difficult/18.jpg`：边缘闭合小碎片不再挡住密集边线，恢复为长方形；
  - `picture_difficult/19.jpg`：金球旁木纹假梯形去掉，只剩圆形；
  - `picture_difficult/20.jpg`：剪纸圆形替换了含顶灯的八边形。
- 相对压缩后的 HEAD，四批 79 张人工模式回归只有 16、18 发生变化；其余 77 张名称、外接框、面积不变。
- 合成图自动评测最近一次：种子 3 平均 0.95，种子 11 平均 0.92（`python3 auto_eval.py -n 20 -s 3 -j 8` / `-s 11`）。自动分数会随随机题集变化，`-s` 固定后可复现。
- 已知仍困难的样本：
  - `draw_difficult/15.jpg`：两个圆、半圆和梯形的交叉仍被串成七边形/未知；
  - `draw_difficult/1.jpg` 右侧月牙形仍为未知（非标准类别）；
  - `picture_difficult/8.jpg`（绿灯图）的绿灯仍报椭圆、计时器/标志灯尚未完整达到早期人工标注要求；
  - 压缩后的 `picture_difficult/17.jpg`（魔方）、`21.jpg`（苹果）等低分辨率/反光样本结果仍不稳定。
- `score1.txt` 是历史人工评分存档；`score.log` 是重新运行 `manual_score.py` 得到的当前记录。人工评分是最终质量依据。

### 维护建议

1. 改识别逻辑前，先用 `auto_eval.py` 固定种子跑一次，再跑四批人工模式对比；
2. 新规则尽量只作用在明确场景（如某条回退路线、某个面积段、某种类别），避免全局放宽阈值；
3. 新兜底路线要处理“结果为空”或“全是未知”的边界条件，并做去重、贴边、反光/发光检查；
4. 每加一个依赖，同步更新 `requirements.txt` 和本文档；
5. 图片被压缩/裁剪后，重新检查依赖像素级细节的阈值（本项目的 16/18 就是典型例子）。
