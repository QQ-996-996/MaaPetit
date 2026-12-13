"""雪原石板路渔场的巡逻白线 / 水面检测（《星布谷地》内陆湖补充视觉）。

`inland_seg.onnx` 的白线类别训练样本是「耕种土路 + 绿茵场白线」的深色土路，
`extract_soil_sandwich_white_line()` 也要求「褐色土壤夹住白线」。雪原渔场是
「米黄 / 藕色石板路 + 路中淡蓝白线 + 青蓝水面」，这两条通路都不成立：模型在这种
画面上只能吐出几十到几千个零散像素，水面也常常认不出来，表现为「走一两步就停」
「沿白线走几十步 0 抛竿」。

本模块用纯 OpenCV 补一条与场景无关的视觉通路（不新增依赖，只用到 cv2 / numpy）：

* `pond_line_mask()`：先取「路面带」（低饱和、非偏蓝、亮度中等 —— 米黄、藕灰、
  红砖在雪地、黄昏、夜景下都落在这里），闭运算补掉白线自身造成的缝，再对每个
  「被路面包围的空洞」做厚度 + 包围度检验，只留下「两侧都是路面、又亮又细」的那条带，
  最后沿路面做一次小闭运算把台阶拐角处被阴影吃掉的一小段接上。
* `teal_water_mask()`：按色相 / 饱和度补出青蓝水面，保证鱼影检测有水域可用。

`line_is_usable()` / `drop_giant_blobs()` 是给调用方做「结果可信才采纳」的闸门：
只有掩膜里确实有一条够长的线时才叠加，避免把雪地反光、路沿、整片地面当成巡逻线。
"""
from __future__ import annotations

import cv2
import numpy as np

from maapetit.agent.img_types import Frame

# 检测基准宽度：帧会等比缩到这个宽度再算，保证 16:9 / 16:10、1080p / 1440p 下阈值一致
_WORK_W: int = 640

# 路面（米黄 / 藕灰 / 红砖）：B - R 不大说明不是蓝白，亮度中等，饱和度不高
ROAD_BD_MAX: int = 45
ROAD_V_MIN: int = 95
ROAD_V_MAX: int = 228
ROAD_S_MAX: int = 135

# 白线（淡蓝白 / 纯白）：很亮，并且比路面更偏蓝
LINE_V_MIN: int = 226
LINE_BD_MIN: int = 15

# 青蓝水面
TEAL_H_MIN: int = 78
TEAL_H_MAX: int = 116
TEAL_S_MIN: int = 70
TEAL_V_MIN: int = 45
TEAL_V_MAX: int = 215
TEAL_MIN_AREA: int = 900

# 拐角补缝：沿路面把断掉的一小段白线接起来（比值基准是检测宽度）
BRIDGE_RATIO: float = 0.045
# 线宽上限（中位 / 最大）：拐角处允许局部变宽，但不许整块肥掉
LINE_THICK_MED_RATIO: float = 0.045
LINE_THICK_MAX_RATIO: float = 0.09

_ELLIPSE3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_ELLIPSE5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_ELLIPSE7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def _work(bgr: Frame) -> Frame:
    """缩到检测基准宽度；已经更窄的帧原样返回。"""
    h, w = bgr.shape[:2]
    if w <= _WORK_W:
        return bgr
    scale = _WORK_W / float(w)
    return cv2.resize(bgr, (_WORK_W, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def _planes(im: Frame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """拆出 HSV 三平面与「蓝减红」通道（int16，避免 uint8 下溢）。"""
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0].astype(np.int16)
    s = hsv[:, :, 1].astype(np.int16)
    v = hsv[:, :, 2].astype(np.int16)
    bd = im[:, :, 0].astype(np.int16) - im[:, :, 2].astype(np.int16)
    return h, s, v, bd


def road_mask(im: Frame) -> Frame:
    """路面带（铺装 / 石板 / 砖地）的二值掩膜，输入应为已缩放的帧。"""
    _, s, v, bd = _planes(im)
    g = im[:, :, 1].astype(np.int16)
    r = im[:, :, 2].astype(np.int16)
    road = (
        (bd <= ROAD_BD_MAX) & (v >= ROAD_V_MIN) & (v <= ROAD_V_MAX) & (s <= ROAD_S_MAX) & (g >= r - 8)
    )
    return cv2.morphologyEx(road.astype(np.uint8) * 255, cv2.MORPH_CLOSE, _ELLIPSE5)


def pond_line_mask(bgr: Frame) -> Frame:
    """雪原石板路正中的那条淡蓝白线；找不到时返回全黑掩膜（与原帧同尺寸）。"""
    if bgr is None or getattr(bgr, "size", 0) == 0 or bgr.ndim != 3:
        return np.zeros((0, 0), np.uint8)

    im = _work(bgr)
    hh, ww = im.shape[:2]
    _, _, v, bd = _planes(im)

    road_u8 = road_mask(im)
    if int(np.count_nonzero(road_u8)) < 1500:
        return np.zeros(bgr.shape[:2], np.uint8)

    pale = ((v >= LINE_V_MIN) & (bd >= LINE_BD_MIN)).astype(np.uint8) * 255
    k = max(15, int(round(ww * 0.03)) | 1)
    filled = cv2.morphologyEx(
        road_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    hole = cv2.bitwise_and(filled, cv2.bitwise_not(road_u8))

    dist = cv2.distanceTransform((hole > 0).astype(np.uint8), cv2.DIST_L2, 5)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(hole, connectivity=8)
    keep = np.zeros_like(hole)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area < 60 or max(bw, bh) < 0.05 * ww:
            continue
        comp = lbl == i
        dm = dist[comp]
        # 用中位厚度判「是不是线」：台阶拐角处线会局部变宽，取最大值会让整条线被否决
        med = float(np.median(dm)) * 2.0
        mx = float(dm.max()) * 2.0
        if med > LINE_THICK_MED_RATIO * ww or mx > LINE_THICK_MAX_RATIO * ww:
            continue
        # 包围度检验：这段东西两侧必须都是路面，否则就是路沿 / 雪地边缘
        rad = int(max(4, round(med / 2 + 4)))
        comp_u8 = comp.astype(np.uint8) * 255
        ring = cv2.subtract(
            cv2.dilate(comp_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rad * 2 + 1, rad * 2 + 1))),
            comp_u8,
        )
        ring_px = int(np.count_nonzero(ring))
        if ring_px == 0:
            continue
        if float(np.count_nonzero(cv2.bitwise_and(ring, road_u8))) / ring_px < 0.55:
            continue
        keep[comp] = 255

    cand = cv2.bitwise_and(keep, pale)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, _ELLIPSE5)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, _ELLIPSE3)

    n2, lbl2, stats2, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    out = np.zeros_like(cand)
    for i in range(1, n2):
        if int(stats2[i, cv2.CC_STAT_AREA]) >= 70:
            out[lbl2 == i] = 255
    if not out.any():
        return np.zeros(bgr.shape[:2], np.uint8)

    # 拐角补缝：Z 字台阶的转角处白线常被台阴影吃掉一小段，沿路面做一次较大的闭运算接上，
    # 否则前向 BFS 会在这里断掉 → 前向可达长度不足 → 被误判成「白线终点」而原地掉头。
    core = cv2.bitwise_and(out, pale)
    bridge_k = max(13, int(round(ww * BRIDGE_RATIO)) | 1)
    near_road = cv2.dilate(road_u8, _ELLIPSE7)
    joined = cv2.morphologyEx(
        core, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bridge_k, bridge_k))
    )
    joined = cv2.bitwise_and(joined, near_road)
    out = cv2.bitwise_or(out, joined)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, _ELLIPSE3)

    n3, lbl3, stats3, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    out2 = np.zeros_like(out)
    for i in range(1, n3):
        if int(stats3[i, cv2.CC_STAT_AREA]) >= 120:
            out2[lbl3 == i] = 255
    if not out2.any():
        return np.zeros(bgr.shape[:2], np.uint8)
    out2 = cv2.dilate(out2, _ELLIPSE3)
    return cv2.resize(out2, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)


def teal_water_mask(bgr: Frame) -> Frame:
    """青蓝色水面（含黄昏 / 雪夜里偏暗的水），供鱼影检测限定水域。"""
    if bgr is None or getattr(bgr, "size", 0) == 0 or bgr.ndim != 3:
        return np.zeros((0, 0), np.uint8)

    im = _work(bgr)
    h, s, v, _ = _planes(im)
    water = (
        (h >= TEAL_H_MIN) & (h <= TEAL_H_MAX) & (s >= TEAL_S_MIN) & (v >= TEAL_V_MIN) & (v <= TEAL_V_MAX)
    )
    m = water.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _ELLIPSE3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _ELLIPSE7)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros_like(m)
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) >= TEAL_MIN_AREA:
            out[lbl == i] = 255
    if not out.any():
        return np.zeros(bgr.shape[:2], np.uint8)
    return cv2.resize(out, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)


def line_is_usable(mask: Frame, *, min_px: int = 700, min_span_ratio: float = 0.25) -> bool:
    """掩膜里是否有一条够长的巡逻道（够长才算「这条路的白线」，而不是零散反光）。"""
    if mask is None or getattr(mask, "size", 0) == 0:
        return False
    total = int(np.count_nonzero(mask))
    h, w = mask.shape[:2]
    if total < min_px or total > 0.35 * h * w:
        return False
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    x0 = y0 = 10**9
    x1 = y1 = -1
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) < 150:
            continue
        x0 = min(x0, int(stats[i, cv2.CC_STAT_LEFT]))
        y0 = min(y0, int(stats[i, cv2.CC_STAT_TOP]))
        x1 = max(x1, int(stats[i, cv2.CC_STAT_LEFT]) + int(stats[i, cv2.CC_STAT_WIDTH]))
        y1 = max(y1, int(stats[i, cv2.CC_STAT_TOP]) + int(stats[i, cv2.CC_STAT_HEIGHT]))
    if x1 <= x0:
        return False
    return max(x1 - x0, y1 - y0) >= min_span_ratio * max(w, h)


def drop_giant_blobs(mask: Frame, max_ratio: float = 0.10) -> Frame:
    """丢掉「整片地面被当成白线」的大连通域，保留其余像素。"""
    if mask is None or getattr(mask, "size", 0) == 0:
        return mask
    h, w = mask.shape[:2]
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = mask.copy()
    for i in range(1, n):
        if int(stats[i, cv2.CC_STAT_AREA]) > max_ratio * h * w:
            out[lbl == i] = 0
    return out
