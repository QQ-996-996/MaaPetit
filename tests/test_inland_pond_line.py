from __future__ import annotations

import unittest

import cv2
import numpy as np

from maapetit.agent.navigation.line_contour import LineContour2DPlan, guide_back_to_line
from maapetit.agent.navigation.pond_line import (
    line_is_usable,
    pond_line_mask,
    teal_water_mask,
)
from maapetit.agent.tree_chopping_vision import PLAYER_TILE_CENTER_XY

SNOW = (250, 246, 240)  # BGR：雪地（很亮，超出路面亮度上限，不算路面）
PAVE = (168, 170, 175)  # BGR：米黄 / 藕色石板
LINE = (255, 228, 205)  # BGR：路中淡蓝白线
TEAL = (170, 150, 40)  # BGR：青蓝水面
SHADOW = (120, 118, 112)  # BGR：台阶阴影（暗，但不是路面也不是白线）


def _canvas(w: int = 1280, h: int = 720) -> np.ndarray:
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :] = SNOW
    return img


def _straight_road(*, line_gap: tuple[int, int] | None = None) -> np.ndarray:
    """竖向石板路 + 路中白线；`line_gap` 指定白线上被台阶阴影压掉的一小段。"""
    img = _canvas()
    img[0:720, 480:800] = PAVE
    img[:, 630:652] = LINE
    if line_gap is not None:
        gy0, gy1 = line_gap
        img[gy0:gy1, 615:668] = SHADOW  # 只压掉线本身，两侧仍是路面
    return img


def _bent_road() -> np.ndarray:
    """L 形石板路：竖段 + 横段，白线沿中线折过一个直角（拐角处线会变宽）。"""
    img = _canvas()
    img[0:720, 480:800] = PAVE  # 竖段
    img[430:720, 0:800] = PAVE  # 横段（左拐）
    img[0:562, 630:652] = LINE  # 竖段中线，一直画到横段中线的高度
    img[540:562, 100:652] = LINE  # 横段中线
    return img


def _to_plan(*, found: bool, at_dead_end: bool, rear_px: int = 0) -> LineContour2DPlan:
    return LineContour2DPlan(found=found, at_dead_end=at_dead_end, rear_px=rear_px, mask_px=0)


class PondLineMaskTest(unittest.TestCase):
    def test_straight_road_line_is_found_and_usable(self) -> None:
        img = _straight_road()
        mask = pond_line_mask(img)
        self.assertEqual(mask.shape, img.shape[:2])
        self.assertTrue(line_is_usable(mask), f"线段像素过少：{int(np.count_nonzero(mask))}")

    def test_line_mask_hugs_the_painted_stripe(self) -> None:
        img = _straight_road()
        mask = pond_line_mask(img)
        ys, xs = np.where(mask > 0)
        self.assertGreater(xs.size, 0)
        # 检测器会把线加粗几个像素，但不应溢到整条路上
        self.assertLessEqual(abs(float(xs.mean()) - 641.0), 25.0)
        self.assertLessEqual(float(xs.max() - xs.min()), 90)

    def test_gap_in_the_line_is_bridged_along_the_road(self) -> None:
        img = _straight_road(line_gap=(330, 348))
        mask = pond_line_mask(img)
        self.assertGreater(int(np.count_nonzero(mask[330:348, 600:700])), 0, "断口没有被接上")
        self.assertTrue(line_is_usable(mask))

    def test_bent_road_keeps_one_component_across_the_corner(self) -> None:
        img = _bent_road()
        mask = pond_line_mask(img)
        self.assertTrue(line_is_usable(mask))
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        comp = lbl == best
        self.assertGreater(int(np.count_nonzero(comp[200:260, 600:700])), 0, "竖段没落在同一连通域")
        self.assertGreater(int(np.count_nonzero(comp[540:562, 200:400])), 0, "横段没落在同一连通域")

    def test_snow_only_scene_returns_empty_mask(self) -> None:
        mask = pond_line_mask(_canvas())
        self.assertEqual(int(np.count_nonzero(mask)), 0)
        self.assertFalse(line_is_usable(mask))

    def test_empty_frame_is_tolerated(self) -> None:
        self.assertEqual(pond_line_mask(np.zeros((0, 0, 3), np.uint8)).size, 0)

    def test_teal_water_is_detected(self) -> None:
        img = _canvas()
        img[300:700, 900:1270] = TEAL
        mask = teal_water_mask(img)
        self.assertGreater(int(np.count_nonzero(mask)), 0.02 * 1280 * 720)
        self.assertEqual(mask.shape, img.shape[:2])


class GuideBackToLineTest(unittest.TestCase):
    def _line_frame(self, line_x: int = 750) -> np.ndarray:
        img = _canvas()
        img[0:720, 700:800] = PAVE
        img[0:720, line_x : line_x + 18] = LINE
        return img

    def test_lost_line_steers_back_toward_the_line(self) -> None:
        img = self._line_frame()
        px, py = PLAYER_TILE_CENTER_XY
        recovery = guide_back_to_line(img, _to_plan(found=False, at_dead_end=True, rear_px=980))
        self.assertIsNotNone(recovery)
        assert recovery is not None
        self.assertTrue(recovery.found)
        self.assertFalse(recovery.at_dead_end, "走回白线不能被当成到达终点")
        self.assertGreater(recovery.bearing_deg, 45.0, "白线在右侧时应向右转")
        self.assertAlmostEqual(recovery.dist_to_line_px, 110.0, delta=25.0)
        self.assertEqual(recovery.seed_xy[0], recovery.target_xy[0])

    def test_line_on_the_left_steers_left(self) -> None:
        img = _canvas()
        img[0:720, 480:600] = PAVE
        img[0:720, 505:523] = LINE
        recovery = guide_back_to_line(img, _to_plan(found=False, at_dead_end=True))
        self.assertIsNotNone(recovery)
        assert recovery is not None
        self.assertLess(recovery.bearing_deg, -45.0)

    def test_found_plan_is_left_untouched(self) -> None:
        img = self._line_frame()
        self.assertIsNone(guide_back_to_line(img, _to_plan(found=True, at_dead_end=True)))

    def test_no_line_returns_none(self) -> None:
        self.assertIsNone(guide_back_to_line(_canvas(), _to_plan(found=False, at_dead_end=True)))

    def test_too_far_line_is_ignored(self) -> None:
        img = self._line_frame()
        self.assertIsNone(
            guide_back_to_line(img, _to_plan(found=False, at_dead_end=True), max_dist_px=60.0)
        )

    def test_standing_on_the_line_is_ignored(self) -> None:
        img = self._line_frame(line_x=632)
        self.assertIsNone(guide_back_to_line(img, _to_plan(found=False, at_dead_end=True)))


if __name__ == "__main__":
    unittest.main()
