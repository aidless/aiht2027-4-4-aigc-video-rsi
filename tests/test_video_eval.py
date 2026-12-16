"""4.4 评测栈测试：手算小例、缺陷注入可检出、盲评不泄漏、判据边界。

跑法（仓根目录）：python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from video_eval import (  # noqa: E402
    blind_win_rate,
    evaluate_video,
    frame_consistency_proxy,
    hard_rule_checks,
    iteration_valid,
    make_blind_pairs,
    synthetic_video,
)

EXPECTED = {"min_duration_s": 4.0, "max_duration_s": 30.0, "min_height": 48,
            "min_width": 64, "min_fps": 12.0}


class TestHandComputed(unittest.TestCase):
    def test_identical_frames(self):
        frames = np.stack([np.full((16, 16), 100.0)] * 4)
        r = frame_consistency_proxy(frames)
        self.assertEqual(r["hist_corr_mean"], 1.0)
        self.assertEqual(r["frame_diff_mean"], 0.0)

    def test_inverted_frames_low_corr(self):
        # 注：像素置换（如 255-a）不改变直方图，相关为 1——直方图代理的已知边界；
        # 这里用改分布的二值化帧验低相关（手算：均匀直方图 vs 双峰直方图相关≈0）
        a = np.arange(256, dtype=float).reshape(16, 16)
        frames = np.stack([a, np.where(a > 128, 255.0, 0.0)])
        r = frame_consistency_proxy(frames)
        self.assertLess(r["hist_corr_mean"], 0.5)

    def test_hard_rules_boundary(self):
        # 24fps * 4s = 96 帧 -> duration_ok 边界成立；95 帧 -> 不成立
        good = hard_rule_checks(np.zeros((96, 48, 64)), fps=24.0, expected=EXPECTED)
        self.assertTrue(good["duration_ok"] and good["all_ok"])
        bad = hard_rule_checks(np.zeros((95, 48, 64)), fps=24.0, expected=EXPECTED)
        self.assertFalse(bad["duration_ok"])


class TestDefectDetection(unittest.TestCase):
    def test_good_passes(self):
        ev = evaluate_video(synthetic_video("good"), fps=24.0, expected=EXPECTED)
        self.assertTrue(ev["hard_rules"]["all_ok"])
        self.assertLess(ev["frame_consistency_proxy"]["flicker_index"], 0.15)
        self.assertGreater(ev["frame_consistency_proxy"]["hist_corr_mean"], 0.90)

    def test_flicker_detected(self):
        good = frame_consistency_proxy(synthetic_video("good"))
        fl = frame_consistency_proxy(synthetic_video("flicker"))
        self.assertGreater(fl["flicker_index"], good["flicker_index"] * 3)
        self.assertGreater(fl["flicker_index"], 0.15)

    def test_jump_detected(self):
        from video_eval import block_motion_smoothness
        good = block_motion_smoothness(synthetic_video("good"))
        jump = block_motion_smoothness(synthetic_video("jump"))
        self.assertGreater(jump["jerkiness"], good["jerkiness"])
        # 质心二阶统计主判据：跳变注入应远超平滑基线（演示阈值 2.0px）
        self.assertGreater(jump["subject_centroid_jerk_px"], 2.0)
        self.assertLess(good["subject_centroid_jerk_px"], 2.0)

    def test_short_fails_hard_rule(self):
        ev = evaluate_video(synthetic_video("short"), fps=24.0, expected=EXPECTED)
        self.assertFalse(ev["hard_rules"]["all_ok"])
        self.assertFalse(ev["hard_rules"]["duration_ok"])


class TestBlindAndCriteria(unittest.TestCase):
    def test_blind_randomization_no_leak(self):
        items = [{"pair_key": f"p{i}", "first_group": "G0", "second_group": "G1"}
                 for i in range(20)]
        blind = make_blind_pairs(items, seed=1)
        # 评测人视图不得出现组别标签
        for row in blind["rater_view"]:
            blob = str(row)
            self.assertNotIn("G0", blob)
            self.assertNotIn("G1", blob)
        # 同种子可复现，不同种子左右序应有差异
        b2 = make_blind_pairs(items, seed=2)
        order1 = [k["left_is_first"] for k in blind["key"]]
        order2 = [k["left_is_first"] for k in b2["key"]]
        self.assertNotEqual(order1, order2)
        # key 与 view 配对关系完整
        self.assertEqual(len(blind["key"]), len(blind["rater_view"]))

    def test_win_rate_and_ci(self):
        items = [{"pair_key": f"p{i}", "first_group": "G0", "second_group": "G1"}
                 for i in range(10)]
        blind = make_blind_pairs(items, seed=42)
        choices = []
        for k in blind["key"]:
            winner = "left" if k["left_group"] == "G1" else "right"
            choices.append({"pair_id": k["pair_id"], "winner": winner})
        stats = blind_win_rate(choices, blind["key"], target_group="G1")
        self.assertEqual(stats["win_rate"], 1.0)
        lo, hi = stats["wilson95_ci"]
        self.assertGreater(lo, 0.55)  # 10/10 胜时 CI 下界应高于 0.55
        self.assertLessEqual(hi, 1.0)

    def test_iteration_criteria_boundary(self):
        win = {"win_rate": 0.56}
        lose = {"win_rate": 0.55}  # 判据为 >55% 严格大于
        self.assertTrue(iteration_valid(2, win)["iteration_valid"])
        self.assertFalse(iteration_valid(2, lose)["iteration_valid"])  # 55% 不算过
        self.assertFalse(iteration_valid(1, win)["iteration_valid"])   # 维度不足
        j = iteration_valid(2, lose)
        self.assertIn("hacking", j["verdict"])
        self.assertIn("55%", j["threshold_source"])


if __name__ == "__main__":
    unittest.main()
