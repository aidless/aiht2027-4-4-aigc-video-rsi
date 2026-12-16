"""课题 4.4 评测栈校准演示：对合成好/坏样例跑确定性指标，演示缺陷检出。

落盘 results/demo.json。标注：「评测栈校准演示，非生成模型实测；
单条生成耗时未核实」（无 GPU 生成，本栈不测生成墙钟）。
运行（仓根目录）：python3 scripts/run_demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from video_eval import (  # noqa: E402
    blind_win_rate,
    evaluate_video,
    iteration_valid,
    make_blind_pairs,
    synthetic_video,
)

EXPECTED = {"min_duration_s": 4.0, "max_duration_s": 30.0, "min_height": 48,
            "min_width": 64, "min_fps": 12.0}
FPS = 24.0

DETECTION_CRITERIA = {
    "flicker_defect": "flicker_index > 0.15 判闪烁缺陷",
    "jump_defect": "subject_centroid_jerk_px > 2.0 且 flicker_index<=0.15 判主体跳变（块运动 jerk 仅作辅证，实测 good 0.75/jump 0.95 对比弱）",
    "short_defect": "hard_rules.all_ok == False（时长不足）判硬规则违规",
}


def detect(eval_out: dict) -> dict:
    fc = eval_out["frame_consistency_proxy"]
    mo = eval_out["motion_smoothness"]
    rules = eval_out["hard_rules"]
    return {
        "flicker_detected": bool(fc["flicker_index"] > 0.15),
        "jump_detected": bool(mo.get("subject_centroid_jerk_px", 0.0) > 2.0 and fc["flicker_index"] <= 0.15),
        "hard_rule_failed": bool(not rules["all_ok"]),
    }


def main() -> int:
    samples = {}
    detections = {}
    for kind in ("good", "flicker", "jump", "short"):
        frames = synthetic_video(kind=kind)
        ev = evaluate_video(frames, fps=FPS, expected=EXPECTED)
        samples[kind] = ev
        detections[kind] = detect(ev)

    # 盲评演示：10 对，主观上 G1（迭代后）赢 7、对 G0 赢 2、平 1（合成演示，非真人盲评）
    items = [{"pair_key": f"prompt-{i}", "first_group": "G0", "second_group": "G1"}
             for i in range(10)]
    blind = make_blind_pairs(items, seed=42)
    key_by_id = {k["pair_id"]: k for k in blind["key"]}
    winners = ["G1"] * 7 + ["G0"] * 2 + ["tie"]
    choices = []
    for i, w in enumerate(winners):
        pid = f"P{i:03d}"
        k = key_by_id[pid]
        if w == "tie":
            choices.append({"pair_id": pid, "winner": "tie"})
        else:
            choices.append({"pair_id": pid,
                            "winner": "left" if k["left_group"] == w else "right"})
    blind_stats = blind_win_rate(choices, blind["key"], target_group="G1")
    # 演示判据：假设自动维度改善 2 维（演示传参，非实测结论）
    iter_judge = iteration_valid(auto_improved_dims=2, blind=blind_stats)

    result = {
        "topic": "4.4",
        "scope": "评测栈校准演示，非生成模型实测；单条生成耗时未核实",
        "warning": "合成样例仅校准评测栈检出能力；自动指标为代理口径（直方图相关/块运动），非 VBench CLIP/RAFT 原指标",
        "expected_rules": EXPECTED,
        "fps_assumed": FPS,
        "detection_criteria": DETECTION_CRITERIA,
        "samples": samples,
        "detections": detections,
        "calibration_summary": {
            "good_passes_all": bool(not any(detections["good"].values())),
            "flicker_detected": detections["flicker"]["flicker_detected"],
            "jump_detected": detections["jump"]["jump_detected"],
            "short_hard_rule_failed": detections["short"]["hard_rule_failed"],
        },
        "blind_demo": {
            "note": "合成演示答卷（G1 7胜/G0 2胜/1平），非真人盲评实测",
            "rater_view_example": blind["rater_view"][:2],
            "stats": blind_stats,
            "iteration_judgement_demo": iter_judge,
        },
    }

    out_path = REPO_ROOT / "results" / "demo.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("评测栈校准演示（合成样例），结果落盘:", out_path)
    for kind in samples:
        d = detections[kind]
        print(f"  {kind}: flicker={d['flicker_detected']} jump={d['jump_detected']} "
              f"hard_rule_failed={d['hard_rule_failed']} "
              f"hist_corr={samples[kind]['frame_consistency_proxy']['hist_corr_mean']} "
              f"flicker_idx={samples[kind]['frame_consistency_proxy']['flicker_index']} "
              f"jerk={samples[kind]['motion_smoothness']['jerkiness']}")
    print(f"  盲评演示胜率 G1={blind_stats['win_rate']} CI={blind_stats['wilson95_ci']} "
          f"判据: {iter_judge['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
