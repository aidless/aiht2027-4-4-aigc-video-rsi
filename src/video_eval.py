"""课题 4.4 最小原型（只做评测栈，无 GPU 生成）：对帧序列的确定性指标 + 盲评工具。

口径声明（与 VBench 原指标的差异，接入真模型前必须改名区分）：
- 帧间一致性：VBench 用 CLIP/DINO 帧间相似度。本栈无多模态模型时用
  「相邻帧灰度直方图相关 + 帧差」作代理，命名 frame_consistency_proxy，
  不得与 CLIP 一致性混报。
- 运动平滑度：真光流替身用块运动估计（block-matching，简化版）取逐帧
  平均位移序列，二阶差分统计（jerkiness）作平滑代理；写清近似：
  块估计只在粗网格上搜小范围位移，不等价于稠密光流。
- 文本一致性：仅占位接口（无 VLM 时只做规则校验项：时长/分辨率/帧率合规），
  接口返回 NOT_EVALUATED，不伪造分数。

依赖：仅标准库 + numpy。输入视频帧序列为 numpy 数组 (T,H,W) 灰度或 (T,H,W,C)。
"""

from __future__ import annotations

import math

import numpy as np

# 档案 §2.3 预注册判据（app-agent-cluster.md §2.3 / RESEARCH 深入研究结论节）：
# G1 在 ≥2 个自动维度 + 盲评胜率 >55% 才算迭代有效。55% 为预先写死值。
PREREGISTERED_BLIND_WIN_RATE = 0.55
PREREGISTERED_MIN_AUTO_DIMS = 2
PREREG_SOURCE = "app-agent-cluster.md §2.3 预注册阈值：盲评胜率>55% 且自动维度≥2（先于实验写死）"


def _as_gray(frames: np.ndarray) -> np.ndarray:
    """(T,H,W) 或 (T,H,W,C) → (T,H,W) float32 灰度。"""
    a = np.asarray(frames)
    if a.ndim == 3:
        return a.astype(np.float32)
    if a.ndim == 4:
        return a.astype(np.float32).mean(axis=3)
    raise ValueError(f"帧序列必须是 (T,H,W) 或 (T,H,W,C)，实际 shape={a.shape}")


def frame_consistency_proxy(frames: np.ndarray, n_bins: int = 32) -> dict:
    """相邻帧直方图相关（代理口径，非 CLIP）+ 帧差统计。

    hist_corr: 相邻帧灰度直方图 Pearson 相关均值，越接近 1 越一致。
    flicker  : 闪烁代理——相邻帧均值绝对差的均值相对全帧均值范围的比例，
               大的全局亮度跳变（闪烁缺陷）会显著抬高该值。
    """
    g = _as_gray(frames)
    T = g.shape[0]
    if T < 2:
        return {"hist_corr_mean": 1.0, "frame_diff_mean": 0.0, "flicker_index": 0.0, "n_frames": T}
    corrs, diffs = [], []
    rng = float(g.max() - g.min()) or 1.0
    means = g.reshape(T, -1).mean(axis=1)
    for t in range(T - 1):
        h1, _ = np.histogram(g[t], bins=n_bins, range=(0.0, 255.0))
        h2, _ = np.histogram(g[t + 1], bins=n_bins, range=(0.0, 255.0))
        h1f, h2f = h1.astype(float), h2.astype(float)
        if h1f.std() == 0 or h2f.std() == 0:
            corrs.append(1.0 if np.array_equal(h1f, h2f) else 0.0)
        else:
            corrs.append(float(np.corrcoef(h1f, h2f)[0, 1]))
        diffs.append(float(np.abs(g[t + 1] - g[t]).mean()))
    flicker = float(np.mean(np.abs(np.diff(means))) / rng) if T > 2 else 0.0
    return {
        "hist_corr_mean": round(float(np.mean(corrs)), 6),
        "frame_diff_mean": round(float(np.mean(diffs)), 6),
        "flicker_index": round(flicker, 6),
        "n_frames": T,
        "proxy_note": "直方图相关代理，非 CLIP/DINO 帧一致性",
    }


def block_motion_smoothness(frames: np.ndarray, block: int = 16, search: int = 4) -> dict:
    """块运动估计（光流替身，简化版）→ 逐帧平均位移 → 二阶差分平滑代理。

    方法：把帧切成 block×block 网格块，在下一帧 ±search 像素内搜 SAD 最小位移；
    每对相邻帧取所有块位移的均值向量作为该帧运动量。平滑度 = 位移序列
    二阶差分均值（jerkiness）归一化：越小越平滑。主体跳变会制造突变位移。
    近似边界：仅适用于小位移、纹理块；不等价于 RAFT 稠密光流。
    """
    g = _as_gray(frames)
    T, H, W = g.shape
    if T < 3:
        return {"jerkiness": 0.0, "mean_speed": 0.0, "proxy_note": "帧数<3 不评运动平滑度", "n_frames": T}
    moves = []
    for t in range(T - 1):
        a, b = g[t], g[t + 1]
        vecs = []
        for y in range(0, H - block + 1, block):
            for x in range(0, W - block + 1, block):
                patch = a[y:y + block, x:x + block]
                best, best_xy = None, (0, 0)
                for dy in range(-search, search + 1):
                    for dx in range(-search, search + 1):
                        yy, xx = y + dy, x + dx
                        if yy < 0 or xx < 0 or yy + block > H or xx + block > W:
                            continue
                        sad = float(np.abs(b[yy:yy + block, xx:xx + block] - patch).mean())
                        if best is None or sad < best:
                            best, best_xy = sad, (dy, dx)
                vecs.append(best_xy)
        if vecs:
            moves.append(np.array(vecs, dtype=float).mean(axis=0))
    if len(moves) < 3:
        jerk = 0.0
    else:
        mv = np.stack(moves)
        second = np.abs(np.diff(mv, n=2, axis=0)).mean()
        jerk = float(second)
    speeds = [float(np.hypot(v[0], v[1])) for v in moves]
    # 主体质心二阶统计（帧差二阶统计口径，专检主体跳变注入）：
    # 取亮像素(>150，设帧值为 0-255 尺度)质心序列，二阶差分均值。
    # 平滑正弦运动的质心二阶差分 ~0.1px 量级；随机跳变注入为数十 px。
    cents = []
    for t in range(T):
        mask = g[t] > 150.0
        if mask.sum() >= 10:
            ys, xs = np.nonzero(mask)
            cents.append([float(ys.mean()), float(xs.mean())])
        else:
            cents.append([np.nan, np.nan])
    cents = np.array(cents, dtype=float)
    ok = ~np.isnan(cents).any(axis=1)
    if ok.sum() >= 3:
        c2 = cents[ok]
        cent_jerk = float(np.abs(np.diff(c2, n=2, axis=0)).mean())
    else:
        cent_jerk = 0.0
    return {
        "jerkiness": round(jerk, 6),
        "mean_speed_px_per_frame": round(float(np.mean(speeds)) if speeds else 0.0, 6),
        "smoothness_proxy": round(1.0 / (1.0 + jerk), 6),  # 越接近 1 越平滑
        "subject_centroid_jerk_px": round(cent_jerk, 6),
        "proxy_note": "块运动估计替身，非稠密光流(RAFT)；质心二阶统计仅校准跳变注入，假设 0-255 尺度与亮主体",
        "n_frames": T,
    }


def text_consistency_placeholder(frames: np.ndarray, fps: float, expected: dict) -> dict:
    """文本一致性占位接口：无多模态模型时只做规则校验项，不给伪造分数。"""
    return {
        "status": "NOT_EVALUATED",
        "reason": "无 VLM/CLIP 模型接入；文本-视频对齐分数待真模型，本栈不伪造",
        "rule_checks": hard_rule_checks(frames, fps, expected),
    }


def hard_rule_checks(frames: np.ndarray, fps: float, expected: dict) -> dict:
    """任务级硬规则校验：时长/分辨率/帧率合规（确定性、逐项布尔）。

    expected 形如 {"min_duration_s": 4.0, "min_height": 240, "min_width": 320,
                  "min_fps": 12.0, "max_duration_s": 30.0}
    """
    a = np.asarray(frames)
    if a.ndim not in (3, 4):
        raise ValueError(f"帧序列形状非法: {a.shape}")
    T, H, W = a.shape[0], a.shape[1], a.shape[2]
    duration = T / fps if fps > 0 else 0.0
    checks = {
        "duration_s": round(duration, 6),
        "height": int(H), "width": int(W), "fps": float(fps), "n_frames": int(T),
        "duration_ok": bool(duration >= expected.get("min_duration_s", 0.0)
                            and (expected.get("max_duration_s") is None or duration <= expected["max_duration_s"])),
        "resolution_ok": bool(H >= expected.get("min_height", 0) and W >= expected.get("min_width", 0)),
        "fps_ok": bool(fps >= expected.get("min_fps", 0.0)),
    }
    checks["all_ok"] = bool(checks["duration_ok"] and checks["resolution_ok"] and checks["fps_ok"])
    return checks


def evaluate_video(frames: np.ndarray, fps: float, expected: dict) -> dict:
    """评测栈主入口：确定性指标 + 硬规则 + 文本一致性占位。"""
    return {
        "frame_consistency_proxy": frame_consistency_proxy(frames),
        "motion_smoothness": block_motion_smoothness(frames),
        "hard_rules": hard_rule_checks(frames, fps, expected),
        "text_consistency": text_consistency_placeholder(frames, fps, expected),
    }


# ---------- 合成测试视频生成器（可控缺陷注入，用于校准评测栈检出） ----------
def synthetic_video(kind: str = "good", n_frames: int = 120, height: int = 64, width: int = 96,
                    seed: int = 42) -> np.ndarray:
    """生成可控合成帧序列。

    kind:
    - good: 平滑移动的方块主体（匀速）——应通过一致性/平滑/硬规则
    - flicker: good + 每 3 帧全局亮度翻转——应被 flicker_index 检出
    - jump: 主体位置随机跳变——应被 jerkiness/直方图相关检出
    - short: 帧数不足（忽略 n_frames，固定 6 帧）——应被时长硬规则检出
    """
    rng = np.random.default_rng(seed)
    if kind == "short":
        n_frames = 6
    frames = []
    x, y = 6, height // 2 - 10
    for t in range(n_frames):
        frame = np.full((height, width), 40.0, dtype=np.float32)
        frame[10:14, :] = 200.0  # 背景条纹，便于运动估计
        if kind == "jump":
            x = int(rng.integers(4, width - 24))
            y = int(rng.integers(6, height - 26))
        else:
            # 正弦平滑轨迹（匀变速），主体始终在画内
            x = int(round(width / 2 - 10 + 25 * math.sin(t / 12.0)))
            y = int(round(height / 2 - 10 + 6 * math.sin(t / 7.0)))
        frame[y:y + 20, x:x + 20] = 230.0
        if kind == "flicker" and t % 3 == 0:
            frame = 255.0 - frame * 0.5
        frames.append(frame + rng.normal(0.0, 1.0, size=(height, width)).astype(np.float32))
    return np.stack(frames)


# ---------- 盲评工具：配对比较随机化 + 胜率/置信区间 + 迭代判据 ----------
def make_blind_pairs(items: list[dict], seed: int = 42) -> list[dict]:
    """生成盲评配对表：每对随机左右序，评测人只见 pair_id 与 A/B 位置，不见组别。

    items 每项至少含 pair_key（同提示配对键）。group_key 为真组别（仅存
    evaluator_key 留底，不写进评测人表）。返回 (表给评测人, 留底映射) 的元组结构
    由调用方拆分：此处返回 {"rater_view": [...], "key": [...]}。
    """
    rng = np.random.default_rng(seed)
    rater_view, key = [], []
    for i, it in enumerate(items):
        left_is_first = bool(rng.random() < 0.5)
        pid = f"P{i:03d}"
        rater_view.append({"pair_id": pid, "pair_key": it["pair_key"],
                           "left": "left", "right": "right"})
        key.append({"pair_id": pid, "left_group": it["first_group"] if left_is_first else it["second_group"],
                    "right_group": it["second_group"] if left_is_first else it["first_group"],
                    "left_is_first": left_is_first})
    return {"rater_view": rater_view, "key": key}


def blind_win_rate(choices: list[dict], key: list[dict], target_group: str = "G1") -> dict:
    """由 choices（pair_id→winner 左右）与留底 key 还原胜率，并给 Wilson 95% CI。

    choices 每项 {"pair_id":..., "winner": "left"|"right"|"tie"}。
    胜率分母只计非平局；CI 用 Wilson 二项区间（小样本可用）。
    """
    key_by_id = {k["pair_id"]: k for k in key}
    wins = losses = ties = 0
    for c in choices:
        k = key_by_id.get(c["pair_id"])
        if k is None or c["winner"] == "tie":
            ties += 1
            continue
        winner_group = k["left_group"] if c["winner"] == "left" else k["right_group"]
        if winner_group == target_group:
            wins += 1
        else:
            losses += 1
    n = wins + losses
    rate = wins / n if n else 0.0
    # Wilson 95% CI
    if n == 0:
        lo, hi = 0.0, 1.0
    else:
        z = 1.96
        denom = 1 + z * z / n
        center = (rate + z * z / (2 * n)) / denom
        half = (z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))) / denom
        lo, hi = max(0.0, center - half), min(1.0, center + half)
    return {"target_group": target_group, "wins": wins, "losses": losses, "ties": ties,
            "n_decided": n, "win_rate": round(rate, 6),
            "wilson95_ci": [round(lo, 6), round(hi, 6)]}


def iteration_valid(auto_improved_dims: int, blind: dict,
                    min_dims: int = PREREGISTERED_MIN_AUTO_DIMS,
                    win_threshold: float = PREREGISTERED_BLIND_WIN_RATE) -> dict:
    """预注册迭代有效性判据：自动维度数 >=2 且盲评胜率 >55% 才算有效。

    阈值为档案预注册值（参数位可改但必须显式传参并记录来源）；
    自动涨盲评不涨 → 判指标 hacking。
    """
    rate = blind["win_rate"]
    dims_ok = auto_improved_dims >= min_dims
    blind_ok = rate > win_threshold
    if dims_ok and blind_ok:
        verdict = "迭代有效（预注册判据成立）"
    elif dims_ok and not blind_ok:
        verdict = "指标 hacking：自动涨盲评不涨，证伪「质量提升」"
    elif not dims_ok and blind_ok:
        verdict = "盲评胜但自动维度不足 2 维，判据不成立"
    else:
        verdict = "双不达标，迭代无效"
    return {
        "auto_improved_dims": int(auto_improved_dims),
        "min_dims_required": int(min_dims),
        "blind_win_rate": rate,
        "win_threshold": win_threshold,
        "threshold_source": PREREG_SOURCE,
        "dims_ok": bool(dims_ok), "blind_ok": bool(blind_ok),
        "iteration_valid": bool(dims_ok and blind_ok),
        "verdict": verdict,
    }
