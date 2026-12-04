#!/usr/bin/env python
"""小系统试验靶板仪 ``.dat`` 功率指标统计工具。

靶板仪把每一帧保存为一条一维光斑剖面：``.dat`` 是 little-endian ``uint16``
二维数组，每行固定 2048 像素，行数即帧数（帧号就是厂商软件横轴）。本模块把
剖面相对背景的净信号累加成“相对功率”时序，并给出平台期与光斑几何指标：

  * 起升帧 / 截止帧：以首段中位数为基线、99 分位为上限，取半高处作为阈值
  * 平台相对功率、峰值相对密度、功率波动 CV、平台稳定判定
  * 光束半径（二阶矩）与质心位置 / 质心抖动（窗口内逐帧质心）
  * 起升沿、下降沿（10%/90% 电平线性插值到小数帧）与平台衰减比

输出（默认 ``data/小系统/试验报告/靶板功率统计.csv``，utf-8-sig）。

Usage:
    uv run python -m data_mining.xiaoxitong.target_power
    uv run python -m data_mining.xiaoxitong.target_power --root data/小系统 --refresh
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

# 每帧像素数（厂家固定格式）
WIDTH = 2048
# 少于此帧数无法判定平台，直接跳过
MIN_FRAMES = 20
# 5 点等权滑动平均
SMOOTH_POINTS = 5
# 平台最少帧数（阈值判定与衰减比共用）
MIN_PLATEAU = 50
# 平台稳定阈值
STABLE_CV = 0.10
# 波动过大阈值
UNSTABLE_CV = 0.30
# 曲线最多抽样点数
CURVE_POINTS = 200
# 质心抖动统计窗口半宽（像素）
JITTER_WINDOW = 80
# 起升沿向前搜索的帧数
RISE_SEARCH = 200

CSV_COLUMNS = [
    "试验编号",
    "帧数",
    "起升帧",
    "截止帧",
    "平台相对功率",
    "峰值相对密度",
    "功率波动_CV",
    "光束半径_px",
    "质心位置_px",
    "质心抖动_px",
    "起升沿_帧",
    "下降沿_帧",
    "平台衰减比",
    "平台稳定",
    "数据质量",
    "曲线",
]

NO_PLATEAU = "未见明显平台"
BIG_FLUCTUATION = "功率波动大"
OK = "正常"


@dataclass(frozen=True)
class TargetPowerResult:
    exp_id: str
    frames: int
    onset: int | None
    cutoff: int | None
    plateau: float | None
    peak_density: float | None
    cv: float | None
    radius_px: float | None
    centroid_px: float | None
    jitter_px: float | None
    rise: float | None
    fall: float | None
    decay: float | None
    stable: bool
    quality: str
    curve: tuple[tuple[float, float], ...]


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _sample_curve(power: np.ndarray) -> tuple[tuple[float, float], ...]:
    """等距抽样最多 ``CURVE_POINTS`` 个 ``(帧号, 功率)``。"""
    total = int(power.size)
    count = min(CURVE_POINTS, total)
    picks = np.unique(np.linspace(0, total - 1, count).round().astype(int))
    return tuple((float(index), round(float(power[index]), 1)) for index in picks)


def _lerp_frame(i0: int, i1: int, v0: float, v1: float, level: float) -> float:
    """在两个相邻帧之间线性插值到 ``level`` 电平的（小数）帧号。"""
    if v1 == v0:
        return float(i1)
    frac = (level - v0) / (v1 - v0)
    frac = min(max(frac, 0.0), 1.0)
    return float(i0) + frac * float(i1 - i0)


def _rise_edge(values: np.ndarray, level: float, start: int) -> float | None:
    """从 ``start`` 向后找首个升到 ``level`` 的帧，返回插值帧号；否返回 None。"""
    total = int(values.size)
    for index in range(max(int(start), 1), total):
        if values[index] >= level:
            previous = index - 1
            if values[previous] < level:
                return _lerp_frame(previous, index, float(values[previous]), float(values[index]), level)
            return float(index)
    return None


def _fall_edge(values: np.ndarray, level: float, start: int) -> float | None:
    """从 ``start`` 向后找首个降到 ``level`` 的帧，返回插值帧号；否返回 None。"""
    total = int(values.size)
    for index in range(max(int(start), 1), total):
        if values[index] <= level:
            previous = index - 1
            if values[previous] > level:
                return _lerp_frame(previous, index, float(values[previous]), float(values[index]), level)
            return float(index)
    return None


def _empty(exp_id: str, frames: int, curve: tuple[tuple[float, float], ...]) -> TargetPowerResult:
    """无平台时的占位结果（保留曲线便于人工复核）。"""
    return TargetPowerResult(
        exp_id=exp_id,
        frames=frames,
        onset=None,
        cutoff=None,
        plateau=None,
        peak_density=None,
        cv=None,
        radius_px=None,
        centroid_px=None,
        jitter_px=None,
        rise=None,
        fall=None,
        decay=None,
        stable=False,
        quality=NO_PLATEAU,
        curve=curve,
    )


# --------------------------------------------------------------------------- #
# 单文件测量
# --------------------------------------------------------------------------- #
def measure(dat_path: Path) -> TargetPowerResult | None:
    """测量单个靶板仪 ``.dat``；格式不符或帧数不足返回 None。"""
    dat_path = Path(dat_path)
    try:
        raw = np.fromfile(dat_path, dtype="<u2")
    except OSError:
        return None
    if raw.size == 0 or raw.size % WIDTH != 0:
        return None
    frames = int(raw.size) // WIDTH
    if frames < MIN_FRAMES:
        return None

    exp_id = dat_path.parent.name
    a = raw.reshape(frames, WIDTH).astype(np.float32)
    head = max(MIN_FRAMES, frames // 20)
    baseline = np.median(a[:head], axis=0)
    diff = np.clip(a - baseline, 0.0, None)
    power = diff.sum(axis=1, dtype=np.float64)
    kernel = np.ones(SMOOTH_POINTS, dtype=np.float64) / SMOOTH_POINTS
    smooth = np.convolve(power, kernel, mode="same")
    curve = _sample_curve(power)

    lo = float(np.median(smooth[: max(1, frames // 10)]))
    hi = float(np.percentile(smooth, 99.0))
    thr = lo + 0.5 * (hi - lo)
    above = np.nonzero(smooth > thr)[0]
    if above.size == 0:
        return _empty(exp_id, frames, curve)
    onset = int(above[0])
    cutoff = int(above[-1])
    if cutoff - onset + 1 < MIN_PLATEAU:
        return _empty(exp_id, frames, curve)

    plateau_power = power[onset : cutoff + 1]
    plateau_diff = diff[onset : cutoff + 1]
    plateau = float(np.median(plateau_power))
    peak_density = float(np.median(plateau_diff.max(axis=1)))
    cv = float(np.std(plateau_power) / plateau) if plateau > 0 else None

    xs = np.arange(WIDTH, dtype=np.float64)
    prof = plateau_diff.mean(axis=0).astype(np.float64)
    total = float(prof.sum())
    if total > 0:
        centroid = float((xs * prof).sum() / total)
        radius = float(np.sqrt((prof * (xs - centroid) ** 2).sum() / total))
    else:
        centroid = None
        radius = None

    if prof.size and total > 0:
        main = int(np.argmax(prof))
        low = max(0, main - JITTER_WINDOW)
        high = min(WIDTH, main + JITTER_WINDOW + 1)
        window = plateau_diff[:, low:high].astype(np.float64)
        window_x = xs[low:high]
        totals = window.sum(axis=1)
        valid = totals > 0
        if valid.any():
            centers = (window[valid] * window_x).sum(axis=1) / totals[valid]
            jitter = float(np.std(centers))
            centroid_px = float(np.median(centers))
        else:
            jitter = None
            centroid_px = None
    else:
        jitter = None
        centroid_px = None

    low_level = lo + 0.1 * (plateau - lo)
    high_level = lo + 0.9 * (plateau - lo)

    rise: float | None = None
    rise_start = _rise_edge(smooth, low_level, max(0, onset - RISE_SEARCH))
    if rise_start is not None:
        rise_end = _rise_edge(smooth, high_level, int(rise_start))
        if rise_end is not None and rise_end > rise_start:
            rise = round(rise_end - rise_start, 1)

    fall: float | None = None
    fall_high = _fall_edge(smooth, high_level, cutoff)
    if fall_high is not None:
        fall_low = _fall_edge(smooth, low_level, int(fall_high))
        if fall_low is not None and fall_low > fall_high:
            fall = round(fall_low - fall_high, 1)

    span = cutoff - onset + 1
    decay: float | None = None
    if span >= MIN_PLATEAU:
        part = max(1, span // 5)
        start_med = float(np.median(plateau_power[:part]))
        tail_med = float(np.median(plateau_power[-part:]))
        if start_med > 0:
            decay = round(tail_med / start_med, 3)

    if cv is None:
        quality = NO_PLATEAU
    elif cv >= UNSTABLE_CV:
        quality = BIG_FLUCTUATION
    else:
        quality = OK

    return TargetPowerResult(
        exp_id=exp_id,
        frames=frames,
        onset=onset,
        cutoff=cutoff,
        plateau=plateau,
        peak_density=peak_density,
        cv=cv,
        radius_px=radius,
        centroid_px=centroid_px,
        jitter_px=jitter,
        rise=rise,
        fall=fall,
        decay=decay,
        stable=cv is not None and cv < STABLE_CV,
        quality=quality,
        curve=curve,
    )


# --------------------------------------------------------------------------- #
# 平铺输出
# --------------------------------------------------------------------------- #
def curve_text(curve: Sequence[tuple[float, float]]) -> str:
    """曲线序列化为 ``帧:功率;...``。"""
    return ";".join(f"{frame:g}:{value:g}" for frame, value in curve)


def parse_curve(text: object) -> tuple[tuple[float, float], ...]:
    """``帧:功率;...`` 反序列化，忽略坏点。"""
    points: list[tuple[float, float]] = []
    for chunk in str(text or "").split(";"):
        if ":" not in chunk:
            continue
        left, right = chunk.split(":", 1)
        try:
            points.append((float(left), float(right)))
        except ValueError:
            continue
    return tuple(points)


def _optional(value: float | None, digits: int = 2) -> float | str:
    return "" if value is None else round(float(value), digits)


def to_row(result: TargetPowerResult) -> dict[str, object]:
    """转换为 CSV/JSON 友好的平铺字典。"""
    return {
        "试验编号": result.exp_id,
        "帧数": result.frames,
        "起升帧": "" if result.onset is None else int(result.onset),
        "截止帧": "" if result.cutoff is None else int(result.cutoff),
        "平台相对功率": _optional(result.plateau, 2),
        "峰值相对密度": _optional(result.peak_density, 2),
        "功率波动_CV": _optional(result.cv, 4),
        "光束半径_px": _optional(result.radius_px, 2),
        "质心位置_px": _optional(result.centroid_px, 2),
        "质心抖动_px": _optional(result.jitter_px, 2),
        "起升沿_帧": _optional(result.rise, 1),
        "下降沿_帧": _optional(result.fall, 1),
        "平台衰减比": _optional(result.decay, 3),
        "平台稳定": "是" if result.stable else "否",
        "数据质量": result.quality,
        "曲线": curve_text(result.curve),
    }


def _as_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: object) -> int | None:
    parsed = _as_float(value)
    return None if parsed is None else int(round(parsed))


def from_row(row: dict[str, object]) -> TargetPowerResult:
    """从平铺字典还原结果（缓存读取用）。"""
    return TargetPowerResult(
        exp_id=str(row.get("试验编号", "")),
        frames=int(row.get("帧数", 0) or 0),
        onset=_as_int(row.get("起升帧")),
        cutoff=_as_int(row.get("截止帧")),
        plateau=_as_float(row.get("平台相对功率")),
        peak_density=_as_float(row.get("峰值相对密度")),
        cv=_as_float(row.get("功率波动_CV")),
        radius_px=_as_float(row.get("光束半径_px")),
        centroid_px=_as_float(row.get("质心位置_px")),
        jitter_px=_as_float(row.get("质心抖动_px")),
        rise=_as_float(row.get("起升沿_帧")),
        fall=_as_float(row.get("下降沿_帧")),
        decay=_as_float(row.get("平台衰减比")),
        stable=str(row.get("平台稳定", "")) == "是",
        quality=str(row.get("数据质量", NO_PLATEAU)),
        curve=parse_curve(row.get("曲线")),
    )


def to_report_row(result: TargetPowerResult) -> dict[str, object]:
    """转换成交互报告使用的英文键记录（与 ``html.target_power_report`` 对齐）。"""
    return {
        "id": result.exp_id,
        "plateau": result.plateau,
        "peak_density": result.peak_density,
        "cv": result.cv,
        "radius": result.radius_px,
        "jitter": result.jitter_px,
        "rise": result.rise,
        "fall": result.fall,
        "decay": result.decay,
        "frames": result.frames,
        "quality": result.quality,
    }


def write_csv(results: list[TargetPowerResult], path: Path) -> Path:
    """写出统计表（utf-8-sig），返回实际路径。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for result in results:
            writer.writerow(to_row(result))
    return path


# --------------------------------------------------------------------------- #
# 缓存
# --------------------------------------------------------------------------- #
def find_dat(exp_dir: Path) -> Path | None:
    """递归查找试验目录下第一个 ``.dat``（按路径排序，保证确定性）。"""
    paths = sorted(Path(exp_dir).rglob("*.dat"))
    return paths[0] if paths else None


def fingerprint(dat_path: Path | None) -> list[object] | None:
    """文件名、字节数、修改时间构成的指纹；无文件返回 None。"""
    if dat_path is None:
        return None
    try:
        stat = Path(dat_path).stat()
    except OSError:
        return None
    return [Path(dat_path).name, int(stat.st_size), int(stat.st_mtime_ns)]


def load_cache(path: Path, dat_path: Path | None) -> TargetPowerResult | None:
    """指纹一致（或数据文件已不存在）时返回缓存结果；异常当作未命中。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        stored = payload.get("fingerprint")
        current = fingerprint(dat_path)
        if current is not None and list(current) != list(stored or []):
            return None
        row = payload.get("row")
        if not isinstance(row, dict):
            return None
        return from_row(row)
    except (OSError, ValueError, TypeError, KeyError):
        return None


def save_cache(path: Path, dat_path: Path, result: TargetPowerResult) -> None:
    """写入缓存；失败不影响主流程。"""
    try:
        payload = {"fingerprint": fingerprint(dat_path), "row": to_row(result)}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except (OSError, TypeError, ValueError):
        return


# --------------------------------------------------------------------------- #
# 批量入口
# --------------------------------------------------------------------------- #
def build(
    experiments: Sequence[object],
    cache_dir: Path,
    *,
    refresh: bool = False,
) -> list[TargetPowerResult]:
    """批量测量试验对象（需带 ``.path`` 与 ``.exp_id``）。"""
    cache_dir = Path(cache_dir)
    results: list[TargetPowerResult] = []
    for experiment in experiments:
        exp_id = str(getattr(experiment, "exp_id", ""))
        exp_dir = Path(experiment.path)
        cache_path = cache_dir / f"v1_{exp_id}.json"
        dat_path = find_dat(exp_dir)

        if not refresh:
            cached = load_cache(cache_path, dat_path)
            if cached is not None:
                results.append(replace(cached, exp_id=exp_id or cached.exp_id))
                continue

        if dat_path is None:
            continue
        result = measure(dat_path)
        if result is None:
            continue
        result = replace(result, exp_id=exp_id or result.exp_id)
        save_cache(cache_path, dat_path, result)
        results.append(result)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="小系统试验靶板仪功率指标统计")
    parser.add_argument("--root", type=Path, default=Path("data/小系统"), help="数据根目录（默认 data/小系统）")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/小系统/试验报告/靶板功率统计.csv"),
        help="输出 CSV（默认 data/小系统/试验报告/靶板功率统计.csv）",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/小系统/试验报告/.cache/target_power"),
        help="缓存目录（默认 data/小系统/试验报告/.cache/target_power）",
    )
    parser.add_argument("--refresh", action="store_true", help="忽略缓存重新测量")
    args = parser.parse_args(argv)

    from . import report as base

    root = args.root.resolve()
    out_path = args.out.resolve()
    cache_dir = args.cache_dir.resolve()
    if not root.is_dir():
        parser.error(f"数据根目录不存在：{root}")

    experiments = base.build_experiments(root)
    if not experiments:
        print(f"未找到试验目录：{root}")
        return 1

    results = build(experiments, cache_dir, refresh=args.refresh)
    csv_path = write_csv(results, out_path)

    print(f"experiments={len(experiments)}")
    print(f"measured={len(results)}")
    print(f"csv={csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
