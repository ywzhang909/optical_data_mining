#!/usr/bin/env python
"""小系统试验靶面亮度时序统计工具。

对每次试验目录下抽帧的 JPEG 序列（``frame_<序号>-<秒>ss.jpg``）测量靶面亮度随时间的变化：

  * 自动挑选亮度变化最剧烈的 16×16 分块作为靶面区域
  * 以首段采样中位数为基线，给出起升时刻、峰值时刻与 95% 升幅的截止时刻
  * 尽力推断光斑强度分布（高斯倾向 / 平顶倾向），并给出数值依据

输出（默认 ``data/小系统/试验报告/靶亮度时序统计.csv``，utf-8-sig）。

Usage:
    uv run python -m data_mining.xiaoxitong.brightness
    uv run python -m data_mining.xiaoxitong.brightness --root data/小系统 --refresh
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

FRAME_RE = re.compile(r"frame_\d+-([0-9.]+)ss\.jpg$", re.IGNORECASE)
BLOCK = 16
ROI = 180
MIN_FRAMES = 20
STABLE_AMP = 3.0

CSV_COLUMNS = [
    "试验编号",
    "帧数",
    "采样帧",
    "基线亮度",
    "峰值亮度",
    "起升时刻_s",
    "峰值时刻_s",
    "截止时刻_s",
    "递增时长_s",
    "平台稳定",
    "数据质量",
    "光强分布_推断",
    "光强分布依据",
    "曲线",
]

UNKNOWN_SHAPE = "无法判定"
GAUSS_SHAPE = "高斯倾向"
FLAT_SHAPE = "平顶倾向"
NO_RISE = "未见明显上升"
TOO_FEW = "帧序列不足"
OK = "正常"


@dataclass(frozen=True)
class BrightnessResult:
    exp_id: str
    frames: int
    sampled: int
    base: float
    peak: float
    t_onset: float | None
    t_peak: float | None
    t_cutoff: float | None
    rise: float | None
    stable: bool
    quality: str
    shape: str
    shape_note: str
    curve: tuple[tuple[float, float], ...]


# --------------------------------------------------------------------------- #
# 帧读取与分块
# --------------------------------------------------------------------------- #
def collect_frames(exp_dir: Path) -> list[tuple[float, Path]]:
    """收集帧文件并按视频内秒数排序（序号未补零，字典序不可用）。"""
    frames: list[tuple[float, Path]] = []
    for path in exp_dir.rglob("frame_*ss.jpg"):
        match = FRAME_RE.search(path.name)
        if not match:
            continue
        try:
            seconds = float(match.group(1))
        except ValueError:
            continue
        frames.append((seconds, path))
    frames.sort(key=lambda item: (item[0], str(item[1])))
    return frames


def read_gray(path: Path) -> np.ndarray | None:
    """读取为 8 位灰度数组；失败返回 None。"""
    try:
        with Image.open(path) as image:
            return np.asarray(image.convert("L"), dtype=np.float32)
    except (OSError, ValueError):
        return None


def block_map(arr: np.ndarray) -> np.ndarray | None:
    """裁到 16 的整数倍后按 16×16 分块求均值。"""
    h = arr.shape[0] // BLOCK * BLOCK
    w = arr.shape[1] // BLOCK * BLOCK
    if h <= 0 or w <= 0:
        return None
    cropped = arr[:h, :w]
    return cropped.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(1, 3))


def _curve_point(t: float, value: float) -> tuple[float, float]:
    return round(float(t), 4), round(float(value), 3)


# --------------------------------------------------------------------------- #
# 光斑形状推断
# --------------------------------------------------------------------------- #
def infer_shape(frame_path: Path, by: int, bx: int) -> tuple[str, str]:
    """尽力推断光斑强度分布，返回 (结论, 数值依据)。"""
    arr = read_gray(frame_path)
    if arr is None:
        return UNKNOWN_SHAPE, "帧读取失败，形状不可辨（ratio=-, aspect=-, 饱和 -）"

    h, w = arr.shape
    cy = by * BLOCK + BLOCK // 2
    cx = bx * BLOCK + BLOCK // 2
    y0, y1 = max(0, cy - ROI // 2), min(h, cy + ROI // 2)
    x0, x1 = max(0, cx - ROI // 2), min(w, cx + ROI // 2)
    roi = arr[y0:y1, x0:x1]
    if roi.size == 0:
        return UNKNOWN_SHAPE, "靶面区域越界，形状不可辨（ratio=-, aspect=-, 饱和 -）"

    top = float(roi.max())
    p20 = float(np.percentile(roi, 20.0))
    saturated = float((roi >= 250.0).mean())
    # 只按“饱和像素占比”判定，而不是单个像素封顶：轻微过曝的靶心仍保留可用的陡峭度信息。
    if saturated > 0.02:
        return UNKNOWN_SHAPE, f"靶面饱和，形状不可辨（ratio=-, aspect=-, 饱和 {saturated:.1%}）"

    spread = top - p20
    if spread <= 1.0:
        return UNKNOWN_SHAPE, f"靶面过暗，形状不可辨（ratio=-, aspect=-, 饱和 {saturated:.1%}）"

    norm = (roi - p20) / spread
    core = int((norm >= 0.8).sum())
    halo = int((norm >= 0.2).sum())
    ratio = core / max(halo, 1)

    ys, xs = np.nonzero(norm >= 0.2)
    if ys.size:
        height = float(np.ptp(ys)) + 1.0
        width = float(np.ptp(xs)) + 1.0
        aspect = max(height, width) / max(min(height, width), 1.0)
    else:
        aspect = 0.0

    evidence = f"ratio={ratio:.2f}, aspect={aspect:.1f}, 饱和 {saturated:.1%}"
    if aspect > 2.5:
        return UNKNOWN_SHAPE, f"光斑被湍流拉伸（{evidence}）"
    if ratio > 0.35:
        return FLAT_SHAPE, evidence
    if ratio < 0.15:
        return GAUSS_SHAPE, evidence
    return UNKNOWN_SHAPE, f"介于高斯与平顶之间（{evidence}）"


# --------------------------------------------------------------------------- #
# 单次试验测量
# --------------------------------------------------------------------------- #
def measure(exp_dir: Path, *, sample_limit: int = 160) -> BrightnessResult | None:
    """测量单个试验目录的靶面亮度时序；无帧文件或无法解码时返回 None。"""
    exp_dir = Path(exp_dir)
    frames = collect_frames(exp_dir)
    if not frames:
        return None

    total = len(frames)
    if total < MIN_FRAMES:
        return BrightnessResult(
            exp_id=exp_dir.name,
            frames=total,
            sampled=0,
            base=0.0,
            peak=0.0,
            t_onset=None,
            t_peak=None,
            t_cutoff=None,
            rise=None,
            stable=False,
            quality=TOO_FEW,
            shape=UNKNOWN_SHAPE,
            shape_note="帧数不足，形状无法判定",
            curve=(),
        )

    count = min(max(3, int(sample_limit)), total)
    picks = np.unique(np.linspace(0, total - 1, count).round().astype(int))

    kept_t: list[float] = []
    kept_paths: list[Path] = []
    kept_maps: list[np.ndarray] = []
    for index in picks:
        seconds, path = frames[int(index)]
        arr = read_gray(path)
        mapping = None if arr is None else block_map(arr)
        if mapping is None:
            continue
        kept_t.append(seconds)
        kept_paths.append(path)
        kept_maps.append(mapping)

    if len(kept_maps) < 3:
        return BrightnessResult(
            exp_id=exp_dir.name,
            frames=total,
            sampled=len(kept_maps),
            base=0.0,
            peak=0.0,
            t_onset=None,
            t_peak=None,
            t_cutoff=None,
            rise=None,
            stable=False,
            quality=TOO_FEW,
            shape=UNKNOWN_SHAPE,
            shape_note="可用帧不足，形状无法判定",
            curve=(),
        )

    rows = min(mapping.shape[0] for mapping in kept_maps)
    cols = min(mapping.shape[1] for mapping in kept_maps)
    maps = np.stack([mapping[:rows, :cols] for mapping in kept_maps])
    times = np.asarray(kept_t, dtype=float)
    n = maps.shape[0]

    low = maps.min(axis=0)
    high = maps.max(axis=0)
    spans = high - low
    mask = (low < 150.0) & (high > 170.0)
    pool = np.where(mask, spans, -np.inf) if mask.any() else spans
    by, bx = np.unravel_index(int(np.argmax(pool)), spans.shape)

    series = maps[:, int(by), int(bx)].astype(float)
    head = min(n, max(3, n // 8))
    base = float(np.median(series[:head]))
    peak = float(series.max())
    peak_idx = int(np.argmax(series))
    amp = peak - base
    curve = tuple(_curve_point(t, v) for t, v in zip(times, series, strict=True))

    noise = 1.0
    window = min(n, max(5, n // 5))
    if window >= 2:
        diffs = np.abs(np.diff(series[:window]))
        if diffs.size:
            estimate = float(np.median(diffs))
            noise = estimate if estimate > 0 else 1.0

    threshold = base + max(3.0 * noise, 2.0)
    above = np.nonzero(series > threshold)[0]
    onset_idx = int(above[0]) if above.size else None

    if onset_idx is None or amp <= STABLE_AMP:
        return BrightnessResult(
            exp_id=exp_dir.name,
            frames=total,
            sampled=n,
            base=base,
            peak=peak,
            t_onset=None,
            t_peak=float(times[peak_idx]),
            t_cutoff=None,
            rise=None,
            stable=False,
            quality=NO_RISE,
            shape=UNKNOWN_SHAPE,
            shape_note=f"未见明显上升，形状无法判定（基线 {base:.1f}, 峰值 {peak:.1f}）",
            curve=curve,
        )

    target = base + 0.95 * amp
    reached = np.nonzero(series[onset_idx:] >= target)[0]
    cutoff_idx = onset_idx + int(reached[0]) if reached.size else peak_idx

    band_low, band_high = base + 0.2 * amp, base + 0.7 * amp
    in_band = [i for i in range(onset_idx, n) if band_low <= series[i] <= band_high]
    shape_idx = in_band[0] if in_band else onset_idx
    shape, note = infer_shape(kept_paths[shape_idx], int(by), int(bx))

    t_onset = float(times[onset_idx])
    t_cutoff = float(times[cutoff_idx])
    return BrightnessResult(
        exp_id=exp_dir.name,
        frames=total,
        sampled=n,
        base=base,
        peak=peak,
        t_onset=t_onset,
        t_peak=float(times[peak_idx]),
        t_cutoff=t_cutoff,
        rise=t_cutoff - t_onset,
        stable=cutoff_idx < peak_idx,
        quality=OK,
        shape=shape,
        shape_note=note,
        curve=curve,
    )


# --------------------------------------------------------------------------- #
# 平铺输出
# --------------------------------------------------------------------------- #
def curve_text(curve: Sequence[tuple[float, float]]) -> str:
    """曲线序列化为 ``t:value;...``。"""
    return ";".join(f"{t:g}:{v:g}" for t, v in curve)


def parse_curve(text: object) -> tuple[tuple[float, float], ...]:
    """``t:value;...`` 反序列化，忽略坏点。"""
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


def _optional(value: float | None, digits: int = 3) -> float | str:
    return "" if value is None else round(float(value), digits)


def to_row(result: BrightnessResult) -> dict[str, object]:
    """转换为 CSV/JSON 友好的平铺字典。"""
    return {
        "试验编号": result.exp_id,
        "帧数": result.frames,
        "采样帧": result.sampled,
        "基线亮度": round(float(result.base), 2),
        "峰值亮度": round(float(result.peak), 2),
        "起升时刻_s": _optional(result.t_onset),
        "峰值时刻_s": _optional(result.t_peak),
        "截止时刻_s": _optional(result.t_cutoff),
        "递增时长_s": _optional(result.rise),
        "平台稳定": "是" if result.stable else "否",
        "数据质量": result.quality,
        "光强分布_推断": result.shape,
        "光强分布依据": result.shape_note,
        "曲线": curve_text(result.curve),
    }


def _as_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def from_row(row: dict[str, object]) -> BrightnessResult:
    """从平铺字典还原结果（缓存读取用）。"""
    return BrightnessResult(
        exp_id=str(row.get("试验编号", "")),
        frames=int(row.get("帧数", 0) or 0),
        sampled=int(row.get("采样帧", 0) or 0),
        base=float(row.get("基线亮度") or 0.0),
        peak=float(row.get("峰值亮度") or 0.0),
        t_onset=_as_float(row.get("起升时刻_s")),
        t_peak=_as_float(row.get("峰值时刻_s")),
        t_cutoff=_as_float(row.get("截止时刻_s")),
        rise=_as_float(row.get("递增时长_s")),
        stable=str(row.get("平台稳定", "")) == "是",
        quality=str(row.get("数据质量", "")),
        shape=str(row.get("光强分布_推断", UNKNOWN_SHAPE)),
        shape_note=str(row.get("光强分布依据", "")),
        curve=parse_curve(row.get("曲线")),
    )


def to_report_row(result: BrightnessResult) -> dict[str, object]:
    """转换成交互报告使用的英文键记录（与 ``html.parameter_report`` 对齐）。"""
    return {
        "exp_id": result.exp_id,
        "shape": result.shape,
        "rise": result.rise,
        "t_cutoff": result.t_cutoff,
        "quality": result.quality,
    }


def write_csv(results: list[BrightnessResult], path: Path) -> Path:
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
def fingerprint(exp_dir: Path, sample_limit: int) -> list[object] | None:
    """帧数、首末帧时间戳/大小与采样上限构成的指纹；无帧返回 None。"""
    frames = collect_frames(exp_dir)
    if not frames:
        return None
    try:
        head = frames[0][1].stat()
        tail = frames[-1][1].stat()
    except OSError:
        return None
    return [len(frames), head.st_mtime_ns, tail.st_mtime_ns, tail.st_size, int(sample_limit)]


def load_cache(path: Path, exp_dir: Path, sample_limit: int) -> BrightnessResult | None:
    """指纹一致（或帧已不存在）时返回缓存结果；任何异常都当作未命中。"""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        stored = payload.get("fingerprint")
        current = fingerprint(exp_dir, sample_limit)
        if current is not None and list(current) != list(stored or []):
            return None
        row = payload.get("row")
        if not isinstance(row, dict):
            return None
        return from_row(row)
    except (OSError, ValueError, TypeError, KeyError):
        return None


def save_cache(path: Path, exp_dir: Path, sample_limit: int, result: BrightnessResult) -> None:
    """写入缓存；失败不影响主流程。"""
    try:
        payload = {"fingerprint": fingerprint(exp_dir, sample_limit), "row": to_row(result)}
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
    sample_limit: int = 160,
) -> list[BrightnessResult]:
    """批量测量试验对象（需带 ``.path`` 与 ``.exp_id``）。"""
    cache_dir = Path(cache_dir)
    results: list[BrightnessResult] = []
    for experiment in experiments:
        exp_id = str(getattr(experiment, "exp_id", ""))
        exp_dir = Path(experiment.path)
        cache_path = cache_dir / f"v1_{exp_id}.json"

        if not refresh:
            cached = load_cache(cache_path, exp_dir, sample_limit)
            if cached is not None:
                results.append(replace(cached, exp_id=exp_id or cached.exp_id))
                continue

        result = measure(exp_dir, sample_limit=sample_limit)
        if result is None:
            continue
        result = replace(result, exp_id=exp_id or result.exp_id)
        save_cache(cache_path, exp_dir, sample_limit, result)
        results.append(result)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="小系统试验靶亮度时序统计")
    parser.add_argument("--root", type=Path, default=Path("data/小系统"), help="数据根目录（默认 data/小系统）")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/小系统/试验报告/靶亮度时序统计.csv"),
        help="输出 CSV（默认 data/小系统/试验报告/靶亮度时序统计.csv）",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/小系统/试验报告/.cache/brightness"),
        help="缓存目录（默认 data/小系统/试验报告/.cache/brightness）",
    )
    parser.add_argument("--refresh", action="store_true", help="忽略缓存重新测量")
    parser.add_argument("--limit", type=int, default=160, help="单次试验最多采样帧数（默认 160）")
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

    results = build(experiments, cache_dir, refresh=args.refresh, sample_limit=args.limit)
    csv_path = write_csv(results, out_path)

    print(f"experiments={len(experiments)}")
    print(f"measured={len(results)}")
    print(f"csv={csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
