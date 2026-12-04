"""``data_mining.xiaoxitong.brightness`` 的合成帧测试。"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from data_mining.xiaoxitong import brightness

WIDTH, HEIGHT = 128, 96
BOX = (48, 24, 80, 40)  # 固定靶面矩形：x0, y0, x1, y1
STABLE_INDEX = brightness.CSV_COLUMNS.index("平台稳定")
ONSET_INDEX = brightness.CSV_COLUMNS.index("起升时刻_s")


def make_frame(path: Path, rect: int | None, background: int = 80) -> None:
    """生成一帧灰度图：背景 + 固定位置矩形。"""
    data = np.full((HEIGHT, WIDTH), background, dtype=np.uint8)
    if rect is not None:
        x0, y0, x1, y1 = BOX
        data[y0:y1, x0:x1] = rect
    Image.fromarray(data).save(path, format="JPEG", quality=95)


def write_frames(root: Path, values: list[int | None]) -> None:
    """按 0.04 s 间隔写出 frame_<i>-<t>ss.jpg。"""
    root.mkdir(parents=True, exist_ok=True)
    for index, value in enumerate(values):
        make_frame(root / f"frame_{index}-{index * 0.04:.2f}ss.jpg", value)


def rise_values(count: int = 40) -> list[int | None]:
    """前 10 帧无靶面，之后 180 线性增到 240 并保持。"""
    values: list[int | None] = [None] * 10
    for index in range(10, count):
        step = min(index - 10, 10)
        values.append(180 + 6 * step)
    return values


def test_rise_curve(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp" / "capture"
    write_frames(exp_dir, rise_values())

    result = brightness.measure(exp_dir)
    assert result is not None
    assert result.quality == "正常"
    assert result.frames == 40
    assert result.t_onset is not None
    assert 0.35 <= result.t_onset <= 0.65
    assert result.t_cutoff is not None
    assert result.t_cutoff > result.t_onset
    assert result.rise is not None
    assert result.rise > 0
    assert result.stable is True
    assert result.shape in {"高斯倾向", "平顶倾向", "无法判定"}
    assert "ratio=" in result.shape_note
    assert 0 < len(result.curve) <= 160


def test_flat_sequence(tmp_path: Path) -> None:
    exp_dir = tmp_path / "flat"
    write_frames(exp_dir, [180] * 30)

    result = brightness.measure(exp_dir)
    assert result is not None
    assert result.quality == "未见明显上升"
    assert result.rise is None
    assert result.t_onset is None
    assert result.shape == "无法判定"


def write_spot(path: Path, mode: str) -> None:
    """写出靶面形状测试帧：高斯、平顶、过曝三种。"""
    data = np.full((HEIGHT, WIDTH), 80.0)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    cy, cx = HEIGHT // 2, WIDTH // 2
    if mode == "gauss":
        data += 160.0 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 8.0**2))
    elif mode == "flat":
        data[cy - 12 : cy + 12, cx - 12 : cx + 12] = 240.0
    else:  # 过曝：大面积封顶
        data[cy - 16 : cy + 16, cx - 16 : cx + 16] = 255.0
    Image.fromarray(np.clip(data, 0, 255).astype(np.uint8)).save(path, format="JPEG", quality=95)


@pytest.mark.parametrize(
    "mode,expected",
    [("gauss", "高斯倾向"), ("flat", "平顶倾向"), ("saturated", "无法判定")],
)
def test_infer_shape(tmp_path: Path, mode: str, expected: str) -> None:
    path = tmp_path / f"{mode}.jpg"
    write_spot(path, mode)

    shape, note = brightness.infer_shape(path, by=1, bx=1)
    assert shape == expected
    assert "饱和" in note


def test_too_few_frames(tmp_path: Path) -> None:
    exp_dir = tmp_path / "few"
    write_frames(exp_dir, [None, None, 180, 200, 220])

    result = brightness.measure(exp_dir)
    assert result is not None
    assert result.quality == "帧序列不足"
    assert result.rise is None
    assert result.frames == 5


def test_build_cache_survives_frame_removal(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp"
    write_frames(exp_dir, rise_values(count=30))
    cache_dir = tmp_path / "cache"
    experiment = SimpleNamespace(path=exp_dir, exp_id="20990101-01")

    first = brightness.build([experiment], cache_dir)
    assert len(first) == 1
    assert (cache_dir / "v1_20990101-01.json").exists()
    baseline = first[0]

    for frame in exp_dir.glob("frame_*ss.jpg"):
        frame.unlink()

    second = brightness.build([experiment], cache_dir)
    third = brightness.build([experiment], cache_dir)
    assert [item.rise for item in second] == [baseline.rise]
    assert [item.rise for item in third] == [baseline.rise]
    assert second[0].quality == baseline.quality
    assert second[0].exp_id == "20990101-01"


def test_corrupt_cache_is_recomputed(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp"
    write_frames(exp_dir, rise_values(count=25))
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "v1_20990102-01.json").write_text("{not json", encoding="utf-8")
    experiment = SimpleNamespace(path=exp_dir, exp_id="20990102-01")

    results = brightness.build([experiment], cache_dir)
    assert len(results) == 1
    assert results[0].quality == "正常"
    payload = json.loads((cache_dir / "v1_20990102-01.json").read_text(encoding="utf-8"))
    assert "row" in payload


@pytest.mark.parametrize("stable", [True, False])
def test_to_row_and_write_csv(tmp_path: Path, stable: bool) -> None:
    exp_dir = tmp_path / "exp"
    write_frames(exp_dir, rise_values(count=25))
    measured = brightness.measure(exp_dir)
    assert measured is not None
    result = replace(measured, stable=stable)

    row = brightness.to_row(result)
    assert row["平台稳定"] == ("是" if stable else "否")
    assert row["起升时刻_s"] == pytest.approx(measured.t_onset, abs=1e-3)
    assert ":" in str(row["曲线"])

    csv_path = tmp_path / "out" / "亮度.csv"
    written = brightness.write_csv([result], csv_path)
    assert written == csv_path
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == brightness.CSV_COLUMNS
    assert rows[1][0] == result.exp_id
    assert rows[1][STABLE_INDEX] == ("是" if stable else "否")
    assert rows[1][ONSET_INDEX] != ""


def test_to_report_row_uses_english_keys(tmp_path: Path) -> None:
    exp_dir = tmp_path / "exp"
    write_frames(exp_dir, rise_values(count=25))
    measured = brightness.measure(exp_dir)
    assert measured is not None

    row = brightness.to_report_row(measured)
    assert set(row) == {"exp_id", "shape", "rise", "t_cutoff", "quality"}
    assert row["exp_id"] == measured.exp_id
    assert row["rise"] == measured.rise
    assert row["shape"] == measured.shape

