"""``data_mining.xiaoxitong.target_power`` 的合成 ``.dat`` 测试。"""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from data_mining.xiaoxitong import target_power

WIDTH = target_power.WIDTH


def make_dat(
    path: Path,
    frames: int = 600,
    columns: tuple[tuple[int, int], ...] = ((900, 940),),
    span: tuple[int, int] = (100, 400),
    level: int = 300,
    background: int = 100,
    noise: int = 2,
    seed: int = 7,
) -> Path:
    """写出靶板仪格式的 ``.dat``：uint16 二维数组，每行 2048 像素。"""
    rng = np.random.default_rng(seed)
    data = np.full((frames, WIDTH), background, dtype=np.int16)
    if noise:
        data += rng.integers(-noise, noise + 1, size=(frames, WIDTH), dtype=np.int16)
    start, stop = span
    for x0, x1 in columns:
        data[start:stop, x0:x1] = level
    path.parent.mkdir(parents=True, exist_ok=True)
    data.astype("<u2").tofile(path)
    return path


def test_plateau_metrics(tmp_path: Path) -> None:
    path = make_dat(tmp_path / "01" / "215530.dat")

    result = target_power.measure(path)
    assert result is not None
    assert result.quality == "正常"
    assert result.frames == 600
    assert result.onset is not None and abs(result.onset - 100) <= 5
    assert result.cutoff is not None and abs(result.cutoff - 399) <= 5
    assert result.plateau is not None and result.plateau > 0
    assert result.cv is not None and result.cv < 0.1
    assert result.stable is True
    assert result.radius_px is not None and np.isfinite(result.radius_px)
    assert result.radius_px > 5
    assert result.peak_density is not None and result.peak_density > 0
    assert result.centroid_px is not None and 800 < result.centroid_px < 1100
    assert result.jitter_px is not None and result.jitter_px >= 0
    assert 0 < len(result.curve) <= 200

    row = target_power.to_row(result)
    assert list(row) == target_power.CSV_COLUMNS
    assert row["试验编号"] == "01"


def test_dual_peak_radius(tmp_path: Path) -> None:
    path = make_dat(tmp_path / "02" / "215530.dat", columns=((700, 720), (1100, 1120)))

    result = target_power.measure(path)
    assert result is not None
    assert result.radius_px is not None
    assert result.radius_px > 100


def test_too_few_frames_returns_none(tmp_path: Path) -> None:
    path = make_dat(tmp_path / "03" / "215530.dat", frames=10)

    assert target_power.measure(path) is None


def test_no_signal_has_no_plateau(tmp_path: Path) -> None:
    # 阈值完全由噪声统计导出，因此这里用严格恒定的背景，避免噪声被当成平台。
    path = make_dat(tmp_path / "04" / "215530.dat", columns=(), noise=0)

    result = target_power.measure(path)
    assert result is not None
    assert result.quality == "未见明显平台"
    assert result.onset is None
    assert result.cutoff is None
    assert result.rise is None
    assert result.stable is False
    assert len(result.curve) > 0


def test_build_cache_hits_and_invalidates(tmp_path: Path) -> None:
    dat_path = make_dat(tmp_path / "exp" / "215530.dat", frames=600)
    cache_dir = tmp_path / "cache"
    experiment = SimpleNamespace(path=dat_path.parent, exp_id="20990101-01")

    first = target_power.build([experiment], cache_dir)
    assert len(first) == 1
    assert (cache_dir / "v1_20990101-01.json").exists()
    assert first[0].frames == 600

    dat_path.unlink()
    second = target_power.build([experiment], cache_dir)
    assert [item.frames for item in second] == [600]
    assert second[0].exp_id == "20990101-01"

    make_dat(dat_path, frames=700)
    third = target_power.build([experiment], cache_dir)
    assert [item.frames for item in third] == [700]


def test_to_report_row_keys(tmp_path: Path) -> None:
    path = make_dat(tmp_path / "05" / "215530.dat")
    result = target_power.measure(path)
    assert result is not None

    row = target_power.to_report_row(result)
    assert set(row) == {
        "id",
        "plateau",
        "peak_density",
        "cv",
        "radius",
        "jitter",
        "rise",
        "fall",
        "decay",
        "frames",
        "quality",
    }
    assert row["id"] == result.exp_id
    assert row["frames"] == result.frames


def test_write_csv_header_and_first_id(tmp_path: Path) -> None:
    result = target_power.measure(make_dat(tmp_path / "06" / "215530.dat"))
    assert result is not None

    csv_path = tmp_path / "out" / "靶板功率统计.csv"
    written = target_power.write_csv([result], csv_path)
    assert written == csv_path
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == target_power.CSV_COLUMNS
    assert rows[1][0] == result.exp_id

    assert target_power.from_row(target_power.to_row(result)).frames == result.frames
