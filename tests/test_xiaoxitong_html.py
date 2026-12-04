"""小系统 HTML 报告与大气窗口统计的单元测试。

测试全部使用合成数据，不读取 ``data/`` 下的原始试验与大气文件。
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_mining.xiaoxitong import atm, html
from data_mining.xiaoxitong import report as base


def make_exp(**overrides) -> base.Experiment:
    """构造一次合成试验。"""
    values = {
        "date": "20261009",
        "seq": 1,
        "name": "试验_500W",
        "path": Path("data/小系统/20261009/试验 01"),
        "power": "低功率",
        "distance": "600m",
        "counts": Counter({".jpg": 3}),
    }
    values.update(overrides)
    return base.Experiment(**values)


def minute_series(values: list[float], start: datetime) -> pd.Series:
    index = pd.date_range(start, periods=len(values), freq="1min")
    return pd.Series(values, index=index, dtype=float)


# --------------------------------------------------------------------------- #
# 大气统计
# --------------------------------------------------------------------------- #
def test_minute_bounds_expands_seconds_to_minutes() -> None:
    start = datetime(2026, 10, 9, 10, 0, 40)
    end = datetime(2026, 10, 9, 10, 0, 55)
    assert atm.minute_bounds(start, end) == (
        datetime(2026, 10, 9, 10, 0),
        datetime(2026, 10, 9, 10, 1),
    )


def test_window_stats_covers_seconds_long_window() -> None:
    series = minute_series([1.0, 2.0, 9.0], datetime(2026, 10, 9, 10, 0))
    stats = atm.window_stats(series, datetime(2026, 10, 9, 10, 0, 20), datetime(2026, 10, 9, 10, 0, 40))
    assert stats["n"] == 1
    assert stats["median"] == 1.0
    assert atm.window_stats(series, datetime(2026, 10, 9, 11, 0), datetime(2026, 10, 9, 11, 0, 30)) == {}


def test_background_stats_excludes_guarded_window() -> None:
    series = minute_series(list(range(21)), datetime(2026, 10, 9, 10, 0))
    stats = atm.background_stats(
        series,
        [(datetime(2026, 10, 9, 10, 10), datetime(2026, 10, 9, 10, 11))],
        guard_minutes=2,
    )
    # 10:08–10:13 共 6 分钟被扣除，剩下 15 分钟。
    assert stats["n"] == 15
    assert stats["median"] == pytest.approx(float(np.median([0, 1, 2, 3, 4, 5, 6, 7, 14, 15, 16, 17, 18, 19, 20])))


def test_relative_change_respects_near_zero_floor() -> None:
    assert atm.relative_change(0.1, 0.04) == pytest.approx(1.5)
    assert atm.relative_change(0.1, 0.04, floor=0.2) is None
    assert atm.relative_change(1.0, 0.0) is None
    assert atm.relative_change(None, 1.0) is None
    assert atm.ratio_orders(1e-16, 1e-17) == pytest.approx(1.0)
    assert atm.ratio_orders(1.0, -1.0) is None


def test_channel_floors_are_configured() -> None:
    floors = {item.key: item.rel_floor for item in atm.CHANNELS}
    assert floors["wind"] > 0.04  # 夜间静风背景不应进入百分比计算
    assert floors["cn2"] > 0
    assert atm.channel_by_key("visibility").note


# --------------------------------------------------------------------------- #
# 击穿分类和窗口对齐
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("text", "expected"),
    [("3.40s", 3.4), ("5", 5.0), ("未击穿", None), ("很多小孔，截至靶不易观测", None), ("", None)],
)
def test_parse_seconds(text: str, expected: float | None) -> None:
    assert html.parse_seconds(text) == expected


def test_describe_outcome_classifies_censored_and_numeric() -> None:
    numeric = html.describe_outcome(make_exp(breakdown="3.40s", duration="8s"))
    censored = html.describe_outcome(make_exp(breakdown="未明显观察出"))
    missing = html.describe_outcome(make_exp(breakdown=""))
    assert numeric.breakdown_s == 3.4
    assert numeric.duration_s == 8.0
    assert censored.censored and not censored.breakdown_s
    assert not missing.censored and missing.breakdown_s is None
    summary = html.breakdown_summary([numeric, censored, missing])
    assert summary == {"numeric": 1, "censored": 1, "empty": 1, "total": 3}


def test_collect_windows_pads_capture_span() -> None:
    exp = make_exp(
        capture_start=datetime(2026, 10, 9, 10, 0, 10),
        capture_end=datetime(2026, 10, 9, 10, 0, 40),
    )
    series = minute_series([0.5, 0.6, 0.7], datetime(2026, 10, 9, 10, 0))
    frame = pd.DataFrame({"中位": series, "探针数": 2})
    samples = html.collect_windows([exp], {"wind": frame}, pad_minutes=10)
    assert len(samples) == 1
    sample = samples[0]
    assert sample.start == datetime(2026, 10, 9, 9, 50, 10)
    assert sample.end == datetime(2026, 10, 9, 10, 10, 40)
    assert sample.raw_start == exp.capture_start
    assert sample.values["wind"] == pytest.approx(0.6)
    assert sample.coverage["wind"] == 3


def test_decimate_uses_five_minute_median() -> None:
    series = minute_series([1, 3, 2, 4, 100, 8], datetime(2026, 10, 9, 10, 0))
    result = html._decimate(series, 5)
    assert len(result) == 2
    assert result.iloc[0] == 3.0
    assert result.iloc[1] == 8.0


# --------------------------------------------------------------------------- #
# HTML 产物
# --------------------------------------------------------------------------- #
def test_overview_report_escapes_markup_and_masks_power() -> None:
    exp = make_exp(name="试验_500W_<script>alert(1)</script>", breakdown="3.40s")
    report = html.overview_report([exp], Path("data/小系统"), datetime(2026, 11, 25, 19, 0))
    assert "500W" not in report
    assert "5000W" not in report
    assert "低功率" in report
    assert exp.name not in report  # 正文不写目录名/文件名
    assert base.sanitize_power("试验_500W") == "试验_低功率"
    assert html.esc("<script>") == "&lt;script&gt;"
    assert "有效击穿时间" in report
    assert "未击穿/难观测" in report


def test_overview_renders_trend_and_correlation_sections() -> None:
    experiments = []
    for index in range(8):
        day = "20261009" if index < 4 else "20261010"
        experiments.append(
            make_exp(
                date=day,
                seq=index + 1,
                breakdown=f"{3.0 + index * 0.2:.2f}s",
                distance=f"{600 + index * 50}m",
                duration=f"{5 + index}s",
                fan_count="0" if index < 4 else "2 台风机",
                power="标准功率" if index % 2 == 0 else "低功率",
                incident_direction="正入射" if index % 2 == 0 else "斜入射",
                standby="热待机" if index % 2 == 0 else "冷待机",
                capture_start=datetime(2026, 10, 9 + index // 4, 9, 0),
                capture_end=datetime(2026, 10, 9 + index // 4, 9, 0, 30),
            )
        )
    report = html.overview_report(experiments, Path("data/小系统"), datetime(2026, 11, 25, 19, 0))
    for anchor in ("s5", "s6", "s7", "s8"):
        assert f'id="{anchor}"' in report
    for chapter in ("参数与结果的趋势分析", "参数与结果的相关性分析", "各日击穿时间中位数走势", "Mann-Whitney U"):
        assert chapter in report
    assert "500W" not in report
    assert "5000W" not in report
    assert "p = <" not in report
    assert html.distance_m(experiments[0]) == 600.0
    assert html.fan_number(experiments[0]) == 0.0
    assert html.fan_number(experiments[4]) == 2.0


def test_trend_helpers_handle_short_and_degenerate_series() -> None:
    assert html.linear_trend([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx((2.0, 0.0))
    assert html.linear_trend([1.0, 1.0, 1.0], [2.0, 4.0, 6.0]) is None
    assert html.linear_trend([1.0, 2.0], [2.0, 4.0]) is None
    assert html._clean_pairs([(1.0, 2.0), (None, 3.0), (3.0, None)]) == ([1.0], [2.0])


def test_synergy_report_renders_sections_without_raw_less_than() -> None:
    start = datetime(2026, 10, 9, 9, 0)
    series = minute_series([0.05] * 180 + [0.9] * 60, start)
    channels = {"wind": pd.DataFrame({"中位": series, "探针数": 2})}
    exp = make_exp(
        capture_start=datetime(2026, 10, 9, 12, 0, 10),
        capture_end=datetime(2026, 10, 9, 12, 0, 40),
        breakdown="3.40s",
    )
    payload, frame = html.synergy_report(
        [exp], channels, days=["20261009"], generated=datetime(2026, 11, 25, 19, 0), root=Path("data/daily_data")
    )
    for chapter in ("试验时间结构", "大气环境背景", "试验窗口与背景对比", "击穿行为与环境要素的关联", "滞后剖面"):
        assert chapter in payload
    assert "背景近零" in payload
    assert "同步性描述" in payload
    assert "p = <" not in payload
    assert "500W" not in payload
    assert list(frame["试验"]) == [exp.exp_id]
    assert frame.loc[0, "窗口分钟"] == pytest.approx(20.5)


def test_lag_scan_handles_empty_series_and_short_input() -> None:
    empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], dtype="datetime64[ns]"))
    series = minute_series([1.0, 3.0, 5.0], datetime(2026, 10, 9, 10, 0))
    assert html.lag_value(empty, datetime(2026, 10, 9, 10, 0), 0) is None
    assert html.lag_value(series, datetime(2026, 10, 9, 10, 0), 0) == pytest.approx(3.0)
    assert html.lag_value(series, datetime(2026, 10, 9, 10, 30), 0) is None
    exp = make_exp(
        capture_start=datetime(2026, 10, 9, 10, 0, 10),
        capture_end=datetime(2026, 10, 9, 10, 0, 40),
        breakdown="3.40s",
    )
    sample = html.collect_windows([exp], {"wind": pd.DataFrame({"中位": empty})})[0]
    assert html.lag_scan(empty, [sample], offsets=(0, 10)) == {0: None, 10: None}
    assert html.quartile_range([1.0, 2.0]) is None
    assert html.quartile_range([1.0, 3.0, 5.0]) == pytest.approx(2.0)
    assert html.quartile_range([1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.5)


def test_synergy_report_renders_trend_matrix_group_and_lag_tables() -> None:
    start = datetime(2026, 10, 9, 8, 0)
    wind = [2.0 + 0.6 * float(np.sin(index / 7.0)) + 0.01 * index for index in range(210)]
    humidity = [60.0 - 0.05 * float(index) for index in range(210)]
    channels = {
        "wind": pd.DataFrame({"中位": minute_series(wind, start), "探针数": 2}),
        "humidity": pd.DataFrame({"中位": minute_series(humidity, start), "探针数": 2}),
    }
    experiments = []
    for index in range(8):
        moment = datetime(2026, 10, 9, 9, 0) + timedelta(minutes=15 * index)
        experiments.append(
            make_exp(
                seq=index + 1,
                breakdown=f"{3.0 + 0.5 * index:.2f}s",
                distance="600m" if index < 4 else "700m",
                fan_count="0" if index < 4 else "2 台风机",
                power="标准功率" if index % 2 == 0 else "低功率",
                capture_start=moment,
                capture_end=moment + timedelta(seconds=30),
            )
        )
    payload, _frame = html.synergy_report(
        experiments, channels, days=["20261009"], generated=datetime(2026, 11, 25, 19, 0), root=Path("data/daily_data")
    )
    for caption in (
        "击穿时间随试验次序的变化",
        "逐日击穿时间随试验次序的秩相关与线性斜率",
        "环境要素与击穿时间的秩相关矩阵",
        "击穿时间与各通道在不同滞后窗口上的秩相关（窗口宽 10 分钟）",
        "按风机配置、作用距离与功率档位分组的击穿时间中位数",
    ):
        assert caption in payload
    assert "四分位距" in payload
    assert "未做多重比较校正" in payload
    assert "p = <" not in payload
    assert "500W" not in payload
    assert "5000W" not in payload


def test_p_text_is_safe_in_html() -> None:
    assert html.p_text(0.0005) == "低于 0.001"
    assert html.p_phrase(0.0005) == "p 低于 0.001"
    assert html.p_phrase(0.016) == "p = 0.016"
    assert "<" not in html.p_text(0.0005)


# --------------------------------------------------------------------------- #
# 报告三：参数与击穿关联
# --------------------------------------------------------------------------- #
PARAM_SPECS = [
    # (日期, 功率档位, 作用距离, 入射方向, 材料, 厚度, 击穿时间)
    ("20261009", "标准功率", "600m", "正入射", "不锈钢", "1mm", "3.40s"),
    ("20261009", "标准功率", "600m", "正入射", "不锈钢", "1mm", "4.10s"),
    ("20261009", "标准功率", "700m", "斜入射", "不锈钢", "2mm", "5.60s"),
    ("20261009", "低功率", "700m", "正入射", "", "", "未击穿"),
    ("20261009", "标准功率", "800m", "正入射", "不锈钢", "2mm", "6.20s"),
    ("20261010", "标准功率", "600m", "斜入射", "不锈钢", "1mm", "3.90s"),
    ("20261010", "标准功率", "700m", "正入射", "", "", "5.10s"),
    ("20261010", "低功率", "800m", "正入射", "不锈钢", "2mm", ""),
    ("20261010", "标准功率", "未记录", "正入射", "不锈钢", "1mm", "7.00s"),
    ("20261011", "标准功率", "600m", "正入射", "", "", "4.50s"),
    ("20261011", "标准功率", "700m", "斜入射", "不锈钢", "", "5.20s"),
    ("20261011", "低功率", "800m", "正入射", "不锈钢", "2mm", "8.10s"),
]


def make_parameter_experiments() -> list[base.Experiment]:
    """12 次合成试验，覆盖多日期、多距离、缺参数与缺失击穿。"""
    counters: dict[str, int] = {}
    experiments: list[base.Experiment] = []
    for date, power, distance, direction, material, thickness, breakdown in PARAM_SPECS:
        counters[date] = counters.get(date, 0) + 1
        seq = counters[date]
        experiments.append(
            make_exp(
                date=date,
                seq=seq,
                name=f"试验_500W_{seq}" if power == "低功率" else f"试验_5000W_{seq}",
                power=power,
                distance=distance,
                incident_direction=direction,
                material=material,
                thickness=thickness,
                breakdown=breakdown,
                fan_count="0" if seq % 2 else "2 台风机",
            )
        )
    return experiments


def make_brightness_rows(experiments: list[base.Experiment]) -> list[dict[str, object]]:
    """合成亮度判读结果：正常（有递增时长）、未见明显上升（rise 为空）、无帧序列。"""
    rows: list[dict[str, object]] = []
    for index, exp in enumerate(experiments):
        if index == len(experiments) - 1:
            continue  # 该试验没有帧序列，亮度表中完全没有对应行
        seconds = html.parse_seconds(exp.breakdown or "")
        if seconds is None:
            rows.append(
                {
                    "exp_id": exp.exp_id,
                    "frames": 900,
                    "sampled": 120,
                    "base": 104.0,
                    "peak": 182.0,
                    "t_onset": None,
                    "t_peak": None,
                    "t_cutoff": None,
                    "rise": None,
                    "stable": False,
                    "quality": "未见明显上升",
                    "shape": "无法判定",
                    "shape_note": "靶面饱和，亮度曲线被削平",
                }
            )
            continue
        rows.append(
            {
                "exp_id": exp.exp_id,
                "frames": 1400,
                "sampled": 160,
                "base": 107.5,
                "peak": 253.9,
                "t_onset": round(seconds - 3.0, 2),
                "t_peak": round(seconds + 0.5, 2),
                "t_cutoff": round(seconds - 0.4, 2),
                "rise": round(seconds - 1.2, 2),
                "stable": True,
                "quality": "正常",
                "shape": "高斯倾向" if index % 2 else "平顶倾向",
                "shape_note": "",
            }
        )
    return rows


def render_parameter_report(brightness_rows: list[dict[str, object]]) -> tuple[str, list[base.Experiment]]:
    experiments = make_parameter_experiments()
    payload = html.parameter_report(
        experiments,
        brightness_rows,
        days=sorted({exp.date for exp in experiments}),
        generated=datetime(2026, 11, 26, 12, 0),
    )
    return payload, experiments


def test_parameter_report_renders_controls_and_static_charts() -> None:
    experiments = make_parameter_experiments()
    payload, _ = render_parameter_report(make_brightness_rows(experiments))
    for control in ('id="px-x"', 'id="px-day"', 'id="px-distance"', 'id="px-numeric-only"'):
        assert control in payload
    assert 'id="px-svg"' in payload
    assert 'viewBox="0 0 760 320"' in payload
    assert 'id="px-data"' in payload
    assert 'id="px-summary"' in payload
    for caption in ("作用距离", "功率档位", "光强分布", "亮度递增时长"):
        assert caption in payload
    assert "p = <" not in payload
    assert "500W" not in payload
    assert "5000W" not in payload
    assert "<noscript>" in payload


def test_parameter_report_embeds_parsable_explorer_data() -> None:
    experiments = make_parameter_experiments()
    payload, _ = render_parameter_report(make_brightness_rows(experiments))
    match = re.search(
        r'<script id="px-data" type="application/json">(.*?)</script>',
        payload,
        flags=re.S,
    )
    assert match is not None
    block = match.group(1)
    assert "<" not in block
    records = json.loads(block)
    assert len(records) == len(experiments)
    assert {item["id"] for item in records} == {exp.exp_id for exp in experiments}
    expected = {"id", "date", "distance", "power", "direction", "material", "thickness", "polish", "shape", "fan"}
    expected |= {"y", "rise"}
    for item in records:
        assert set(item) == expected
    # 缺帧序列的试验击穿时间有数值，但亮度递增时长必须为空。
    last = records[-1]
    assert last["rise"] is None
    assert isinstance(last["y"], float)
    # 未击穿/未记录的试验击穿时间为空。
    assert any(item["y"] is None for item in records)


def test_parameter_report_works_without_brightness_rows() -> None:
    payload, experiments = render_parameter_report([])
    assert 'id="px-svg"' in payload
    assert 'id="px-data"' in payload
    assert "无帧序列" in payload
    assert "p = <" not in payload
    assert "5000W" not in payload
    records = json.loads(
        re.search(r'<script id="px-data" type="application/json">(.*?)</script>', payload, flags=re.S).group(1)
    )
    assert len(records) == len(experiments)
    assert all(item["rise"] is None for item in records)


def test_category_scatter_handles_single_point() -> None:
    svg = html.category_scatter(
        {"标准功率": [("20261009-01", 3.4)]},
        title="单点测试",
        x_label="功率档位",
        y_label="击穿时间 (s)",
    )
    assert svg.startswith("<svg")
    assert svg.endswith("</svg>")
    assert "<title>" in svg
    assert "标准功率" in svg


def test_parameter_record_parses_distance_and_thickness() -> None:
    exp = make_exp(distance="1km", thickness="2mm", incident_direction="", material="不锈钢")
    record = html.parameter_record(exp)
    assert record["distance_m"] == 1000.0
    assert record["thickness_mm"] == 2.0
    assert record["direction"] == "未记录"
    assert record["shape"] == "未记录"
    assert record["quality"] == "无帧序列"
    assert record["breakdown"] is None
    assert html.category_scatter({}, title="空", x_label="x", y_label="y") == ""


# --------------------------------------------------------------------------- #
# 报告四：靶板功率
# --------------------------------------------------------------------------- #
TARGET_DAYS = ("20261009", "20261010", "20261012")
TARGET_DISTANCES = {"20261009": 200.0, "20261010": 600.0, "20261012": 1000.0}


def make_target_rows() -> list[dict[str, object]]:
    """26 行合成靶板记录：三天、三档距离、风机/精跟踪齐全，含缺失项。"""
    rows: list[dict[str, object]] = []
    for index in range(26):
        day = TARGET_DAYS[index % 3]
        base = 0.60 + 0.02 * index
        rows.append(
            {
                "id": f"{day}-{index // 3 + 1:02d}",
                "date": day,
                "distance": TARGET_DISTANCES[day] if index != 25 else None,
                "power": "标准功率" if index % 4 else "低功率",
                "direction": "正入射" if index % 5 else "斜入射",
                "fan": ("有" if index % 2 else "无") if index % 6 != 5 else "",
                "standby": "冷待机" if index % 3 else "热待机",
                "tracking": ("有精跟踪" if index % 2 else "无精跟踪") if index % 5 != 4 else "",
                "plateau": None if index % 11 == 0 else base,
                "peak_density": None if index % 11 == 0 else 1.2 * base,
                "cv": None if index % 13 == 0 else 0.05 + 0.004 * (index % 7),
                "radius": 40.0 + index,
                "jitter": 1.5 + 0.1 * (index % 5),
                "rise": 10 + index,
                "fall": 22 + index,
                "decay": 0.85 - 0.01 * (index % 5),
                "frames": 2048,
                "quality": "正常" if index % 9 else "平台期偏短",
                "wind": None if index % 7 == 0 else 0.5 + 0.1 * index,
                "temperature": None if index % 9 == 0 else 22.0 + 0.1 * index,
                "humidity": None if index % 10 == 0 else 55.0 + index,
                "visibility": None if index % 8 == 0 else 15.0 - 0.1 * index,
                "cn2": None if index % 12 == 0 else 1.0e-15 * (1 + 0.05 * index),
            }
        )
    return rows


def render_target_report(rows: list[dict[str, object]] | None = None) -> tuple[str, list[dict[str, object]]]:
    payload_rows = make_target_rows() if rows is None else rows
    payload = html.target_power_report(
        payload_rows,
        days=sorted({str(row["date"]) for row in payload_rows}),
        generated=datetime(2026, 12, 4, 10, 0),
    )
    return payload, payload_rows


def test_target_power_report_renders_controls_and_chapters() -> None:
    payload, _rows = render_target_report()
    for control in ('id="tp-x"', 'id="tp-y"', 'id="tp-day"', 'id="tp-distance"', 'id="tp-fan"'):
        assert control in payload
    for anchor in ('id="tp-data"', 'id="tp-svg"', 'id="tp-summary"', 'id="tp1"', 'id="tp5"'):
        assert anchor in payload
    for chapter in ("数据覆盖与口径", "靶板功率概况", "与大气环境的关系", "交互探索器", "小结与局限"):
        assert chapter in payload
    assert "<svg" in payload
    assert "<noscript>" in payload
    assert "Spearman" in payload


def test_target_power_report_embeds_parsable_explorer_data() -> None:
    payload, rows = render_target_report()
    match = re.search(r'<script id="tp-data" type="application/json">(.*?)</script>', payload, flags=re.S)
    assert match is not None
    block = match.group(1)
    assert "<" not in block
    records = json.loads(block)
    assert len(records) == len(rows)
    assert {item["id"] for item in records} == {str(row["id"]) for row in rows}
    expected = {
        "id",
        "date",
        "distance",
        "power",
        "direction",
        "fan",
        "tracking",
        "wind",
        "temperature",
        "humidity",
        "visibility",
        "cn2",
        "plateau",
        "peak_density",
        "cv",
        "radius",
        "jitter",
        "decay",
    }
    for item in records:
        assert set(item) == expected
    # 合成数据里既有缺失的平台功率，也有缺失的大气通道。
    assert any(item["plateau"] is None for item in records)
    assert any(item["wind"] is None for item in records)


def test_target_power_report_keeps_relative_units_and_no_paths() -> None:
    payload, _rows = render_target_report()
    for token in ("500W", "5000W", "W/cm2", "p = <", "D:\\", "绝对功率 "):
        assert token not in payload
    assert "相对单位" in payload
    assert "未标定" in payload
    # 距离与日期的混叠必须写明，且不得硬编码记录总数 28。
    assert "距离与日期完全混叠" in payload
    assert "28 次" not in payload


def test_target_power_report_handles_empty_rows() -> None:
    payload = html.target_power_report([], days=[], generated=datetime(2026, 12, 4, 10, 0))
    for chapter in ("数据覆盖与口径", "靶板功率概况", "与大气环境的关系", "交互探索器", "小结与局限"):
        assert chapter in payload
    for anchor in ('id="tp-x"', 'id="tp-y"', 'id="tp-svg"', 'id="tp-summary"'):
        assert anchor in payload
    match = re.search(r'<script id="tp-data" type="application/json">(.*?)</script>', payload, flags=re.S)
    assert match is not None
    assert json.loads(match.group(1)) == []
    assert "500W" not in payload and "p = <" not in payload


def test_target_power_report_has_scatter_and_spearman_table() -> None:
    payload, _rows = render_target_report()
    assert "<figure>" in payload
    assert "<table" in payload
    assert "Spearman ρ" in payload
    assert "样本不足" in payload
    assert "<svg" in payload
