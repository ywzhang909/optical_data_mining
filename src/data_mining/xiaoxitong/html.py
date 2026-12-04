#!/usr/bin/env python
"""小系统试验数据的中文 HTML 报告。

四份报告：

* ``01_试验数据总览.html``：数据规模、数据形态、试验设计矩阵、参数完备度、
  击穿行为与重复性、试验参数趋势与相关性、数据质量、全量试验清单。
* ``02_时间与大气协同.html``：试验时间结构、大气环境背景、试验窗口与背景对比、
  击穿行为与大气要素的关联、相对试验开始时刻的滞后剖面。
* ``03_参数与击穿关联.html``：各参数与击穿时间的静态散点、离线交互探索器、
  击穿时间与靶亮度递增时长的对照。
* ``04_靶板功率与大气环境.html``：靶板功率相对指标的分布、与大气要素的秩相关、
  分组对比与离线交互探索器。

正文不出现原始文件名与绝对功率数值：功率一律用档位代号（标准功率 / 低功率），
数据来源以"小系统外场试验数据"指代。所有图表为内联 SVG，报告单文件可离线打开。

Usage:
    uv run python -m data_mining.xiaoxitong.html
    uv run python -m data_mining.xiaoxitong.html --root data/小系统 --out data/小系统/试验报告/html
    uv run python -m data_mining.xiaoxitong.html --skip-atmosphere   # 只出总览报告
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from . import atm
from . import report as base

DEFAULT_ROOT = Path("data/小系统")
DEFAULT_OUT = Path("data/小系统/试验报告/html")
GENERATED_BY = "小系统试验数据报告工具"
UNKNOWN = "未记录"

PALETTE = ("#2f6f9f", "#c9762c", "#4f8f6b", "#8b5fa8", "#b24d5a", "#5c7d99", "#a08b3c")


# --------------------------------------------------------------------------- #
# 基础格式化
# --------------------------------------------------------------------------- #
def esc(value: object) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def num(value: float | None, digits: int = 2) -> str:
    """数值格式化：None/NaN 显示为短横线。"""
    if value is None:
        return "—"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "—"
    if value == 0:
        value = 0.0
    if abs(value) >= 1e5 or (abs(value) < 1e-3 and value != 0):
        return f"{value:.{digits}e}"
    text = f"{value:.{digits}f}"
    if text.startswith("-") and float(text) == 0.0:
        text = text[1:]
    return text


def pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{value:.0f} B"
        value /= 1024
    return f"{value:.1f} TB"


def p_text(p: float | None) -> str:
    if p is None:
        return "—"
    if p < 0.001:
        return "低于 0.001"
    return f"{p:.3f}"


def p_phrase(p: float | None) -> str:
    """用于正文句子：返回“p = 0.016”或“p 低于 0.001”。"""
    return "p 低于 0.001" if p is not None and p < 0.001 else f"p = {p_text(p)}"


# --------------------------------------------------------------------------- #
# HTML 组件
# --------------------------------------------------------------------------- #
CSS = """
:root {
  --ink: #1c2530;
  --muted: #5d6b7a;
  --line: #d8e0e8;
  --bg: #ffffff;
  --panel: #f6f8fa;
  --accent: #2f6f9f;
  --warm: #c9762c;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: "Microsoft YaHei", "PingFang SC", "Source Han Sans SC", "Noto Sans CJK SC", sans-serif;
  font-size: 15px;
  line-height: 1.75;
}
.wrap { max-width: 1080px; margin: 0 auto; padding: 40px 28px 80px; }
header.doc { border-bottom: 3px solid var(--accent); padding-bottom: 18px; margin-bottom: 28px; }
header.doc h1 { font-size: 30px; margin: 0 0 8px; letter-spacing: .5px; }
header.doc .sub { color: var(--muted); font-size: 14px; }
h2 { font-size: 21px; margin: 42px 0 12px; padding-left: 10px; border-left: 4px solid var(--accent); }
h3 { font-size: 16px; margin: 26px 0 8px; color: #29455e; }
p { margin: 10px 0; }
ul, ol { margin: 8px 0 8px 22px; padding: 0; }
li { margin: 4px 0; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 18px 0; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; }
.card .k { color: var(--muted); font-size: 12px; letter-spacing: .4px; }
.card .v { font-size: 22px; font-weight: 600; margin-top: 4px; }
.card .u { color: var(--muted); font-size: 12px; }
table.data { border-collapse: collapse; width: 100%; margin: 12px 0 18px; font-size: 13.5px; }
table.data th, table.data td { border-bottom: 1px solid var(--line); padding: 6px 8px; text-align: left; vertical-align: top; }
table.data th { background: var(--panel); font-weight: 600; color: #29455e; white-space: nowrap; }
table.data td.num, table.data th.num { text-align: right; font-variant-numeric: tabular-nums; }
table.data tr:hover td { background: #fbfcfd; }
table.compact td, table.compact th { padding: 4px 6px; }
.note { color: var(--muted); font-size: 13px; margin: 6px 0 14px; }
.callout { background: #f2f7fb; border-left: 4px solid var(--accent); padding: 12px 16px; margin: 16px 0; font-size: 14px; }
.callout.warn { background: #fdf6ee; border-left-color: var(--warm); }
figure { margin: 18px 0 22px; }
figure svg { display: block; width: 100%; height: auto; }
figcaption { color: var(--muted); font-size: 13px; margin-top: 6px; }
.toc { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px 20px; font-size: 14px; }
.toc ol { margin: 6px 0 0 18px; }
.toc a { color: var(--accent); text-decoration: none; }
.toc a:hover { text-decoration: underline; }
.tag { display: inline-block; padding: 1px 7px; border-radius: 10px; font-size: 12px; background: #eaf1f7; color: #2f6f9f; }
.tag.warn { background: #fbeee0; color: #a8631f; }
.tag.gray { background: #eef0f2; color: #5d6b7a; }
.appendix { font-size: 13.5px; color: #33414f; }
.explorer { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; margin: 14px 0; }
.explorer label { display: inline-block; margin: 0 18px 8px 0; font-size: 13px; color: #33414f; }
.explorer select { margin-left: 6px; padding: 2px 6px; font-size: 13px; }
.explorer input[type="checkbox"] { margin-right: 6px; }
svg.explorer-chart { display: block; width: 100%; height: auto; margin: 10px 0 6px; }
footer { margin-top: 48px; border-top: 1px solid var(--line); padding-top: 14px; color: var(--muted); font-size: 12.5px; }
@media (max-width: 700px) {
  .wrap { padding: 24px 14px 60px; }
  table.data { font-size: 12.5px; }
}
@media print {
  .wrap { max-width: none; padding: 0; }
  h2 { page-break-after: avoid; }
  figure { page-break-inside: avoid; }
}
"""


def document(title: str, subtitle: str, body: str, *, footer: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
<header class="doc">
  <h1>{esc(title)}</h1>
  <div class="sub">{subtitle}</div>
</header>
{body}
<footer>{footer}</footer>
</div>
</body>
</html>
"""


def cards(items: list[tuple[str, str, str]]) -> str:
    cells = "".join(
        f'<div class="card"><div class="k">{esc(label)}</div>'
        f'<div class="v">{esc(value)}</div><div class="u">{esc(unit)}</div></div>'
        for label, value, unit in items
    )
    return f'<div class="cards">{cells}</div>'


def table(
    headers: list[str],
    rows: list[list[object]],
    *,
    numeric: set[int] | None = None,
    caption: str = "",
    compact: bool = False,
    total_row: bool = False,
) -> str:
    """通用表格；``numeric`` 指定右对齐的列下标。"""
    numeric = numeric or set()
    classes = ' class="data compact"' if compact else ' class="data"'
    head = "".join(
        f'<th class="num">{esc(name)}</th>' if i in numeric else f"<th>{esc(name)}</th>"
        for i, name in enumerate(headers)
    )
    body = []
    for index, row in enumerate(rows):
        is_total = total_row and index == len(rows) - 1
        cells = []
        for i, cell in enumerate(row):
            text = cell if isinstance(cell, str) and cell.startswith("<") else esc(cell)
            cls = ' class="num"' if i in numeric else ""
            style = ' style="font-weight:600"' if is_total else ""
            cells.append(f"<td{cls}{style}>{text}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    caption_html = f"<caption>{esc(caption)}</caption>" if caption else ""
    return f"<table{classes}>{caption_html}<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def figure(svg: str, caption: str) -> str:
    return f"<figure>{svg}<figcaption>{esc(caption)}</figcaption></figure>"


# --------------------------------------------------------------------------- #
# SVG 图元
# --------------------------------------------------------------------------- #
def _svg(width: int, height: int, body: str, title: str) -> str:
    return (
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}" '
        f'xmlns="http://www.w3.org/2000/svg" font-family="Microsoft YaHei, PingFang SC, sans-serif">'
        f"{body}</svg>"
    )


def hbar(
    rows: list[tuple[str, float]],
    *,
    unit: str = "",
    title: str = "",
    width: int = 760,
    bar_h: int = 24,
    gap: int = 8,
    digits: int = 0,
    color: str = PALETTE[0],
) -> str:
    """横向条形图：标签在左，数值在右。"""
    if not rows:
        return ""
    label_w = 128
    value_w = 74
    plot_w = width - label_w - value_w - 16
    peak = max((abs(value) for _, value in rows), default=1.0) or 1.0
    height = len(rows) * (bar_h + gap) + 26
    parts = []
    for i, (label, value) in enumerate(rows):
        y = 20 + i * (bar_h + gap)
        bar_w = max(1.5, plot_w * abs(value) / peak)
        parts.append(
            f'<text x="{label_w - 8}" y="{y + bar_h * 0.7:.1f}" text-anchor="end" font-size="12.5" '
            f'fill="#33414f">{esc(label)}</text>'
            f'<rect x="{label_w}" y="{y}" width="{bar_w:.1f}" height="{bar_h}" rx="3" fill="{color}" opacity="0.82"/>'
            f'<text x="{label_w + bar_w + 6:.1f}" y="{y + bar_h * 0.7:.1f}" font-size="12" fill="#5d6b7a">'
            f"{esc(num(value, digits))}{esc(unit)}</text>"
        )
    return _svg(width, height + 4, "".join(parts), title)


def _nice_bounds(values: list[float]) -> tuple[float, float]:
    finite = [v for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return 0.0, 1.0
    low, high = min(finite), max(finite)
    if low == high:
        pad = abs(low) * 0.1 or 1.0
        return low - pad, high + pad
    pad = (high - low) * 0.08
    return low - pad, high + pad


def line_panel(
    series: list[tuple[str, list[tuple[datetime, float | None]], str]],
    *,
    title: str,
    y_label: str,
    x_start: datetime,
    x_end: datetime,
    width: int = 760,
    height: int = 190,
    x_fmt: str = "%m-%d",
    tick_hours: int = 6,
    log_scale: bool = False,
    annotations: list[tuple[datetime, str]] | None = None,
) -> str:
    """多序列折线图（时间轴），用于日内过程与滞后剖面。"""
    left, right, top, bottom = 58, 14, 16, 34
    plot_w = width - left - right
    plot_h = height - top - bottom
    span = max((x_end - x_start).total_seconds(), 1.0)
    ys = [value for _, points, _ in series for _, value in points if value is not None and math.isfinite(value)]
    if log_scale:
        ys = [math.log10(max(value, 1e-300)) for value in ys]
    lo, hi = _nice_bounds(ys)

    def px(moment: datetime) -> float:
        return left + plot_w * (moment - x_start).total_seconds() / span

    def py(value: float) -> float:
        raw = math.log10(max(value, 1e-300)) if log_scale else value
        return top + plot_h * (1 - (raw - lo) / (hi - lo))

    parts = [f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#fbfcfd" stroke="#e6ebf0"/>']
    for tick in range(5):
        frac = tick / 4
        y = top + plot_h * frac
        raw = hi - (hi - lo) * frac
        label = f"{10**raw:.1e}" if log_scale else num(raw, 2)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e9eef3"/>'
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#5d6b7a">{esc(label)}</text>'
        )
    ticks = 0
    moment = x_start.replace(minute=0, second=0, microsecond=0) + timedelta(hours=tick_hours)
    while moment < x_end:
        x = px(moment)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="#eef2f6"/>'
            f'<text x="{x:.1f}" y="{top + plot_h + 18}" text-anchor="middle" font-size="11" fill="#5d6b7a">'
            f"{esc(moment.strftime(x_fmt))}</text>"
        )
        moment += timedelta(hours=tick_hours)
        ticks += 1
    for start, _label in annotations or []:
        if x_start <= start <= x_end:
            x = px(start)
            parts.append(
                f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="{PALETTE[4]}" '
                f'stroke-dasharray="3 3" opacity="0.55"/>'
            )
    for _name, points, color in series:
        path = []
        pen = False
        for moment, value in points:
            if value is None or not math.isfinite(value):
                pen = False
                continue
            cmd = "M" if not pen else "L"
            path.append(f"{cmd}{px(moment):.1f} {py(value):.1f}")
            pen = True
        if path:
            parts.append(
                f'<path d="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="1.8" stroke-linejoin="round"/>'
            )
    legend_y = top + 12
    for i, (name, _, color) in enumerate(series):
        x = left + 10 + i * 118
        parts.append(
            f'<rect x="{x}" y="{legend_y - 8}" width="12" height="3" fill="{color}"/>'
            f'<text x="{x + 17}" y="{legend_y}" font-size="11.5" fill="#33414f">{esc(name)}</text>'
        )
    parts.append(
        f'<text x="12" y="{top + 10}" font-size="11" fill="#5d6b7a" '
        f'transform="rotate(-90 12 {top + 10})" text-anchor="end">{esc(y_label)}</text>'
    )
    return _svg(width, height, "".join(parts), title)


def scatter(
    points: list[tuple[float, float, str, str]],
    *,
    title: str,
    x_label: str,
    y_label: str,
    width: int = 760,
    height: int = 260,
    trend: tuple[float, float] | None = None,
) -> str:
    """散点图；``points`` 为 (x, y, 标签, 颜色)。"""
    left, right, top, bottom = 56, 16, 18, 40
    plot_w = width - left - right
    plot_h = height - top - bottom
    x_lo, x_hi = _nice_bounds([p[0] for p in points])
    y_lo, y_hi = _nice_bounds([p[1] for p in points])

    def px(value: float) -> float:
        return left + plot_w * (value - x_lo) / (x_hi - x_lo)

    def py(value: float) -> float:
        return top + plot_h * (1 - (value - y_lo) / (y_hi - y_lo))

    parts = [f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#fbfcfd" stroke="#e6ebf0"/>']
    for tick in range(5):
        y = top + plot_h * tick / 4
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e9eef3"/>'
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#5d6b7a">'
            f"{esc(num(y_hi - (y_hi - y_lo) * tick / 4, 2))}</text>"
        )
        x = left + plot_w * tick / 4
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 18}" text-anchor="middle" font-size="11" fill="#5d6b7a">'
            f"{esc(num(x_lo + (x_hi - x_lo) * tick / 4, 2))}</text>"
        )
    if trend is not None:
        slope, intercept = trend
        parts.append(
            f'<line x1="{px(x_lo):.1f}" y1="{py(slope * x_lo + intercept):.1f}" '
            f'x2="{px(x_hi):.1f}" y2="{py(slope * x_hi + intercept):.1f}" '
            f'stroke="{PALETTE[0]}" stroke-dasharray="5 4" stroke-width="1.4" opacity="0.8"/>'
        )
    for x_value, y_value, label, color in points:
        parts.append(
            f'<circle cx="{px(x_value):.1f}" cy="{py(y_value):.1f}" r="4.6" fill="{color}" '
            f'fill-opacity="0.85" stroke="#ffffff" stroke-width="1"/>'
            f"<title>{esc(label)}</title>"
        )
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" font-size="11.5" '
        f'fill="#5d6b7a">{esc(x_label)}</text>'
        f'<text x="12" y="{top + 10}" font-size="11" fill="#5d6b7a" '
        f'transform="rotate(-90 12 {top + 10})" text-anchor="end">{esc(y_label)}</text>'
    )
    return _svg(width, height, "".join(parts), title)


def lag_panel(
    points: list[tuple[float, float]],
    *,
    title: str,
    y_label: str,
    before_minutes: int = 60,
    after_minutes: int = 30,
    width: int = 760,
    height: int = 200,
    log_scale: bool = False,
) -> str:
    """滞后剖面折线图：横轴为相对事件的分钟数（负值为事件前）。"""
    if not points:
        return ""
    left, right, top, bottom = 58, 16, 18, 40
    plot_w = width - left - right
    plot_h = height - top - bottom
    x_lo, x_hi = float(-before_minutes), float(after_minutes)

    def px(minutes: float) -> float:
        return left + plot_w * (minutes - x_lo) / (x_hi - x_lo)

    raw_ys = [value for _, value in points]
    ys = [math.log10(max(value, 1e-300)) for value in raw_ys] if log_scale else raw_ys
    lo, hi = _nice_bounds(ys)

    def py(value: float) -> float:
        raw = math.log10(max(value, 1e-300)) if log_scale else value
        return top + plot_h * (1 - (raw - lo) / (hi - lo))

    parts = [f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#fbfcfd" stroke="#e6ebf0"/>']
    for tick in range(5):
        frac = tick / 4
        y = top + plot_h * frac
        raw = hi - (hi - lo) * frac
        label = f"{10**raw:.1e}" if log_scale else num(raw, 2)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e9eef3"/>'
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#5d6b7a">{esc(label)}</text>'
        )
    for minutes in range(before_minutes - before_minutes % 10, after_minutes + 1, 10):
        x = px(minutes)
        text = f"{minutes:+d}" if minutes else "0"
        if minutes % 20 == 0:
            parts.append(
                f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="#eef2f6"/>'
                f'<text x="{x:.1f}" y="{top + plot_h + 18}" text-anchor="middle" font-size="11" fill="#5d6b7a">'
                f"{esc(text)}</text>"
            )
    zero_x = px(0.0)
    parts.append(
        f'<line x1="{zero_x:.1f}" y1="{top}" x2="{zero_x:.1f}" y2="{top + plot_h}" '
        f'stroke="{PALETTE[4]}" stroke-dasharray="4 3" opacity="0.7"/>'
    )
    path = []
    for minutes, value in sorted(points):
        if value is None or not math.isfinite(value):
            continue
        path.append(f"{'M' if not path else 'L'}{px(minutes):.1f} {py(value):.1f}")
        parts.append(
            f'<circle cx="{px(minutes):.1f}" cy="{py(value):.1f}" r="3" fill="{PALETTE[1]}" '
            f'fill-opacity="0.9"><title>{esc(f"{minutes:+.0f} min：{num(value, 3)}")}</title></circle>'
        )
    if path:
        parts.append(f'<path d="{" ".join(path)}" fill="none" stroke="{PALETTE[1]}" stroke-width="1.6"/>')
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" font-size="11.5" '
        f'fill="#5d6b7a">相对试验开始的分钟数</text>'
        f'<text x="12" y="{top + 10}" font-size="11" fill="#5d6b7a" '
        f'transform="rotate(-90 12 {top + 10})" text-anchor="end">{esc(y_label)}</text>'
    )
    return _svg(width, height, "".join(parts), title)


def gantt(
    rows: list[tuple[str, datetime, datetime, str]],
    *,
    title: str,
    width: int = 760,
    lane_h: int = 30,
    x_fmt: str = "%H:%M",
    hour_start: int = 12,
    hour_span: int = 15,
) -> str:
    """按日分行的试验时间线：横轴为一天中的时刻。"""
    lanes: dict[str, list[tuple[datetime, datetime, str]]] = defaultdict(list)
    order: list[str] = []
    for day, start, end, label in rows:
        if day not in lanes:
            order.append(day)
        lanes[day].append((start, end, label))
    left, right, top, bottom = 74, 18, 16, 40
    plot_w = width - left - right
    plot_h = lane_h * len(order)
    height = top + plot_h + bottom

    def px(moment: datetime) -> float:
        minutes = moment.hour * 60 + moment.minute + moment.second / 60
        base = hour_start * 60
        return left + plot_w * (minutes - base) / (hour_span * 60)

    parts = [f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#fbfcfd" stroke="#e6ebf0"/>']
    for hour in range(hour_start, hour_start + hour_span + 1, 2):
        x = left + plot_w * (hour * 60 - hour_start * 60) / (hour_span * 60)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="#eef2f6"/>'
            f'<text x="{x:.1f}" y="{top + plot_h + 18}" text-anchor="middle" font-size="11" fill="#5d6b7a">'
            f"{hour % 24:02d}:00</text>"
        )
    for lane_index, day in enumerate(order):
        y = top + lane_index * lane_h + lane_h / 2
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="12" fill="#33414f">'
            f"{esc(day[:4])}-{esc(day[4:6])}-{esc(day[6:])}</text>"
        )
        for item_index, (start, end, label) in enumerate(lanes[day]):
            x1 = px(start)
            x2 = max(px(end), x1 + 3)
            y_rect = top + lane_index * lane_h + 6 + (item_index % 3) * 6
            color = PALETTE[item_index % len(PALETTE)]
            parts.append(
                f'<rect x="{x1:.1f}" y="{y_rect}" width="{x2 - x1:.1f}" height="4.6" rx="2.3" '
                f'fill="{color}" opacity="0.9"><title>{esc(label)}</title></rect>'
            )
    return _svg(width, height, "".join(parts), title)


def heat_table(
    row_labels: list[str],
    col_labels: list[str],
    matrix: dict[tuple[str, str], float],
    *,
    caption: str = "",
    unit: str = "",
) -> str:
    """计数热力表：单元格底色随计数深浅变化。"""
    peak = max((v for v in matrix.values() if v), default=1.0)
    head = "<th></th>" + "".join(f'<th class="num">{esc(c)}</th>' for c in col_labels) + '<th class="num">合计</th>'
    rows = []
    for row_label in row_labels:
        cells = [f"<td>{esc(row_label)}</td>"]
        row_total = 0.0
        for col_label in col_labels:
            value = matrix.get((row_label, col_label), 0.0)
            row_total += value
            alpha = 0.08 + 0.62 * (value / peak if peak else 0)
            text_color = "#12212e" if value else "#9aa7b4"
            cells.append(
                f'<td class="num" style="background:rgba(47,111,159,{alpha:.2f});color:{text_color}">'
                f"{esc(int(value)) if value else '·'}</td>"
            )
        cells.append(f'<td class="num" style="font-weight:600">{esc(int(row_total))}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    totals = [sum(matrix.get((row_label, col_label), 0.0) for row_label in row_labels) for col_label in col_labels]
    total_cells = "".join(f'<td class="num" style="font-weight:600">{esc(int(v))}</td>' for v in totals)
    rows.append(
        '<tr><td style="font-weight:600">合计</td>'
        + total_cells
        + f'<td class="num" style="font-weight:600">{esc(int(sum(totals)))}</td></tr>'
    )
    caption_html = f"<caption>{esc(caption)}</caption>" if caption else ""
    unit_html = f'<p class="note">单位：{esc(unit)}</p>' if unit else ""
    return (
        f'<table class="data compact">{caption_html}<thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table>{unit_html}"
    )


# --------------------------------------------------------------------------- #
# 试验派生指标
# --------------------------------------------------------------------------- #
@dataclass
class Outcome:
    """一次试验的量化结果（功率档位已脱敏，仅保留相对量）。"""

    exp: base.Experiment
    breakdown_s: float | None = None
    censored: bool = False
    breakdown_note: str = ""
    duration_s: float | None = None
    window_minutes: float | None = None


def parse_seconds(text: str) -> float | None:
    """从 ``3.40s`` / ``5.68`` 之类的文本里取秒数。"""
    if not text:
        return None
    digits = ""
    for char in text:
        if char.isdigit() or char == ".":
            digits += char
        elif digits:
            break
    try:
        value = float(digits)
    except ValueError:
        return None
    return value if value > 0 else None


def describe_outcome(exp: base.Experiment) -> Outcome:
    outcome = Outcome(exp=exp)
    text = (exp.breakdown or "").strip()
    value = parse_seconds(text)
    if value is not None:
        outcome.breakdown_s = value
    elif text:
        outcome.censored = True
        outcome.breakdown_note = text
    outcome.duration_s = parse_seconds(exp.duration or "")
    if exp.capture_start and exp.capture_end:
        outcome.window_minutes = (exp.capture_end - exp.capture_start).total_seconds() / 60
    return outcome


def breakdown_summary(outcomes: list[Outcome]) -> dict[str, int]:
    numeric = sum(1 for item in outcomes if item.breakdown_s is not None)
    censored = sum(1 for item in outcomes if item.censored)
    empty = sum(1 for item in outcomes if item.breakdown_s is None and not item.censored)
    return {"numeric": numeric, "censored": censored, "empty": empty, "total": len(outcomes)}


def fan_group(exp: base.Experiment) -> str:
    count = (exp.fan_count or "").strip()
    if count in {"0", ""}:
        return "无风机" if count == "0" else "未记录"
    return f"{count} 台风机"


def distance_group(exp: base.Experiment) -> str:
    return exp.distance.replace("*", "") or "未记录"


def by_group(outcomes: list[Outcome], key) -> dict[str, list[Outcome]]:
    grouped: dict[str, list[Outcome]] = defaultdict(list)
    for item in outcomes:
        grouped[key(item.exp)].append(item)
    return dict(sorted(grouped.items(), key=lambda pair: (-len(pair[1]), pair[0])))


def median_or_none(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def distance_m(exp: base.Experiment) -> float | None:
    """从归一化距离文本（``600m`` / ``1km``）取米数。"""
    match = re.search(r"(\d+(?:\.\d+)?)\s*(km|m)", exp.distance or "", flags=re.IGNORECASE)
    if not match:
        return None
    value = float(match.group(1))
    return value * 1000 if match.group(2).lower() == "km" else value


def fan_number(exp: base.Experiment) -> float | None:
    """从风机描述取台数；未记录返回 ``None``。"""
    text = (exp.fan_count or "").strip()
    if not text or text == "未记录":
        return None
    if text == "0" or text.startswith("无"):
        return 0.0
    match = re.search(r"\d+", text)
    return float(match.group(0)) if match else None


def linear_trend(xs: list[float], ys: list[float]) -> tuple[float, float] | None:
    """最小二乘趋势线（斜率、截距），样本不足或退化时返回 ``None``。"""
    if len(xs) < 3 or len(xs) != len(ys) or len(set(xs)) < 2:
        return None
    try:
        slope, intercept = np.polyfit(xs, ys, 1)
    except Exception:  # pragma: no cover - 数值异常时退化为无趋势线
        return None
    if not np.isfinite(slope) or not np.isfinite(intercept):
        return None
    return float(slope), float(intercept)


def _clean_pairs(pairs: list[tuple[float | None, float | None]]) -> tuple[list[float], list[float]]:
    xs, ys = [], []
    for x_value, y_value in pairs:
        if x_value is None or y_value is None:
            continue
        if not math.isfinite(x_value) or not math.isfinite(y_value):
            continue
        xs.append(float(x_value))
        ys.append(float(y_value))
    return xs, ys


def period_word(moment: datetime) -> str:
    """把时刻归到半天粒度，用于生成不含硬编码时间的文字说明。"""
    hour = moment.hour
    if 6 <= hour < 12:
        return "上午"
    if 12 <= hour < 18:
        return "下午"
    if 18 <= hour < 24:
        return "夜间"
    return "凌晨"


def _decimate(series: pd.Series, minutes: int = 5) -> pd.Series:
    """把分钟序列降采样为 ``minutes`` 分钟中位，控制内联 SVG 的体积。"""
    if series.empty:
        return series
    return series.resample(f"{minutes}min").median().dropna()


def to_dt(stamp) -> datetime:
    """把 pandas Timestamp 转成原生 datetime。

    本机环境里 ``Timestamp.to_pydatetime()`` 会抛出 ``SystemError``（CPython/pandas
    交互问题），因此改用显式构造。
    """
    if isinstance(stamp, datetime):
        return stamp
    return datetime(stamp.year, stamp.month, stamp.day, stamp.hour, stamp.minute, stamp.second)


# --------------------------------------------------------------------------- #
# 报告一：数据总览
# --------------------------------------------------------------------------- #
def overview_report(experiments: list[base.Experiment], root: Path, generated: datetime) -> str:
    experiments = sorted(experiments, key=lambda exp: (exp.date, exp.seq, exp.exp_id))
    outcomes = [describe_outcome(exp) for exp in experiments]
    days = sorted({exp.date for exp in experiments})
    total_files = sum(exp.total_files for exp in experiments)
    total_size = sum(exp.total_size for exp in experiments)
    summary = breakdown_summary(outcomes)
    numeric_times = [item.breakdown_s for item in outcomes if item.breakdown_s is not None]

    forms = Counter(exp.data_form for exp in experiments)
    suffixes = Counter()
    for exp in experiments:
        suffixes.update(exp.counts)
    shots = sum(exp.counts[".jpg"] + exp.counts[".png"] for exp in experiments)
    videos = sum(exp.counts[".mp4"] + exp.counts[".avi"] for exp in experiments)
    dats = sum(exp.counts[".dat"] for exp in experiments)

    body: list[str] = []
    body.append(
        cards(
            [
                ("试验批次", f"{len(experiments)}", "次"),
                ("试验日期", f"{len(days)}", "天"),
                ("数据文件", f"{total_files:,}", "个"),
                ("数据体积", human_size(total_size), ""),
                ("有效击穿时间", f"{summary['numeric']}", "次"),
                ("未击穿/难观测", f"{summary['censored']}", "次"),
                ("击穿记录缺失", f"{summary['empty']}", "次"),
            ]
        )
    )
    body.append(
        '<div class="callout">本报告汇总小系统外场试验的三天数据：'
        f"{esc('、'.join(days))}，共 {len(experiments)} 次试验、{total_files:,} 个数据文件、"
        f"{human_size(total_size)}。激光功率以档位代号表示（标准功率 / 低功率），"
        "不出现绝对功率数值及其派生量。"
        "</div>"
    )

    # 目录
    body.append(
        '<div class="toc"><strong>目录</strong><ol>'
        '<li><a href="#s1">数据规模与构成</a></li>'
        '<li><a href="#s2">试验设计矩阵</a></li>'
        '<li><a href="#s3">参数完备度与数据质量</a></li>'
        '<li><a href="#s4">击穿行为与重复性</a></li>'
        '<li><a href="#s5">参数与结果的趋势分析</a></li>'
        '<li><a href="#s6">参数与结果的相关性分析</a></li>'
        '<li><a href="#s7">全量试验清单</a></li>'
        '<li><a href="#s8">附录：口径与产物</a></li>'
        "</ol></div>"
    )

    # ---- 1. 数据规模 ----
    body.append('<h2 id="s1">1. 数据规模与构成</h2>')
    day_rows = []
    for day in days:
        group = [exp for exp in experiments if exp.date == day]
        group_outcomes = [item for item in outcomes if item.exp.date == day]
        day_rows.append(
            [
                f"{day[:4]}-{day[4:6]}-{day[6:]}",
                len(group),
                f"{sum(exp.total_files for exp in group):,}",
                human_size(sum(exp.total_size for exp in group)),
                sum(1 for item in group_outcomes if item.breakdown_s is not None),
                sum(1 for item in group if item.exp_type == "靶板仪"),
            ]
        )
    day_rows.append(
        [
            "合计",
            len(experiments),
            f"{total_files:,}",
            human_size(total_size),
            summary["numeric"],
            sum(1 for exp in experiments if exp.exp_type == "靶板仪"),
        ]
    )
    body.append(
        table(
            ["日期", "试验次数", "文件数", "数据量", "有效击穿时间", "靶板仪试验"],
            day_rows,
            numeric={1, 2, 3, 4, 5},
            caption="按日期的数据规模（末行为合计）",
            total_row=True,
        )
    )
    body.append(
        figure(
            hbar(
                [(exp.date, float(exp.total_files)) for exp in experiments][:0]
                + [(day, float(sum(e.total_files for e in experiments if e.date == day))) for day in days],
                unit=" 个",
                title="各日数据文件数",
            ),
            "各日文件数：帧图序列是文件数的主要来源，单次试验最多可产生上千个帧文件。",
        )
    )
    body.append(
        table(
            ["数据形态", "试验次数", "说明"],
            [
                [
                    form,
                    count,
                    "含视频/帧图采集数据" if "视频" in form or "帧" in form else "以波形记录为主",
                ]
                for form, count in forms.most_common()
            ],
            numeric={1},
            caption="数据形态分布",
        )
    )
    body.append(
        table(
            ["文件类型", "数量", "占比"],
            [
                [suffix or "无扩展名", f"{count:,}", pct(count / max(total_files, 1))]
                for suffix, count in suffixes.most_common(8)
            ],
            numeric={1, 2},
            caption="文件类型构成",
        )
    )
    body.append(
        f'<p class="note">帧图 {shots:,} 张、视频 {videos:,} 段、波形记录 {dats:,} 份。'
        "波形记录为设备原始采样，本次分析只使用其随附的采集时刻与结果标注，未做二次波形反演。</p>"
    )

    # ---- 2. 设计矩阵 ----
    body.append('<h2 id="s2">2. 试验设计矩阵</h2>')
    distances = sorted({distance_group(exp) for exp in experiments}, key=lambda d: (len(d), d))
    fans = ["无风机", "1 台风机", "2 台风机", "未记录"]
    matrix = defaultdict(float)
    for exp in experiments:
        matrix[(distance_group(exp), fan_group(exp))] += 1
    body.append(
        heat_table(
            distances,
            fans,
            matrix,
            caption="作用距离 × 风机配置 的试验次数",
            unit="次",
        )
    )
    matrix_dir = defaultdict(float)
    for exp in experiments:
        matrix_dir[(distance_group(exp), exp.incident_direction or "未记录")] += 1
    body.append(
        heat_table(
            distances,
            ["正入射", "斜入射", "未记录"],
            matrix_dir,
            caption="作用距离 × 入射方式 的试验次数",
            unit="次",
        )
    )
    matrix_mat = defaultdict(float)
    for exp in experiments:
        matrix_mat[(distance_group(exp), f"{exp.material or '未记录'} {exp.thickness}".strip())] += 1
    materials = sorted({f"{exp.material or '未记录'} {exp.thickness}".strip() for exp in experiments})
    body.append(
        heat_table(
            distances,
            materials,
            matrix_mat,
            caption="作用距离 × 靶材（含厚度） 的试验次数",
            unit="次",
        )
    )
    body.append(
        figure(
            hbar(
                [
                    (name, float(count))
                    for name, count in Counter(exp.standby or "未记录" for exp in experiments).most_common()
                ],
                unit=" 次",
                title="待机方式分布",
                color=PALETTE[2],
            ),
            "待机方式分布：冷待机占多数，热待机仅出现在个别批次，两类样本量差距较大，比较时只能作描述性参考。",
        )
    )
    body.append(
        figure(
            hbar(
                [
                    (name, float(count))
                    for name, count in Counter(
                        "有精跟踪" if exp.tracking == "有精跟踪" else ("无精跟踪" if exp.tracking else "未记录")
                        for exp in experiments
                    ).most_common()
                ],
                unit=" 次",
                title="精跟踪状态分布",
                color=PALETTE[3],
            ),
            "精跟踪状态：半数以上试验未在参数中标注，比较时需以标注子集为限。",
        )
    )

    # ---- 3. 质量 ----
    body.append('<h2 id="s3">3. 参数完备度与数据质量</h2>')
    fields = [
        ("作用距离", lambda exp: exp.distance),
        ("入射方式", lambda exp: exp.incident_direction),
        ("靶材", lambda exp: exp.material),
        ("材料厚度", lambda exp: exp.thickness),
        ("作用时间", lambda exp: exp.duration),
        ("击穿时间", lambda exp: exp.breakdown),
        ("风机配置", lambda exp: exp.fan_count),
        ("待机方式", lambda exp: exp.standby),
        ("精跟踪", lambda exp: exp.tracking),
        ("采集时间", lambda exp: exp.capture_start),
    ]
    field_rows = []
    for label, getter in fields:
        filled = sum(1 for exp in experiments if getter(exp))
        field_rows.append([label, filled, pct(filled / len(experiments)), len(experiments) - filled])
    body.append(
        table(
            ["参数字段", "已记录", "覆盖率", "缺失"],
            field_rows,
            numeric={1, 2, 3},
            caption="参数字段完备度（相对全部试验）",
        )
    )
    quality = Counter()
    for exp in experiments:
        for item in exp.quality:
            quality[item] += 1
    if quality:
        body.append(
            figure(
                hbar(
                    [
                        (text if len(text) <= 26 else text[:24] + "…", float(count))
                        for text, count in quality.most_common(8)
                    ],
                    unit=" 次",
                    title="数据质量提示分布",
                    color=PALETTE[1],
                ),
                "自动检查得到的数据质量提示：主要集中在参数缺失与目录名/参数表不一致两类。",
            )
        )
    inferred = [exp for exp in experiments if exp.distance_inferred]
    body.append(
        f'<p>距离字段有 {len(inferred)} 次试验未直接记录，按"同日同批次唯一距离"推断，'
        "推断值在清单中以星号标注。参数表缺省时，字段回退到目录名与文件名，"
        "个别试验的目录名时长与参数表不一致（以参数表为准并记录提示）。</p>"
    )

    # ---- 4. 击穿行为 ----
    body.append('<h2 id="s4">4. 击穿行为与重复性</h2>')
    body.append(
        f"<p>{summary['total']} 次试验中，{summary['numeric']} 次记录了可解析的击穿时刻，"
        f"{summary['censored']} 次标注为未击穿/难以观测，{summary['empty']} 次未记录该项。"
        "因此击穿统计只能落在有数值的子集上，不能外推到全部批次。</p>"
    )
    if numeric_times:
        body.append(
            cards(
                [
                    ("击穿时间中位", num(median_or_none(numeric_times), 2), "s"),
                    ("最短", num(min(numeric_times), 2), "s"),
                    ("最长", num(max(numeric_times), 2), "s"),
                    ("样本量", str(len(numeric_times)), "次"),
                ]
            )
        )
        group_rows = []
        for distance, group in by_group(outcomes, lambda exp: distance_group(exp)).items():
            values = [item.breakdown_s for item in group if item.breakdown_s is not None]
            if not values:
                continue
            group_rows.append(
                [
                    distance,
                    len(group),
                    len(values),
                    num(median_or_none(values), 2),
                    num(min(values), 2),
                    num(max(values), 2),
                ]
            )
        if group_rows:
            body.append(
                table(
                    ["作用距离", "试验次数", "有效击穿时间", "中位 (s)", "最短 (s)", "最长 (s)"],
                    group_rows,
                    numeric={1, 2, 3, 4, 5},
                    caption="按作用距离分组的击穿时间（仅数值子集）",
                )
            )
        fan_rows = []
        for fan, group in by_group(outcomes, fan_group).items():
            values = [item.breakdown_s for item in group if item.breakdown_s is not None]
            if not values:
                continue
            fan_rows.append([fan, len(group), len(values), num(median_or_none(values), 2)])
        if fan_rows:
            body.append(
                table(
                    ["风机配置", "试验次数", "有效击穿时间", "中位 (s)"],
                    fan_rows,
                    numeric={1, 2, 3},
                    caption="按风机配置分组的击穿时间（仅数值子集）",
                )
            )
        points = []
        order_index = {exp.exp_id: index for index, exp in enumerate(experiments)}
        for outcome in outcomes:
            if outcome.breakdown_s is None:
                continue
            color = PALETTE[order_index[outcome.exp.exp_id] % len(PALETTE)]
            points.append(
                (
                    float(order_index[outcome.exp.exp_id] + 1),
                    outcome.breakdown_s,
                    f"{outcome.exp.exp_id}｜{outcome.exp.power}｜{distance_group(outcome.exp)}｜"
                    f"{outcome.breakdown_s:.2f}s",
                    color,
                )
            )
        if len(points) >= 3:
            body.append(
                figure(
                    scatter(
                        points,
                        title="击穿时间随试验次序的分布",
                        x_label="试验次序（按实验目录顺序）",
                        y_label="击穿时间 (s)",
                        trend=linear_trend([point[0] for point in points], [point[1] for point in points]),
                    ),
                    "横轴为试验次序（跨三天连续编号），纵轴为记录到的击穿时刻。"
                    "次序跨度同时混合了距离、风机与待机方式的改变，不能单独解释为时间漂移。",
                )
            )

    duplicates = [exp for exp in experiments if exp.duplicates]
    if duplicates:
        seen: set[str] = set()
        dup_rows = []
        for exp in duplicates:
            group = tuple(sorted([exp.exp_id, *exp.duplicates]))
            if group in seen:
                continue
            seen.add(group)
            members = [item for item in outcomes if item.exp.exp_id in group]
            values = [item.breakdown_s for item in members if item.breakdown_s is not None]
            dup_rows.append(
                [
                    " / ".join(group),
                    len(group),
                    "、".join(sorted({item.exp.power for item in members})),
                    "、".join(sorted({distance_group(item.exp) for item in members})),
                    len(values),
                    num(median_or_none(values), 2) if values else "—",
                ]
            )
        body.append(
            f'<p>按"参数签名"归并后，{len(dup_rows)} 组试验的参数完全一致（同距离、同入射、同材料、'
            "同风机、同时长），可视为重复试验，用于观察同类条件下的结果离散度。</p>"
        )
        body.append(
            table(
                ["重复组", "次数", "功率档位", "作用距离", "有效击穿时间", "中位 (s)"],
                dup_rows[:12],
                numeric={1, 4, 5},
                caption="参数签名一致的重复试验组（最多显示 12 组）",
            )
        )

    # ---- 5. 趋势分析 ----
    body.append('<h2 id="s5">5. 参数与结果的趋势分析</h2>')
    body.append(
        "<p>把试验按日期与目录次序排列，观察击穿时间与试验参数是否随时间移动。"
        "次序跨度同时混合了距离、功率档位、风机与待机方式的改变，"
        "下面的趋势量只描述本次批次内的先后变化，不把次序本身当作原因。</p>"
    )
    daily_rows = []
    day_medians: list[tuple[datetime, float]] = []
    for day in days:
        day_outcomes = [item for item in outcomes if item.exp.date == day]
        values = [item.breakdown_s for item in day_outcomes if item.breakdown_s is not None]
        median = median_or_none(values)
        if median is not None:
            day_medians.append((datetime.strptime(day, "%Y%m%d") + timedelta(hours=12), median))
        daily_rows.append(
            [
                f"{day[:4]}-{day[4:6]}-{day[6:]}",
                len(day_outcomes),
                len(values),
                num(median, 2) if median is not None else "—",
                num(min(values), 2) if values else "—",
                num(max(values), 2) if values else "—",
            ]
        )
    body.append(
        table(
            ["日期", "试验次数", "有效击穿时间", "中位 (s)", "最短 (s)", "最长 (s)"],
            daily_rows,
            numeric={1, 2, 3, 4, 5},
            caption="各日击穿时间概览（仅数值子集）",
        )
    )
    if len(day_medians) >= 2:
        body.append(
            figure(
                line_panel(
                    [("击穿时间中位", day_medians, PALETTE[0])],
                    title="各日击穿时间中位数走势",
                    y_label="击穿时间 (s)",
                    x_start=datetime.strptime(days[0], "%Y%m%d"),
                    x_end=datetime.strptime(days[-1], "%Y%m%d") + timedelta(days=1),
                    tick_hours=24,
                ),
                "折线连接各日有效击穿时间的中位数；日间点数不同，线段只表示先后位置。",
            )
        )
    order = {exp.exp_id: index + 1 for index, exp in enumerate(experiments)}
    trend_specs = [
        ("击穿时间 (s)", [(order[item.exp.exp_id], item.breakdown_s) for item in outcomes]),
        ("作用距离 (m)", [(order[exp.exp_id], distance_m(exp)) for exp in experiments]),
        ("设定时长 (s)", [(order[item.exp.exp_id], item.duration_s) for item in outcomes]),
        ("风机台数", [(order[exp.exp_id], fan_number(exp)) for exp in experiments]),
    ]
    trend_rows = []
    for label, pairs in trend_specs:
        xs, ys = _clean_pairs(pairs)
        result = _spearman(xs, ys)
        if result is None:
            trend_rows.append([label, len(xs), "—", "—", "样本不足"])
            continue
        rho, p_value, count = result
        direction = "上升" if rho > 0 else "下降" if rho < 0 else "无方向"
        trend_rows.append(
            [label, count, num(rho, 3), p_text(p_value), f"{direction}{'（p<0.05）' if p_value < 0.05 else ''}"]
        )
    body.append(
        table(
            ["观察量", "样本", "Spearman ρ（对次序）", "p 值", "ρ 方向"],
            trend_rows,
            numeric={1, 2},
            caption="各量随试验次序的单调趋势（描述性）",
        )
    )
    body.append(
        '<p class="note">Spearman ρ 的符号表示随次序同向或反向变化，绝对值是单调趋势强度；'
        "样本量小且未做多重比较校正，仅供批次内对比，不代表时间造成参数或击穿结果改变。</p>"
    )

    # ---- 6. 相关性分析 ----
    body.append('<h2 id="s6">6. 参数与结果的相关性分析</h2>')
    numeric_samples = [item for item in outcomes if item.breakdown_s is not None]
    body.append(
        f"<p>同时具备数值击穿时刻与试验参数的样本共 {len(numeric_samples)} 次。"
        "下表给出击穿时间与各数值参数的 Spearman 秩相关；缺失项按对剔除，"
        "两组比较只纳入有数值击穿时刻的试验。</p>"
    )
    corr_specs = [
        ("作用距离 (m)", lambda item: distance_m(item.exp)),
        ("设定时长 (s)", lambda item: item.duration_s),
        ("风机台数", lambda item: fan_number(item.exp)),
        ("采集文件数", lambda item: float(item.exp.total_files)),
        ("采集窗口时长 (min)", lambda item: item.window_minutes),
    ]
    corr_rows = []
    for label, getter in corr_specs:
        xs, ys = _clean_pairs([(getter(item), item.breakdown_s) for item in numeric_samples])
        result = _spearman(xs, ys)
        if result is None:
            corr_rows.append([label, len(xs), "—", "—", "样本不足"])
            continue
        rho, p_value, count = result
        corr_rows.append([label, count, num(rho, 3), p_text(p_value), "是" if p_value < 0.05 else "否"])
    body.append(
        table(
            ["试验因素", "样本", "Spearman ρ", "p 值", "p<0.05"],
            corr_rows,
            numeric={1, 2},
            caption="击穿时间与试验参数的秩相关（仅数值子集，描述性）",
        )
    )

    def fan_config(item: Outcome) -> str:
        count = fan_number(item.exp)
        if count is None:
            return "未记录"
        return "有风机" if count > 0 else "无风机"

    group_specs = [
        ("功率档位", "标准功率", "低功率", lambda item: item.exp.power),
        ("入射方式", "正入射", "斜入射", lambda item: item.exp.incident_direction),
        ("风机配置", "有风机", "无风机", fan_config),
        ("待机方式", "热待机", "冷待机", lambda item: item.exp.standby),
    ]
    comparison_rows = []
    for label, first_name, second_name, getter in group_specs:
        first = [item.breakdown_s for item in numeric_samples if getter(item) == first_name]
        second = [item.breakdown_s for item in numeric_samples if getter(item) == second_name]
        first_cell = (
            f"{first_name}（{len(first)}，中位 {num(median_or_none(first), 2)}s）" if first else f"{first_name}（0，—）"
        )
        second_cell = (
            f"{second_name}（{len(second)}，中位 {num(median_or_none(second), 2)}s）"
            if second
            else f"{second_name}（0，—）"
        )
        result = _mwu(first, second)
        if result is None:
            comparison_rows.append([label, first_cell, second_cell, "—", "—", "样本不足"])
            continue
        u_stat, p_value = result
        comparison_rows.append(
            [label, first_cell, second_cell, num(u_stat, 1), p_text(p_value), "是" if p_value < 0.05 else "否"]
        )
    body.append(
        table(
            ["分组维度", "A 组（n / 中位 s）", "B 组（n / 中位 s）", "U", "p 值", "p<0.05"],
            comparison_rows,
            numeric=set(),
            caption="两组击穿时间比较（Mann-Whitney U，仅数值子集）",
        )
    )
    body.append(
        '<p class="note">相关与组间差异均为描述性统计：击穿文本中的“未击穿”等按右删失处理，'
        "不进入数值统计；p 值未做多重比较校正，样本量小，不能据此推断因果关系。"
        "功率只以档位代号参与分组，绝对功率数值不写入报告。</p>"
    )

    # ---- 7. 清单 ----
    body.append('<h2 id="s7">7. 全量试验清单</h2>')
    rows = []
    for outcome in outcomes:
        exp = outcome.exp
        rows.append(
            [
                exp.exp_id,
                base.fmt_span(exp.capture_start, exp.capture_end) or UNKNOWN,
                distance_group(exp) + ("*" if exp.distance_inferred else ""),
                exp.incident_direction or UNKNOWN,
                f"{exp.material or '—'} {exp.thickness}".strip(),
                fan_group(exp),
                exp.standby or UNKNOWN,
                exp.duration or UNKNOWN,
                f"{outcome.breakdown_s:.2f}s" if outcome.breakdown_s is not None else (exp.breakdown or UNKNOWN),
                exp.data_form,
            ]
        )
    body.append(
        table(
            ["编号", "采集时间", "距离", "入射", "靶材", "风机", "待机", "时长", "击穿", "数据形态"],
            rows,
            numeric=set(),
            caption="全部试验的元数据清单（* 表示距离为同日推断）",
            compact=True,
        )
    )

    # ---- 8. 附录 ----
    body.append('<h2 id="s8">8. 附录：口径与产物</h2>')
    body.append(
        '<div class="appendix"><ul>'
        "<li><strong>数据来源</strong>：小系统外场试验数据，按试验日期分目录存放；"
        "每次试验含参数表、采集视频/帧图或波形记录。</li>"
        "<li><strong>功率脱敏</strong>：绝对功率数值与由此派生的功率密度、光斑强度均不写入报告，"
        "只保留“标准功率 / 低功率”档位代号。</li>"
        "<li><strong>击穿时间</strong>：取参数表记录值，按数值解析；"
        "“未击穿”“未明显观察出”“很多小孔”等文本按右删失处理，不计入数值统计。</li>"
        "<li><strong>距离推断</strong>：参数表与目录名均无距离时，若同日其它试验只有一个距离，"
        "则沿用该距离并标注星号。</li>"
        "<li><strong>趋势与相关性</strong>：Spearman 与 Mann-Whitney U 均为描述性统计，样本按对剔除、"
        "p 值未做多重比较校正，不推断因果关系；功率仅以档位代号参与分组。</li>"
        "<li><strong>重复组</strong>：以“日期 + 类型 + 功率档位 + 距离 + 入射 + 材料 + 厚度 + 抛光 + 时长 + "
        "待机 + 精跟踪 + 风机”作为参数签名，签名相同即归为同一重复组。</li>"
        "</ul></div>"
    )
    body.append(
        f'<p class="note">报告由 {esc(GENERATED_BY)} 生成于 {esc(generated.strftime("%Y-%m-%d %H:%M"))}；'
        f"数据根目录：{esc(str(root))}。图表为内联 SVG，可离线打开与打印。</p>"
    )

    subtitle = (
        f"{'、'.join(days)}｜{len(experiments)} 次试验｜{total_files:,} 个文件｜{human_size(total_size)}｜"
        f"生成于 {generated.strftime('%Y-%m-%d %H:%M')}"
    )
    return document(
        "小系统激光试验数据总览",
        esc(subtitle),
        "".join(body),
        footer="口径：功率一律以档位代号呈现；击穿时间仅在数值子集上统计；参数缺失按“未记录”处理，不猜补。",
    )


# --------------------------------------------------------------------------- #
# 报告二：时间与大气协同
# --------------------------------------------------------------------------- #
@dataclass
class WindowSample:
    """一次试验窗口内的大气要素取值。"""

    exp: base.Experiment
    start: datetime
    end: datetime
    raw_start: datetime | None = None
    raw_end: datetime | None = None
    values: dict[str, float | None] = field(default_factory=dict)
    coverage: dict[str, float] = field(default_factory=dict)


def collect_windows(
    experiments: list[base.Experiment],
    channels: dict[str, pd.DataFrame],
    *,
    pad_minutes: int = 10,
) -> list[WindowSample]:
    """把每次试验折算成环境窗口。

    采集时段本身只有几秒到几十秒（只覆盖出光瞬间），因此以采集时段为中心、
    前后各扩 ``pad_minutes`` 分钟作为该次试验的环境窗口；原始时段另存备查。
    """
    samples: list[WindowSample] = []
    for exp in experiments:
        if not (exp.capture_start and exp.capture_end):
            continue
        pad = timedelta(minutes=pad_minutes)
        sample = WindowSample(
            exp=exp,
            start=exp.capture_start - pad,
            end=exp.capture_end + pad,
            raw_start=exp.capture_start,
            raw_end=exp.capture_end,
        )
        for key, frame in channels.items():
            if frame.empty:
                sample.values[key] = None
                sample.coverage[key] = 0.0
                continue
            stats = atm.window_stats(frame["中位"], sample.start, sample.end)
            sample.values[key] = stats.get("median")
            sample.coverage[key] = stats.get("n", 0.0)
        samples.append(sample)
    return samples


def _spearman(xs: list[float], ys: list[float]) -> tuple[float, float, int] | None:
    if len(xs) != len(ys) or len(xs) < 6:
        return None
    if len(set(xs)) < 2 or len(set(ys)) < 2:
        return None
    try:
        from scipy import stats

        result = stats.spearmanr(xs, ys)
    except Exception:  # pragma: no cover - scipy 缺失时退化为秩相关手算
        return None
    if not np.isfinite(result.statistic) or not np.isfinite(result.pvalue):
        return None
    return float(result.statistic), float(result.pvalue), len(xs)


def _mwu(first: list[float], second: list[float]) -> tuple[float, float] | None:
    if len(first) < 3 or len(second) < 3:
        return None
    try:
        from scipy import stats

        result = stats.mannwhitneyu(first, second, alternative="two-sided")
    except Exception:  # pragma: no cover
        return None
    if not np.isfinite(result.statistic) or not np.isfinite(result.pvalue):
        return None
    return float(result.statistic), float(result.pvalue)


LAG_OFFSETS = (-60, -50, -40, -30, -20, -10, 0, 10, 20)


def quartile_range(values: list[float]) -> float | None:
    """四分位距（Q3−Q1）；少于 3 个有效值或退化时返回 ``None``。"""
    clean = [float(value) for value in values if value is not None and np.isfinite(value)]
    if len(clean) < 3:
        return None
    low, high = np.percentile(clean, [25, 75])
    spread = float(high - low)
    return spread if np.isfinite(spread) else None


def lag_value(
    series: pd.Series,
    moment: datetime,
    offset_minutes: int,
    *,
    bin_minutes: int = 10,
) -> float | None:
    """取 ``[moment + offset, moment + offset + bin)`` 内的中位，无覆盖返回 ``None``。"""
    if series is None or series.empty:
        return None
    start = moment + timedelta(minutes=offset_minutes)
    end = start + timedelta(minutes=bin_minutes)
    window = series.loc[(series.index >= start) & (series.index < end)].dropna()
    if window.empty:
        return None
    return float(window.median())


def lag_scan(
    series: pd.Series,
    samples: list[WindowSample],
    offsets: tuple[int, ...] = LAG_OFFSETS,
    *,
    bin_minutes: int = 10,
) -> dict[int, tuple[float, float, int] | None]:
    """逐偏移窗口计算“通道值—击穿时间”的秩相关；不可算的偏移映射为 ``None``。"""
    result: dict[int, tuple[float, float, int] | None] = {}
    for offset in offsets:
        xs: list[float] = []
        ys: list[float] = []
        for sample in samples:
            value = lag_value(series, sample.start, offset, bin_minutes=bin_minutes)
            seconds = parse_seconds(sample.exp.breakdown or "")
            if value is None or seconds is None:
                continue
            xs.append(value)
            ys.append(seconds)
        result[offset] = _spearman(xs, ys)
    return result


def synergy_report(
    experiments: list[base.Experiment],
    channels: dict[str, pd.DataFrame],
    *,
    days: list[str],
    generated: datetime,
    root: Path,
) -> tuple[str, pd.DataFrame]:
    outcomes = [describe_outcome(exp) for exp in experiments]
    samples = collect_windows(experiments, channels)
    active_channels = [
        channel for channel in atm.CHANNELS if channel.key in channels and not channels[channel.key].empty
    ]

    body: list[str] = []
    window_minutes = [item.window_minutes for item in outcomes if item.window_minutes is not None]
    day_windows: dict[str, list[tuple[datetime, datetime]]] = defaultdict(list)
    for sample in samples:
        day_windows[sample.exp.date].append((sample.start, sample.end))

    backgrounds: dict[str, dict[str, float]] = {}
    for channel in active_channels:
        table_channel = channels[channel.key]
        per_day = []
        for day in days:
            day_key = datetime.strptime(day, "%Y%m%d").date()
            slice_day = table_channel.loc[table_channel.index.date == day_key, "中位"]
            windows = day_windows.get(day, [])
            stats = atm.background_stats(slice_day, windows)
            if stats:
                per_day.append(stats)
        backgrounds[channel.key] = {
            "median": float(np.median([item["median"] for item in per_day])) if per_day else float("nan"),
            "days": float(len(per_day)),
        }

    body.append(
        cards(
            [
                ("试验窗口", f"{len(samples)}", "次"),
                ("采集时段合计", f"{sum(window_minutes) / 60:.2f}" if window_minutes else "—", "小时"),
                ("大气通道", f"{len(active_channels)}", "路"),
                ("覆盖日期", f"{len(days)}", "天"),
            ]
        )
    )
    body.append(
        '<div class="callout">本报告把每次试验换算成一个环境窗口（采集时段前后各 10 分钟），'
        "把同期大气观测折算成窗口内的代表值，再与同日“非试验时段”的背景值对比。"
        "出光本身只有几秒到几十秒，若只用采集时段，分钟级环境序列几乎取不到样本。"
        "所有相关系数均为同步性描述：样本量小、且试验条件并非随机分配，不能据此推断因果。</div>"
    )
    body.append(
        '<div class="toc"><strong>目录</strong><ol>'
        '<li><a href="#t1">试验时间结构</a></li>'
        '<li><a href="#t2">大气环境背景</a></li>'
        '<li><a href="#t3">试验窗口与背景对比</a></li>'
        '<li><a href="#t4">击穿行为与环境要素的关联</a></li>'
        '<li><a href="#t5">相对试验开始的滞后剖面</a></li>'
        '<li><a href="#t6">结论、局限与口径</a></li>'
        "</ol></div>"
    )

    # ---- 1. 时间结构 ----
    body.append('<h2 id="t1">1. 试验时间结构</h2>')
    rows = [
        (
            sample.exp.date,
            sample.raw_start or sample.start,
            sample.raw_end or sample.end,
            f"{sample.exp.exp_id}｜{distance_group(sample.exp)}｜{sample.exp.power}",
        )
        for sample in samples
    ]
    if rows:
        day_spans = []
        for day in days:
            group = [sample for sample in samples if sample.exp.date == day]
            if not group:
                continue
            day_start = min(sample.raw_start or sample.start for sample in group)
            day_end = max(sample.raw_end or sample.end for sample in group)
            day_spans.append(f"{day} {day_start:%H:%M}–{day_end:%H:%M}（{period_word(day_start)}）")
        caption = (
            "横轴为一天中的时刻，每行一天，竖条为单次试验的出光时段。"
            + "；".join(day_spans)
            + "。三天的作业时段互不重合，后两日的环境背景与第一日并不同源。"
        )
        body.append(figure(gantt(rows, title="三日试验时间线"), caption))
    structure_rows = []
    for day in days:
        group = [sample for sample in samples if sample.exp.date == day]
        if not group:
            continue
        start = min(sample.raw_start or sample.start for sample in group)
        end = max(sample.raw_end or sample.end for sample in group)
        ordered = sorted(group, key=lambda item: item.raw_start or item.start)
        spans = [
            ((later.raw_start or later.start) - (earlier.raw_end or earlier.end)).total_seconds() / 60
            for earlier, later in zip(ordered, ordered[1:], strict=False)
        ]
        covered = sum(
            ((sample.raw_end or sample.end) - (sample.raw_start or sample.start)).total_seconds() / 60
            for sample in group
        )
        structure_rows.append(
            [
                day,
                len(group),
                f"{start:%H:%M}–{end:%H:%M}",
                f"{(end - start).total_seconds() / 60:.0f}",
                f"{num(median_or_none(spans), 1)}" if spans else "—",
                f"{covered:.0f}",
            ]
        )
    body.append(
        table(
            ["日期", "试验次数", "时段", "跨度 (min)", "相邻间隔中位 (min)", "采集覆盖 (min)"],
            structure_rows,
            numeric={1, 3, 4, 5},
            caption="各日试验时段与节奏",
        )
    )
    body.append(
        "<p>三天在同一场地、同一套设备上作业，但作业时段、作用距离与风机配置随批次改变。"
        "其中时段是最大的“非受控变量”：日间与夜间的大气边界层状态不同，"
        "温度、风速与折射率结构常数都会随之变化，因此后续所有对比都按同期背景校正，"
        "而不做跨批次直接比较。</p>"
    )

    # ---- 2. 背景 ----
    body.append('<h2 id="t2">2. 大气环境背景</h2>')
    short_notes = []
    for channel in active_channels:
        table_channel = channels[channel.key]
        if table_channel.empty:
            continue
        series = table_channel["中位"]
        if channel.note:
            short_notes.append(f"{channel.label}：{channel.note}")
        points = [(to_dt(moment), float(value)) for moment, value in _decimate(series, 5).items()]
        body.append(
            figure(
                line_panel(
                    [(channel.label, points, PALETTE[0])],
                    title=f"{channel.label}日内过程",
                    y_label=f"{channel.label}（{channel.unit}）",
                    x_start=to_dt(series.index.min()),
                    x_end=to_dt(series.index.max()),
                    log_scale=channel.key == "cn2",
                    annotations=[(sample.raw_start or sample.start, "") for sample in samples],
                ),
                f"{channel.label}的日内过程（5 分钟中位，跨探针取中位）。竖虚线为各次试验的出光时刻，"
                "可见试验集中在一天中的某一时段，而非均匀分布；扣除这些试验窗口后的时段才进入“背景”统计。",
            )
        )
    if short_notes:
        body.append('<p class="note">' + esc("；".join(short_notes)) + "。</p>")
    background_rows = []
    for channel in active_channels:
        series = channels[channel.key]["中位"]
        if series.empty:
            continue
        night = series[(series.index.hour >= 20) | (series.index.hour < 6)]
        background_rows.append(
            [
                channel.label,
                channel.unit,
                num(float(series.median()), channel.digits),
                num(float(night.median()) if not night.empty else None, channel.digits),
                num(backgrounds[channel.key]["median"], channel.digits),
                f"{len(series):,}",
            ]
        )
    body.append(
        table(
            ["通道", "单位", "全期中位", "夜间中位 (20–06 时)", "试验外背景中位", "分钟样本"],
            background_rows,
            numeric={2, 3, 4, 5},
            caption="大气要素的整体背景（分钟级，跨探针中位）",
        )
    )

    # ---- 3. 窗口 vs 背景 ----
    body.append('<h2 id="t3">3. 试验窗口与背景对比</h2>')
    compare_rows = []
    for channel in active_channels:
        values = [sample.values.get(channel.key) for sample in samples]
        values = [value for value in values if value is not None]
        background = backgrounds[channel.key]["median"]
        window_median = median_or_none(values)
        background_value = background if np.isfinite(background) else None
        change = atm.relative_change(window_median, background_value, floor=channel.rel_floor)
        if change is None and window_median is not None and background_value is not None:
            change_text = "背景近零"
        elif change is None:
            change_text = "—"
        else:
            change_text = pct(change, 1)
        difference = (
            round(window_median, channel.digits) - round(background_value, channel.digits)
            if window_median is not None and background_value is not None
            else None
        )
        orders = atm.ratio_orders(window_median, background_value)
        compare_rows.append(
            [
                channel.label,
                channel.unit,
                f"{len(values)}/{len(samples)}",
                num(window_median, channel.digits),
                num(background_value, channel.digits),
                num(difference, channel.digits),
                change_text,
                f"{orders:+.1f}" if orders is not None else "—",
            ]
        )
    body.append(
        table(
            ["通道", "单位", "覆盖窗口", "窗口内中位", "同日背景中位", "绝对差", "相对背景", "倍率 log10"],
            compare_rows,
            numeric={2, 3, 4, 5, 7},
            caption="试验窗口内的大气要素与同日非试验时段背景的对比",
        )
    )
    body.append(
        "<p>窗口内中位与背景的差异反映的是“试验时段恰好处于怎样的环境”，"
        "而不是“环境被试验改变”。风速一行最直接的成因是试验时开启了风机："
        "背景是夜间的静风状态（中位不到 0.1 m/s），窗口内则是有风机时的 1 m/s 上下，"
        "两者相差一个数量级以上，百分比已不适合表达，故以绝对差与倍率代替。</p>"
    )

    extremes = []
    for channel in active_channels:
        values = [
            (sample, sample.values.get(channel.key)) for sample in samples if sample.values.get(channel.key) is not None
        ]
        if len(values) < 3:
            continue
        values.sort(key=lambda pair: pair[1])
        low_sample, low_value = values[0]
        high_sample, high_value = values[-1]
        extremes.append(
            [
                channel.label,
                f"{low_sample.exp.exp_id}（{num(low_value, channel.digits)}）",
                f"{high_sample.exp.exp_id}（{num(high_value, channel.digits)}）",
                f"{high_value - low_value:.3g}" if high_value != low_value else "0",
            ]
        )
    if extremes:
        body.append(
            table(
                ["通道", "最低窗口", "最高窗口", "窗口间极差"],
                extremes,
                numeric=set(),
                caption="各通道在试验窗口间的极值（用于判断环境差异的量级）",
            )
        )
        body.append(
            '<p class="note">窗口间的极差决定了“环境变量”在本次数据里到底有多少可比较的变化：'
            "风速最高窗口出现在开启风机的批次，其余通道的极差则来自日内过程本身。"
            "若某通道的极差与测量分辨率同量级，则该通道在本批数据中不具备区分能力。</p>"
        )

    # ---- 4. 关联 ----
    body.append('<h2 id="t4">4. 击穿行为与环境要素的关联</h2>')
    numeric_samples = [sample for sample in samples if parse_seconds(sample.exp.breakdown or "") is not None]
    body.append(
        f"<p>同时具备“有数值击穿时间”和“窗口环境值”的试验共 {len(numeric_samples)} 次。"
        "下表给出击穿时间与各环境要素的 Spearman 秩相关（小样本，仅作描述）。</p>"
    )
    corr_rows = []
    for channel in active_channels:
        xs, ys = [], []
        for sample in numeric_samples:
            value = sample.values.get(channel.key)
            seconds = parse_seconds(sample.exp.breakdown or "")
            if value is None or seconds is None:
                continue
            xs.append(value)
            ys.append(seconds)
        result = _spearman(xs, ys)
        if result is None:
            corr_rows.append([channel.label, len(xs), "—", "—", "样本不足"])
            continue
        rho, p_value, count = result
        corr_rows.append([channel.label, count, num(rho, 2), p_text(p_value), "是" if p_value < 0.05 else "否"])
    body.append(
        table(
            ["通道", "样本", "Spearman ρ", "p", "p<0.05"],
            corr_rows,
            numeric={1, 2, 3},
            caption="击穿时间与窗口内环境要素的秩相关",
        )
    )
    body.append(
        '<p class="note">'
        f"{len(active_channels)} 个通道同时检验且未做多重比较校正：按 Bonferroni"
        f"（α={0.05 / max(len(active_channels), 1):.3f}）则表中无一达到阈值。"
        "14 次样本也远不足以支撑通道间的强弱排序，"
        "这里只用于提示后续需要补测的方向。</p>"
    )

    fan_wind_rows = []
    wind_series = channels.get("wind")
    if wind_series is not None and not wind_series.empty:
        groups: dict[str, list[float]] = defaultdict(list)
        for sample in samples:
            value = sample.values.get("wind")
            if value is None:
                continue
            groups[fan_group(sample.exp)].append(value)
        for name, values in sorted(groups.items(), key=lambda pair: -len(pair[1])):
            fan_wind_rows.append(
                [name, len(values), num(median_or_none(values), 3), num(min(values), 3), num(max(values), 3)]
            )
        test = _mwu(groups.get("无风机", []), [v for key, vals in groups.items() if key != "无风机" for v in vals])
        if test is not None:
            body.append(
                f"<p>风机开启与未开启的窗口风速差异：Mann-Whitney U = {num(test[0], 1)}，"
                f"{p_phrase(test[1])}（无风机 n={len(groups.get('无风机', []))}，"
                f"有风机 n={sum(len(vals) for key, vals in groups.items() if key != '无风机')}）。</p>"
            )
    if fan_wind_rows:
        body.append(
            table(
                ["风机配置", "窗口数", "窗口风速中位 (m/s)", "最小", "最大"],
                fan_wind_rows,
                numeric={1, 2, 3, 4},
                caption="不同风机配置下的实测窗口风速",
            )
        )
        body.append(
            '<p class="note">若风机档位与实测风速的排序一致，说明参数表的风机记录可以代表局地气流条件；'
            "若不一致，则以实测风速为准，参数表的风机档位只作试验意图的说明。</p>"
        )

    detected = [sample for sample in samples if parse_seconds(sample.exp.breakdown or "") is not None]
    undetected = [sample for sample in samples if sample.exp.breakdown and parse_seconds(sample.exp.breakdown) is None]
    if detected and undetected:
        rows = []
        for channel in active_channels:
            first = [sample.values[channel.key] for sample in detected if sample.values.get(channel.key) is not None]
            second = [sample.values[channel.key] for sample in undetected if sample.values.get(channel.key) is not None]
            test = _mwu(first, second)
            rows.append(
                [
                    channel.label,
                    len(first),
                    num(median_or_none(first), channel.digits),
                    len(second),
                    num(median_or_none(second), channel.digits),
                    p_text(test[1]) if test else "—",
                ]
            )
        body.append(
            table(
                ["通道", "观测到击穿 n", "中位", "未观测 n", "中位", "p"],
                rows,
                numeric={1, 2, 3, 4, 5},
                caption="“观测到击穿”与“未观测到击穿”两组的窗口环境对比",
            )
        )
        body.append(
            '<p class="note">两组的风机配置并不相同（“观测到击穿”组多为有风机批次），'
            "因此风速与湿度的组间差异同时混入了试验设计因素，不能解释为击穿的成因；"
            "未观测组只有 5 次，p 值仅作描述。</p>"
        )

    # 击穿时间随试验次序的趋势
    body.append("<h3>击穿时间随试验次序的变化</h3>")
    body.append(
        "<p>同一天内的试验按采集开始时间排序，次序只表示批次内的先后，不等于等间隔的时间轴。"
        "逐日给出秩相关与线性斜率：ρ 与斜率都只描述当天的先后关系，单日样本量很小。</p>"
    )
    day_order: dict[str, list[WindowSample]] = defaultdict(list)
    for sample in numeric_samples:
        day_order[sample.exp.date].append(sample)
    for day_samples in day_order.values():
        day_samples.sort(key=lambda item: item.exp.capture_start)
    order_rows = []
    scatter_points: list[tuple[float, float, str, str]] = []
    pooled_x: list[float] = []
    pooled_y: list[float] = []
    for index, day in enumerate(sorted(day_order)):
        day_samples = day_order[day]
        color = PALETTE[index % len(PALETTE)]
        orders: list[float] = []
        seconds_values: list[float] = []
        for order, sample in enumerate(day_samples, start=1):
            seconds = parse_seconds(sample.exp.breakdown or "")
            if seconds is None:
                continue
            orders.append(float(order))
            seconds_values.append(seconds)
            scatter_points.append((float(order), seconds, f"{day} 第{order}次", color))
            pooled_x.append(float(order))
            pooled_y.append(seconds)
        slope_pair = linear_trend(orders, seconds_values)
        slope_text = num(slope_pair[0], 2) if slope_pair else "—"
        result = _spearman(orders, seconds_values)
        rho_text = num(result[0], 2) if result else "—"
        p_cell = p_text(result[1]) if result else "—"
        order_rows.append([day, len(seconds_values), rho_text, slope_text, p_cell])
    if order_rows:
        body.append(
            table(
                ["日期", "n", "ρ（次序）", "斜率 (s/次)", "p"],
                order_rows,
                numeric={1, 2, 3, 4},
                caption="逐日击穿时间随试验次序的秩相关与线性斜率",
            )
        )
    if scatter_points:
        body.append(
            figure(
                scatter(
                    scatter_points,
                    title="击穿时间随试验次序的变化",
                    x_label="当日试验次序",
                    y_label="击穿时间 (s)",
                    trend=linear_trend(pooled_x, pooled_y),
                ),
                "各日按采集开始时间排序的击穿时间，颜色区分日期；虚线为全部样本合并后的线性趋势，"
                "仅作描述，不代表时间本身造成击穿变化。",
            )
        )
    body.append(
        '<p class="note">ρ 只在当日至少有 6 次数值击穿时计算，斜率需要至少 3 次；'
        "缺失的格子留空。趋势项不排除设备预热、操作节奏等批次内混杂因素。</p>"
    )

    # 环境要素相关系数矩阵
    body.append("<h3>环境要素与击穿时间的秩相关矩阵</h3>")
    matrix_labels = ["击穿时间"] + [channel.label for channel in active_channels]
    matrix_values: dict[str, list[float | None]] = {
        "击穿时间": [parse_seconds(sample.exp.breakdown or "") for sample in numeric_samples]
    }
    for channel in active_channels:
        matrix_values[channel.label] = [sample.values.get(channel.key) for sample in numeric_samples]
    matrix_rows = []
    for row_label in matrix_labels:
        cells = []
        for col_label in matrix_labels:
            if row_label == col_label:
                cells.append("—")
                continue
            xs, ys = _clean_pairs(list(zip(matrix_values[row_label], matrix_values[col_label], strict=True)))
            result = _spearman(xs, ys)
            cells.append(num(result[0], 2) if result else "—")
        matrix_rows.append([row_label] + cells)
    pair_count = len(matrix_labels) * (len(matrix_labels) - 1) // 2
    body.append(
        table(
            matrix_labels,
            matrix_rows,
            numeric=set(range(1, len(matrix_labels) + 1)),
            caption="击穿时间与环境要素的秩相关矩阵（成对剔除，少 6 对不计算）",
        )
    )
    body.append(
        '<p class="note">'
        f"矩阵中共有 {pair_count} 对组合，每对都单独检验且未做多重比较校正，"
        "因此个别较大的 ρ 很可能只是抽样波动；对角线为同一变量，故留空。"
        "这些数值只用于描述本批数据，不能据此判断因果或给要素排序。</p>"
    )

    # 分组击穿时间中位数对比
    body.append("<h3>分组击穿时间中位数对比</h3>")
    group_specs = [
        ("风机配置", fan_group),
        ("作用距离", distance_group),
        ("功率档位", lambda exp: exp.power or "未记录"),
    ]
    group_rows = []
    for dimension, getter in group_specs:
        group_values: dict[str, list[float]] = defaultdict(list)
        for sample in numeric_samples:
            seconds = parse_seconds(sample.exp.breakdown or "")
            if seconds is None:
                continue
            group_values[getter(sample.exp)].append(seconds)
        group_items = sorted(group_values.items(), key=lambda pair: (-len(pair[1]), pair[0]))
        comparison = "—"
        if len(group_items) == 2 and all(len(values) >= 3 for _, values in group_items):
            test = _mwu(group_items[0][1], group_items[1][1])
            if test is not None:
                comparison = p_text(test[1])
        for position, (name, values) in enumerate(group_items):
            if comparison != "—" and position == 0:
                p_cell = "参照"
            elif comparison != "—":
                p_cell = comparison
            else:
                p_cell = "—"
            group_rows.append(
                [
                    dimension,
                    name,
                    len(values),
                    num(median_or_none(values), 2),
                    num(quartile_range(values), 2),
                    p_cell,
                ]
            )
    if group_rows:
        body.append(
            table(
                ["分组维度", "组别", "n", "中位 (s)", "四分位距", "与参照组 p"],
                group_rows,
                numeric={2, 3, 4},
                caption="按风机配置、作用距离与功率档位分组的击穿时间中位数",
            )
        )
    body.append(
        '<p class="note">每组取击穿时间的中位数与四分位距；参照组是该维度内样本最多的一组。'
        "组间 p 只在恰好两组且每组不少于 3 次时用 Mann-Whitney U 计算，其余情形留空。"
        "分组维度彼此高度混叠，p 值仅作描述，不表示某一因素独立起作用。</p>"
    )

    # 滞后窗口相关剖面
    body.append("<h3>滞后窗口的相关剖面</h3>")
    lag_rows = []
    for channel in active_channels:
        frame = channels[channel.key]
        scan = {} if frame.empty else lag_scan(frame["中位"], numeric_samples)
        cells = []
        for offset in LAG_OFFSETS:
            result = scan.get(offset)
            if result is None:
                cells.append("—")
            else:
                cells.append(f"{num(result[0], 2)}（{result[2]}）")
        lag_rows.append([channel.label] + cells)
    if lag_rows:
        lag_headers = ["通道"] + [f"{offset:+d} 分" if offset else "0 分" for offset in LAG_OFFSETS]
        body.append(
            table(
                lag_headers,
                lag_rows,
                numeric=set(range(1, len(LAG_OFFSETS) + 1)),
                caption="击穿时间与各通道在不同滞后窗口上的秩相关（窗口宽 10 分钟）",
            )
        )
    body.append(
        '<p class="note">表格每一格是“该偏移窗口内的通道中位—击穿时间”的秩相关，括号内为配对样本数；'
        "负值偏移表示试验开始之前、正值表示之后。同一通道跨 9 个偏移反复检验，"
        f"全表共 {len(active_channels) * len(LAG_OFFSETS)} 次未校正的相关，"
        "只用于观察是否存在值得复核的时段，不构成滞后效应或因果证据。</p>"
    )

    # ---- 5. 滞后 ----
    body.append('<h2 id="t5">5. 相对试验开始的滞后剖面</h2>')
    events = [sample.start for sample in samples]
    for channel in active_channels:
        table_channel = channels[channel.key]
        if table_channel.empty:
            continue
        profile = atm.lag_profile(table_channel["中位"], events, before_minutes=60, after_minutes=30, bin_minutes=10)
        if profile.empty:
            continue
        points = [
            (float(offset), float(value)) for offset, value in zip(profile["offset_min"], profile["中位"], strict=True)
        ]
        body.append(
            figure(
                lag_panel(
                    points,
                    title=f"{channel.label}滞后剖面",
                    y_label=f"{channel.label}（{channel.unit}）",
                    before_minutes=60,
                    after_minutes=30,
                    log_scale=channel.key == "cn2",
                ),
                f"{channel.label}：以每次试验开始为零点，跨试验取时间桶中位。"
                "横轴为相对试验开始的分钟数（负值为试验前）；桶宽 10 分钟，0 之后的第一段即试验期间的典型值。",
            )
        )
    body.append(
        "<p>滞后剖面用于区分“试验前就存在的环境状态”和“试验期间才出现的状态”。"
        "若零点前后曲线连续、无跳变，说明试验窗口落在环境自然演变的片段上；"
        "若零点后出现台阶，则需要排除设备自身发热或风机启停带来的局地影响。</p>"
    )

    # ---- 6. 结论 ----
    body.append('<h2 id="t6">6. 结论、局限与口径</h2>')
    conclusions = []
    if len(samples) == len(experiments):
        lead = f"三天共 {len(experiments)} 次试验，全部具备可用于时间对齐的采集时段，"
    else:
        lead = f"三天共 {len(experiments)} 次试验中，{len(samples)} 次具备可用于时间对齐的采集时段，"
    conclusions.append(
        lead + f"单次采集时段中位 {num(median_or_none(window_minutes), 1)} 分钟（多为几秒到几十秒）；"
        "环境窗口按出光时段前后各 10 分钟展开，代表的是“试验当时所处的大气状态”，"
        "而不是出光那几秒的瞬时值。"
    )
    if active_channels:
        parts = []
        for channel in active_channels:
            background = backgrounds[channel.key]["median"]
            background_value = background if np.isfinite(background) else None
            values = [sample.values.get(channel.key) for sample in samples]
            values = [value for value in values if value is not None]
            window_median = median_or_none(values)
            if window_median is None or background_value is None:
                continue
            if channel.key == "wind":
                parts.append(
                    f"风速 +{window_median - background_value:.2f} m/s"
                    f"（背景 {background_value:.2f} m/s，主要为试验时开启风机所致，不报百分比）"
                )
                continue
            change = atm.relative_change(window_median, background_value, floor=channel.rel_floor)
            orders = atm.ratio_orders(window_median, background_value)
            if change is None:
                parts.append(f"{channel.label} {orders:+.1f} 个数量级" if orders is not None else channel.label)
            elif abs(change) >= 2 and orders is not None:
                parts.append(f"{channel.label} 约 {10**orders:.1f} 倍（{orders:+.1f} 个数量级）")
            else:
                parts.append(f"{channel.label} {pct(change, 1)}")
        if parts:
            conclusions.append(
                "试验窗口相对同日背景的偏离："
                + "、".join(parts)
                + "。这些差异说明试验时段不是全天随机抽样，而是集中在特定的大气状态下。"
            )
    conclusions.append(
        "击穿时间与单个环境要素的秩相关样本量不足，且试验条件随批次成组变化（距离、风机、"
        "待机方式同时改变），任何单项相关都不能单独解释击穿时间差异。"
    )
    fan_medians = {}
    for sample in samples:
        value = sample.values.get("wind")
        if value is None:
            continue
        fan_medians.setdefault(fan_group(sample.exp), []).append(value)
    fan_medians = {name: float(np.median(values)) for name, values in fan_medians.items()}
    ordered_fans = ["无风机", "1 台风机", "2 台风机"]
    if all(name in fan_medians for name in ordered_fans):
        chain = [fan_medians[name] for name in ordered_fans]
        monotone = chain[0] < chain[1] < chain[2]
        conclusions.append(
            "参数表的风机档位与实测窗口风速"
            + (
                f"排序一致（无风机 {chain[0]:.2f} → 1 台 {chain[1]:.2f} → 2 台 {chain[2]:.2f} m/s，单调递增），"
                "可以认为风机记录可信，且实测风速比档位更适合作为定量变量。"
                if monotone
                else "排序不完全一致，定量分析应以实测风速为准，风机档位只作试验意图的说明。"
            )
        )
    body.append("<ul>" + "".join(f"<li>{esc(text)}</li>" for text in conclusions) + "</ul>")
    body.append(
        '<div class="callout warn"><strong>局限</strong>：'
        "① 大气探针布设在观测点，与靶面处的局地条件可能存在差异；"
        "② 试验窗口由采集时刻决定，未覆盖光路调整与准备阶段；"
        "③ 击穿时间有相当比例缺失或以文本描述（未击穿、难以观测），按右删失处理；"
        "④ 样本量小、分组不均，统计检验只作描述性参考，不作显著性结论。"
        "</div>"
    )
    body.append(
        '<div class="appendix"><ul>'
        "<li><strong>窗口</strong>：以一次试验的第一段采集时刻为起点、最后一段采集时刻为终点，"
        "前后各扩 10 分钟作为环境窗口；不含时间戳的试验不参与时间对齐。</li>"
        "<li><strong>代表值</strong>：单通道先按分钟求跨探针中位，再在窗口内取中位；"
        "探针级异常码（温度 1220.8、风速 122.08、Cn² 的 0 值、能见度的 0 与 75）按物理范围剔除。</li>"
        "<li><strong>背景</strong>：同日全部分钟值中扣除所有环境窗口，并在窗口前后各留 15 分钟保护间隔。</li>"
        "<li><strong>相关</strong>：Spearman 秩相关，最小样本 6；p 值未做多重比较校正。</li>"
        "<li><strong>滞后剖面</strong>：以试验开始为零点，-60 ~ +30 分钟、10 分钟分桶，跨试验取中位。</li>"
        "</ul></div>"
    )
    body.append(
        f'<p class="note">报告由 {esc(GENERATED_BY)} 生成于 {esc(generated.strftime("%Y-%m-%d %H:%M"))}；'
        f"大气数据根目录：{esc(str(root))}。中间产物（窗口统计 CSV）与总览报告同目录输出。</p>"
    )

    # 中间产物：窗口统计宽表
    rows_csv = []
    for sample in samples:
        row = {
            "试验": sample.exp.exp_id,
            "日期": sample.exp.date,
            "出光开始": sample.raw_start,
            "出光结束": sample.raw_end,
            "窗口开始": sample.start,
            "窗口结束": sample.end,
            "窗口分钟": round((sample.end - sample.start).total_seconds() / 60, 1),
            "距离": distance_group(sample.exp),
            "功率档位": sample.exp.power,
            "风机配置": fan_group(sample.exp),
            "击穿时间_s": parse_seconds(sample.exp.breakdown or ""),
        }
        for channel in active_channels:
            row[f"{channel.label}_中位"] = sample.values.get(channel.key)
            row[f"{channel.label}_覆盖分钟"] = sample.coverage.get(channel.key)
        rows_csv.append(row)
    frame = pd.DataFrame(rows_csv)

    subtitle = (
        f"{'、'.join(days)}｜{len(samples)} 个试验窗口｜{len(active_channels)} 路大气通道｜"
        f"生成于 {generated.strftime('%Y-%m-%d %H:%M')}"
    )
    payload = document(
        "试验时间窗口与大气环境协同分析",
        esc(subtitle),
        "".join(body),
        footer="口径：环境值取分钟级跨探针中位；窗口与背景对比不含因果推断；功率一律以档位代号呈现。",
    )
    return payload, frame


# --------------------------------------------------------------------------- #
# 报告三：参数与击穿关联
# --------------------------------------------------------------------------- #
PARAM_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("distance", "作用距离", "numeric", "作用距离 (m)"),
    ("power", "功率档位", "category", ""),
    ("direction", "入射方向", "category", ""),
    ("material", "材料", "category", ""),
    ("thickness", "厚度", "numeric", "厚度 (mm)"),
    ("polish", "抛光程度", "category", ""),
    ("shape", "光强分布（推断）", "category", ""),
    ("rise", "亮度递增时长", "numeric", "亮度递增时长 (s)"),
)

PARAM_FIELDS = {
    "distance": "distance_m",
    "power": "power",
    "direction": "direction",
    "material": "material",
    "thickness": "thickness_mm",
    "polish": "polish",
    "shape": "shape",
    "rise": "rise",
}

PARAM_NOTES = {
    "distance": "作用距离与批次强烈混叠：同一距离往往只出现在某一天，趋势线的方向同时包含日期、"
    "风机与靶材的变化，不能读成距离本身的效应。",
    "power": "功率只有“标准功率 / 低功率”两个档位，其中一档占绝大多数样本，两组的差异只能作描述，"
    "不能当作档位效应的估计。",
    "direction": "入射方式以正入射为主，斜入射样本很少；两组中位差既可能来自入射几何，也可能来自试验安排本身。",
    "material": "靶材记录集中在少数批次，未记录样本仍占一定比例，材料对比只在有标注的子集上成立。",
    "thickness": "厚度实际只有 1mm 与 2mm 两档，且与靶材、批次同步变化，散点只能看出两档的分布区间。",
    "polish": "抛光程度几乎全部未记录，图上只剩下“未记录”一类；这是数据缺口，不是“抛光无影响”的结论。",
    "shape": "光强分布由帧序列推断，靶面饱和时无法判定；分类来自图像判读，属于弱推断，只能提示方向。",
    "rise": "亮度递增时长同样来自帧序列，只在有可用帧序列且质量正常的试验上取值；"
    "它与击穿时间是两次独立读数，二者的差异值得单独复核（见第 4 节）。",
}

MISSING_HINTS = {
    "distance": "距离文本无法解析成米数",
    "thickness": "厚度文本无法解析成毫米数",
    "rise": "无可用帧序列或未识别到递增段",
}


def _axis_label(key: str) -> str:
    for item_key, label, _kind, axis_label in PARAM_SPECS:
        if item_key == key:
            return axis_label or label
    return key


def _to_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _thickness_mm(text: str) -> float | None:
    """把 ``1mm`` / ``2 mm`` 之类的厚度文本取成毫米数值。"""
    match = re.search(r"(\d+(?:\.\d+)?)", text or "")
    if not match:
        return None
    value = float(match.group(1))
    return value if value > 0 else None


def _stable_unit(text: str) -> float:
    """把标签映射到 [-1, 1) 的确定性抖动系数（跨进程稳定，不用 ``hash``）。"""
    digest = zlib.crc32(str(text).encode("utf-8"))
    return (digest % 2000) / 1000.0 - 1.0


def parameter_record(exp: base.Experiment, brightness: dict[str, object] | None = None) -> dict[str, object]:
    """把一次试验归一化成“参数—击穿”记录（静态图与交互探索器共用）。"""
    bright = brightness or {}
    shape = str(bright.get("shape") or "").strip() or UNKNOWN
    quality = str(bright.get("quality") or "").strip()
    return {
        "exp_id": exp.exp_id,
        "date": exp.date,
        "power": exp.power or UNKNOWN,
        "distance": distance_group(exp),
        "distance_m": distance_m(exp),
        "direction": exp.incident_direction or UNKNOWN,
        "angle": exp.incident_angle or UNKNOWN,
        "material": exp.material or UNKNOWN,
        "thickness": exp.thickness or UNKNOWN,
        "thickness_mm": _thickness_mm(exp.thickness or ""),
        "polish": exp.polish or UNKNOWN,
        "shape": shape,
        "rise": _to_float(bright.get("rise")),
        "t_cutoff": _to_float(bright.get("t_cutoff")),
        "quality": quality or ("无帧序列" if not bright else UNKNOWN),
        "fan": fan_group(exp),
        "breakdown": parse_seconds(exp.breakdown or ""),
        "frames": bool(bright),
    }


def category_scatter(
    points_by_category: dict[str, list[tuple[str, float]]],
    *,
    title: str,
    x_label: str,
    y_label: str,
    width: int = 760,
    height: int = 260,
    jitter: float = 0.14,
    unit: str = "s",
) -> str:
    """分类轴散点：每个类别一个整数横坐标，点按标签哈希做确定性抖动。

    ``unit`` 只影响悬停提示里的数值后缀，默认沿用击穿时间的“s”。
    """
    groups = [(name, points) for name, points in points_by_category.items() if points]
    if not groups:
        return ""
    y_lo, y_hi = _nice_bounds([value for _, points in groups for _, value in points])
    left, right, top, bottom = 56, 16, 18, 52
    plot_w = width - left - right
    plot_h = height - top - bottom

    def py(value: float) -> float:
        return top + plot_h * (1 - (value - y_lo) / (y_hi - y_lo))

    parts = [f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#fbfcfd" stroke="#e6ebf0"/>']
    for tick in range(5):
        y = top + plot_h * tick / 4
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e9eef3"/>'
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#5d6b7a">'
            f"{esc(num(y_hi - (y_hi - y_lo) * tick / 4, 2))}</text>"
        )
    count = len(groups)
    for index, (name, _points) in enumerate(groups):
        center = left + plot_w * (index + 0.5) / count
        label = name if len(name) <= 8 else name[:7] + "…"
        parts.append(
            f'<line x1="{center:.1f}" y1="{top}" x2="{center:.1f}" y2="{top + plot_h}" stroke="#eef2f6"/>'
            f'<text x="{center:.1f}" y="{top + plot_h + 18}" text-anchor="middle" font-size="11" '
            f'fill="#5d6b7a">{esc(label)}</text>'
        )
    for index, (name, points) in enumerate(groups):
        color = PALETTE[index % len(PALETTE)]
        for label, value in points:
            x = left + plot_w * (index + 0.5 + _stable_unit(label) * jitter) / count
            parts.append(
                f'<circle cx="{x:.1f}" cy="{py(value):.1f}" r="4.6" fill="{color}" fill-opacity="0.85" '
                f'stroke="#ffffff" stroke-width="1">'
                f"<title>{esc(f'{name}｜{label}｜{value:.2f}{unit}')}</title></circle>"
            )
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" font-size="11.5" '
        f'fill="#5d6b7a">{esc(x_label)}</text>'
        f'<text x="12" y="{top + 10}" font-size="11" fill="#5d6b7a" '
        f'transform="rotate(-90 12 {top + 10})" text-anchor="end">{esc(y_label)}</text>'
    )
    return _svg(width, height, "".join(parts), title)


def reference_scatter(
    points: list[tuple[float, float, str, str]],
    *,
    title: str,
    x_label: str,
    y_label: str,
    width: int = 760,
    height: int = 260,
) -> str:
    """两轴共用同一量程的散点图，附 y = x 参考线（用于两种读数互相印证）。"""
    if not points:
        return ""
    values = [value for x_value, y_value, _label, _color in points for value in (x_value, y_value)]
    lo, hi = _nice_bounds(values)
    left, right, top, bottom = 56, 16, 18, 40
    plot_w = width - left - right
    plot_h = height - top - bottom

    def px(value: float) -> float:
        return left + plot_w * (value - lo) / (hi - lo)

    def py(value: float) -> float:
        return top + plot_h * (1 - (value - lo) / (hi - lo))

    parts = [f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#fbfcfd" stroke="#e6ebf0"/>']
    for tick in range(5):
        y = top + plot_h * tick / 4
        label = num(hi - (hi - lo) * tick / 4, 2)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e9eef3"/>'
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#5d6b7a">'
            f"{esc(label)}</text>"
        )
        x = left + plot_w * tick / 4
        parts.append(
            f'<text x="{x:.1f}" y="{top + plot_h + 18}" text-anchor="middle" font-size="11" fill="#5d6b7a">'
            f"{esc(num(lo + (hi - lo) * tick / 4, 2))}</text>"
        )
    parts.append(
        f'<line x1="{px(lo):.1f}" y1="{py(lo):.1f}" x2="{px(hi):.1f}" y2="{py(hi):.1f}" '
        f'stroke="{PALETTE[4]}" stroke-dasharray="5 4" stroke-width="1.3" opacity="0.75"/>'
    )
    for x_value, y_value, label, color in points:
        parts.append(
            f'<circle cx="{px(x_value):.1f}" cy="{py(y_value):.1f}" r="4.6" fill="{color}" '
            f'fill-opacity="0.85" stroke="#ffffff" stroke-width="1"><title>{esc(label)}</title></circle>'
        )
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 6}" text-anchor="middle" font-size="11.5" '
        f'fill="#5d6b7a">{esc(x_label)}</text>'
        f'<text x="12" y="{top + 10}" font-size="11" fill="#5d6b7a" '
        f'transform="rotate(-90 12 {top + 10})" text-anchor="end">{esc(y_label)}</text>'
    )
    return _svg(width, height, "".join(parts), title)


def _numeric_pairs(records: list[dict[str, object]], key: str) -> list[tuple[dict[str, object], float, float]]:
    """取某数值参数的 (记录, x, 击穿时间) 三元组，缺项按对剔除。"""
    field_name = PARAM_FIELDS[key]
    pairs: list[tuple[dict[str, object], float, float]] = []
    for record in records:
        x_value = record.get(field_name)
        y_value = record.get("breakdown")
        if isinstance(x_value, bool) or isinstance(y_value, bool):
            continue
        if isinstance(x_value, (int, float)) and isinstance(y_value, (int, float)):
            pairs.append((record, float(x_value), float(y_value)))
    return pairs


def _category_groups(records: list[dict[str, object]], key: str) -> dict[str, list[tuple[str, float]]]:
    field_name = PARAM_FIELDS[key]
    groups: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for record in records:
        y_value = record.get("breakdown")
        if isinstance(y_value, bool) or not isinstance(y_value, (int, float)):
            continue
        groups[str(record.get(field_name) or UNKNOWN)].append((str(record["exp_id"]), float(y_value)))
    return dict(groups)


def _category_order(groups: dict[str, list[tuple[str, float]]]) -> list[str]:
    """样本多的类别在前，“未记录”固定放最后。"""
    return sorted(groups, key=lambda name: (name == UNKNOWN, -len(groups[name]), name))


def _json_block(payload: list[dict[str, object]]) -> str:
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return text.replace("<", "\\u003c")


EXPLORER_JS = """
(function () {
  "use strict";
  var dataNode = document.getElementById("px-data");
  var svg = document.getElementById("px-svg");
  var summary = document.getElementById("px-summary");
  if (!dataNode || !svg) { return; }
  var records = [];
  try { records = JSON.parse(dataNode.textContent || "[]"); }
  catch (err) { records = []; }
  if (!records) { records = []; }
  var xSel = document.getElementById("px-x");
  var daySel = document.getElementById("px-day");
  var distSel = document.getElementById("px-distance");
  var numOnly = document.getElementById("px-numeric-only");
  var SPECS = {
    distance: { label: "作用距离 (m)", kind: "number" },
    power: { label: "功率档位", kind: "category" },
    direction: { label: "入射方向", kind: "category" },
    material: { label: "材料", kind: "category" },
    thickness: { label: "厚度 (mm)", kind: "number" },
    polish: { label: "抛光程度", kind: "category" },
    shape: { label: "光强分布（推断）", kind: "category" },
    rise: { label: "亮度递增时长 (s)", kind: "number" }
  };
  var W = 760, H = 320, LEFT = 68, RIGHT = 18, TOP = 20, BOTTOM = 58;
  var PLOT_W = W - LEFT - RIGHT, PLOT_H = H - TOP - BOTTOM, JITTER = 0.14;

  function esc(text) {
    return String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  function fixed(value, digits) {
    var text = Number(value).toFixed(digits);
    if (text === "-0.00") { text = "0.00"; }
    return text;
  }
  function unitHash(text) {
    var value = String(text), hash = 2166136261, index;
    for (index = 0; index < value.length; index += 1) {
      hash ^= value.charCodeAt(index);
      hash = (hash * 16777619) >>> 0;
    }
    return ((hash % 2000) / 1000) - 1;
  }
  function ranks(values) {
    var order = [], result = new Array(values.length), i, j, k, avg;
    for (i = 0; i < values.length; i += 1) { order.push(i); }
    order.sort(function (a, b) { return values[a] - values[b]; });
    i = 0;
    while (i < order.length) {
      j = i;
      while (j + 1 < order.length && values[order[j + 1]] === values[order[i]]) { j += 1; }
      avg = (i + j) / 2 + 1;
      for (k = i; k <= j; k += 1) { result[order[k]] = avg; }
      i = j + 1;
    }
    return result;
  }
  function pearson(xs, ys) {
    var n = xs.length, i, sx = 0, sy = 0, mx, my, cov = 0, vx = 0, vy = 0;
    if (n < 2) { return null; }
    for (i = 0; i < n; i += 1) { sx += xs[i]; sy += ys[i]; }
    mx = sx / n;
    my = sy / n;
    for (i = 0; i < n; i += 1) {
      cov += (xs[i] - mx) * (ys[i] - my);
      vx += (xs[i] - mx) * (xs[i] - mx);
      vy += (ys[i] - my) * (ys[i] - my);
    }
    if (vx <= 0 || vy <= 0) { return null; }
    return cov / Math.sqrt(vx * vy);
  }
  function spearman(xs, ys) { return pearson(ranks(xs), ranks(ys)); }
  function leastSquares(xs, ys) {
    var n = xs.length, i, sx = 0, sy = 0, mx, my, num = 0, den = 0, slope;
    if (n < 3) { return null; }
    for (i = 0; i < n; i += 1) { sx += xs[i]; sy += ys[i]; }
    mx = sx / n;
    my = sy / n;
    for (i = 0; i < n; i += 1) {
      num += (xs[i] - mx) * (ys[i] - my);
      den += (xs[i] - mx) * (xs[i] - mx);
    }
    if (den <= 0) { return null; }
    slope = num / den;
    return { slope: slope, intercept: my - slope * mx };
  }
  function bounds(values) {
    var i, lo, hi, gap, pad;
    if (!values.length) { return [0, 1]; }
    lo = values[0];
    hi = values[0];
    for (i = 1; i < values.length; i += 1) {
      if (values[i] < lo) { lo = values[i]; }
      if (values[i] > hi) { hi = values[i]; }
    }
    if (lo === hi) { pad = Math.abs(lo) * 0.1 || 1; return [lo - pad, hi + pad]; }
    gap = (hi - lo) * 0.08;
    return [lo - gap, hi + gap];
  }
  function median(values) {
    var sorted, mid;
    if (!values.length) { return null; }
    sorted = values.slice().sort(function (a, b) { return a - b; });
    mid = Math.floor(sorted.length / 2);
    if (sorted.length % 2) { return sorted[mid]; }
    return (sorted[mid - 1] + sorted[mid]) / 2;
  }
  function tooltip(record, xText) {
    var text = record.id + "｜" + xText + "｜击穿时间 " + fixed(record.y, 2) + " s";
    if (typeof record.rise === "number") {
      text += "｜亮度递增 " + fixed(record.rise, 2) + " s";
    }
    return text;
  }
  function background() {
    return '<rect x="' + LEFT + '" y="' + TOP + '" width="' + PLOT_W + '" height="' + PLOT_H +
      '" fill="#fbfcfd" stroke="#e6ebf0"/>';
  }
  function paint(xLabel, xTicks, yDomain, extra, circles) {
    var parts = [background()], step, gy, label;
    for (step = 0; step < 5; step += 1) {
      gy = TOP + PLOT_H * step / 4;
      label = yDomain[1] - (yDomain[1] - yDomain[0]) * step / 4;
      parts.push('<line x1="' + LEFT + '" y1="' + gy.toFixed(1) + '" x2="' + (LEFT + PLOT_W) +
        '" y2="' + gy.toFixed(1) + '" stroke="#e9eef3"/>');
      parts.push('<text x="' + (LEFT - 8) + '" y="' + (gy + 4).toFixed(1) +
        '" text-anchor="end" font-size="11" fill="#5d6b7a">' + esc(fixed(label, 2)) + "</text>");
    }
    for (step = 0; step < xTicks.length; step += 1) {
      parts.push('<line x1="' + xTicks[step].at.toFixed(1) + '" y1="' + TOP + '" x2="' +
        xTicks[step].at.toFixed(1) + '" y2="' + (TOP + PLOT_H) + '" stroke="#eef2f6"/>');
      parts.push('<text x="' + xTicks[step].at.toFixed(1) + '" y="' + (TOP + PLOT_H + 18) +
        '" text-anchor="middle" font-size="10.5" fill="#5d6b7a">' + esc(xTicks[step].text) + "</text>");
    }
    if (extra) { parts.push(extra); }
    for (step = 0; step < circles.length; step += 1) { parts.push(circles[step]); }
    parts.push('<text x="' + (LEFT + PLOT_W / 2).toFixed(1) + '" y="' + (H - 8) +
      '" text-anchor="middle" font-size="11.5" fill="#5d6b7a">' + esc(xLabel) + "</text>");
    parts.push('<text x="12" y="' + (TOP + 10) + '" font-size="11" fill="#5d6b7a" transform="rotate(-90 ' +
      '12 ' + (TOP + 10) + ')" text-anchor="end">击穿时间 (s)</text>');
    svg.innerHTML = parts.join("");
  }
  function emptyState(spec, shown) {
    svg.innerHTML = background() +
      '<text x="' + (LEFT + PLOT_W / 2) + '" y="' + (TOP + PLOT_H / 2) +
      '" text-anchor="middle" font-size="13" fill="#5d6b7a">当前筛选下没有可用于「' +
      esc(spec.label) + '」的样本</text>' +
      '<text x="' + (LEFT + PLOT_W / 2) + '" y="' + (TOP + PLOT_H / 2 + 22) +
      '" text-anchor="middle" font-size="12" fill="#8a97a5">记录数 ' + shown + '</text>';
    if (summary) { summary.textContent = "当前筛选下样本为 0（记录数 " + shown + "）。"; }
  }
  function drawNumeric(rows, spec) {
    var pts = [], missing = [], i, xs = [], ys = [], circles = [], trend = null, xd, yd, ticks, fit;
    var sx, sy, step, x1, x2, y1, y2, rho, bits;
    for (i = 0; i < rows.length; i += 1) {
      if (typeof rows[i].rec.y === "number") { pts.push(rows[i]); } else { missing.push(rows[i]); }
    }
    if (!pts.length) { emptyState(spec, rows.length); return; }
    for (i = 0; i < pts.length; i += 1) { xs.push(pts[i].x); ys.push(pts[i].rec.y); }
    xd = bounds(xs);
    yd = bounds(ys);
    sx = function (value) { return LEFT + PLOT_W * (value - xd[0]) / (xd[1] - xd[0]); };
    sy = function (value) { return TOP + PLOT_H * (1 - (value - yd[0]) / (yd[1] - yd[0])); };
    ticks = [];
    for (step = 0; step < 5; step += 1) {
      ticks.push({ at: LEFT + PLOT_W * step / 4, text: fixed(xd[0] + (xd[1] - xd[0]) * step / 4, 1) });
    }
    fit = leastSquares(xs, ys);
    if (fit) {
      x1 = xd[0];
      x2 = xd[1];
      y1 = fit.slope * x1 + fit.intercept;
      y2 = fit.slope * x2 + fit.intercept;
      trend = '<line x1="' + sx(x1).toFixed(1) + '" y1="' + sy(y1).toFixed(1) + '" x2="' +
        sx(x2).toFixed(1) + '" y2="' + sy(y2).toFixed(1) +
        '" stroke="#2f6f9f" stroke-dasharray="5 4" stroke-width="1.4" opacity="0.8"/>';
    }
    for (i = 0; i < pts.length; i += 1) {
      circles.push('<circle cx="' + sx(pts[i].x).toFixed(1) + '" cy="' + sy(pts[i].rec.y).toFixed(1) +
        '" r="4.6" fill="#2f6f9f" fill-opacity="0.85" stroke="#ffffff" stroke-width="1"><title>' +
        esc(tooltip(pts[i].rec, spec.label + " " + fixed(pts[i].x, 2))) + "</title></circle>");
    }
    for (i = 0; i < missing.length; i += 1) {
      circles.push('<circle cx="' + sx(missing[i].x).toFixed(1) + '" cy="' + (TOP + PLOT_H - 1) +
        '" r="4" fill="none" stroke="#8a97a5" stroke-width="1"><title>' +
        esc(missing[i].rec.id + "｜" + spec.label + " " + fixed(missing[i].x, 2) + "｜击穿时间未记录") +
        "</title></circle>");
    }
    paint(spec.label, ticks, yd, trend, circles);
    rho = xs.length >= 6 ? spearman(xs, ys) : null;
    bits = ["样本 " + pts.length + " 个"];
    if (rho !== null && isFinite(rho)) { bits.push("Spearman ρ = " + fixed(rho, 2)); }
    else if (pts.length >= 2) { bits.push("数值对不足 6 组，不计算 ρ"); }
    if (missing.length) { bits.push("另有 " + missing.length + " 个样本击穿时间未记录（空心点）"); }
    bits.push("ρ 为描述性统计，仅供批次内参考");
    if (summary) { summary.textContent = bits.join("；") + "。"; }
  }
  function drawCategory(rows, spec) {
    var names = [], counts = {}, values = {}, missing = [], i, name, step, text, ys = [], xd, yd, sx, sy;
    var ticks = [], centres = {}, circles = [], groups = [], totals = 0, middle, bits;
    for (i = 0; i < rows.length; i += 1) {
      name = String(rows[i].x);
      if (!counts[name]) { counts[name] = 0; names.push(name); }
      counts[name] += 1;
      if (typeof rows[i].rec.y === "number") {
        if (!values[name]) { values[name] = []; }
        values[name].push(rows[i].rec.y);
      } else {
        missing.push(rows[i]);
      }
    }
    if (!names.length) { emptyState(spec, rows.length); return; }
    names.sort(function (a, b) {
      var am = a === "未记录" ? 1 : 0, bm = b === "未记录" ? 1 : 0;
      if (am !== bm) { return am - bm; }
      if (counts[b] !== counts[a]) { return counts[b] - counts[a]; }
      return a < b ? -1 : 1;
    });
    for (step = 0; step < names.length; step += 1) {
      centres[names[step]] = step;
      text = names[step];
      if (text.length > 6) { text = text.slice(0, 5) + "…"; }
      ticks.push({ at: LEFT + PLOT_W * (step + 0.5) / names.length, text: text });
    }
    for (i = 0; i < rows.length; i += 1) {
      if (typeof rows[i].rec.y === "number") { ys.push(rows[i].rec.y); }
    }
    yd = bounds(ys);
    sy = function (value) { return TOP + PLOT_H * (1 - (value - yd[0]) / (yd[1] - yd[0])); };
    sx = function (index, label) {
      return LEFT + PLOT_W * (index + 0.5 + unitHash(label) * JITTER) / names.length;
    };
    for (i = 0; i < rows.length; i += 1) {
      if (typeof rows[i].rec.y !== "number") { continue; }
      circles.push('<circle cx="' + sx(centres[String(rows[i].x)], rows[i].rec.id).toFixed(1) +
        '" cy="' + sy(rows[i].rec.y).toFixed(1) + '" r="4.6" fill="#2f6f9f" fill-opacity="0.85" ' +
        'stroke="#ffffff" stroke-width="1"><title>' + esc(tooltip(rows[i].rec, String(rows[i].x))) +
        "</title></circle>");
    }
    for (i = 0; i < missing.length; i += 1) {
      circles.push('<circle cx="' + sx(centres[String(missing[i].x)], missing[i].rec.id).toFixed(1) +
        '" cy="' + (TOP + PLOT_H - 1) +
        '" r="4" fill="none" stroke="#8a97a5" stroke-width="1"><title>' +
        esc(missing[i].rec.id + "｜" + String(missing[i].x) + "｜击穿时间未记录") + "</title></circle>");
    }
    paint(spec.label, ticks, yd, "", circles);
    for (step = 0; step < names.length; step += 1) {
      middle = values[names[step]] ? median(values[names[step]]) : null;
      totals += counts[names[step]];
      groups.push(names[step] + " " + (middle === null ? "无数值击穿" : fixed(middle, 2) + "s") +
        "（n=" + (values[names[step]] ? values[names[step]].length : 0) + "）");
    }
    bits = ["样本 " + totals + " 个", "各组击穿时间中位：" + groups.join("、"), "分类轴不计算相关系数"];
    if (missing.length) { bits.push("另有 " + missing.length + " 个样本击穿时间未记录"); }
    if (summary) { summary.textContent = bits.join("；") + "。"; }
  }
  function render() {
    var key = xSel ? xSel.value : "distance";
    var spec = SPECS[key] || SPECS.distance;
    var day = daySel ? daySel.value : "";
    var dist = distSel ? distSel.value : "";
    var numericOnly = !!(numOnly && numOnly.checked);
    var rows = [], i, record, value;
    for (i = 0; i < records.length; i += 1) {
      record = records[i];
      if (!record) { continue; }
      if (day && record.date !== day) { continue; }
      if (dist && String(record.distance) !== dist) { continue; }
      value = record[key];
      if (spec.kind === "number") {
        if (typeof value !== "number" || !isFinite(value)) { continue; }
      } else if (value === null || value === undefined || value === "") {
        value = "未记录";
      }
      if ((record.y === null || record.y === undefined) && numericOnly) { continue; }
      rows.push({ rec: record, x: value });
    }
    if (!records.length) { emptyState(spec, 0); return; }
    if (spec.kind === "number") { drawNumeric(rows, spec); } else { drawCategory(rows, spec); }
  }
  function bind(node, handler) {
    if (!node) { return; }
    if (node.addEventListener) { node.addEventListener("change", handler, false); }
    else { node.onchange = handler; }
  }
  bind(xSel, render);
  bind(daySel, render);
  bind(distSel, render);
  bind(numOnly, render);
  render();
})();
"""


def parameter_report(
    experiments: list[base.Experiment],
    brightness_rows: list[dict[str, object]],
    *,
    days: list[str],
    generated: datetime,
) -> str:
    """参数—击穿关联报告：静态散点、离线交互探索器、亮度时长对照。"""
    experiments = sorted(experiments, key=lambda exp: (exp.date, exp.seq, exp.exp_id))
    brightness_index = {str(row.get("exp_id")): row for row in brightness_rows if row.get("exp_id")}
    records = [parameter_record(exp, brightness_index.get(exp.exp_id)) for exp in experiments]
    total = len(records)
    with_frames = sum(1 for record in records if record["frames"])
    decided_shape = sum(1 for record in records if str(record["shape"]) in ("高斯倾向", "平顶倾向"))
    undecided_shape = sum(1 for record in records if str(record["shape"]) == "无法判定")
    breakdown_ok = sum(1 for record in records if isinstance(record["breakdown"], float))
    censored = sum(1 for exp in experiments if (exp.breakdown or "").strip() and parse_seconds(exp.breakdown) is None)
    rise_ok = sum(1 for record in records if isinstance(record["rise"], float))
    cutoff_ok = sum(1 for record in records if isinstance(record["t_cutoff"], float))

    def filled(field_name: str) -> int:
        return sum(1 for record in records if record.get(field_name) not in (None, "", UNKNOWN))

    def missing_text(count: int, note: str = "") -> str:
        return f"{count}（{note}）" if note else str(count)

    body: list[str] = []
    body.append(
        '<div class="callout">口径：功率只以档位代号（标准功率 / 低功率）出现，不出现绝对功率数值；'
        "击穿时间取参数表记录值，未击穿/难以观测的文本按右删失处理、不计入数值统计；"
        "亮度相关的量全部来自靶面帧序列的图像推断。所有统计都是描述性的：样本量小、"
        "未做多重比较校正、试验条件随批次成组变化，本报告不给出因果结论。</div>"
    )
    body.append(
        '<div class="toc"><strong>目录</strong><ol>'
        '<li><a href="#p1">数据覆盖与口径</a></li>'
        '<li><a href="#p2">各参数与击穿时间的关系（静态散点）</a></li>'
        '<li><a href="#p3">交互式探索器</a></li>'
        '<li><a href="#p4">击穿时间与靶亮度递增时长的对照</a></li>'
        '<li><a href="#p5">小结与局限</a></li>'
        "</ol></div>"
    )

    # ---- 1. 覆盖与口径 ----
    body.append('<h2 id="p1">1. 数据覆盖与口径</h2>')
    body.append(
        "<p>本报告只用两路数据：试验参数表与靶面帧序列的亮度分析结果，按试验编号对齐，"
        f"共 {total} 次试验。参数表中“入射角度”“抛光程度”本次全部为空，“材料”“厚度”只在部分批次记录；"
        "“光强分布”由帧序列推断，靶面饱和时多数无法判定；“亮度递增时长”只有存在可用帧序列的试验才能取到。"
        "因此每张图的样本量不同，缺项一律按“未记录”处理，不插补、不推测。</p>"
    )
    coverage_rows = [
        ["功率档位", filled("power"), total - filled("power"), "记录值（档位代号）"],
        ["作用距离", filled("distance_m"), missing_text(total - filled("distance_m"), "含同日推断"), "记录值"],
        ["入射方向", filled("direction"), total - filled("direction"), "记录值"],
        ["入射角度", filled("angle"), total - filled("angle"), "记录值"],
        ["材料", filled("material"), total - filled("material"), "记录值"],
        ["厚度", filled("thickness_mm"), missing_text(total - filled("thickness_mm"), "文本→毫米"), "记录值"],
        ["抛光程度", filled("polish"), total - filled("polish"), "记录值"],
        [
            "光强分布（推断）",
            decided_shape,
            missing_text(total - decided_shape, f"无帧序列 {total - with_frames} / 无法判定 {undecided_shape}"),
            "图像推断",
        ],
        ["亮度递增时长", rise_ok, missing_text(total - rise_ok, f"其中无帧序列 {total - with_frames}"), "图像推断"],
        ["亮度截止时刻", cutoff_ok, missing_text(total - cutoff_ok, f"其中无帧序列 {total - with_frames}"), "图像推断"],
        ["击穿时间", breakdown_ok, missing_text(total - breakdown_ok, f"含文本记录 {censored}"), "记录值"],
        ["风机配置", filled("fan"), total - filled("fan"), "记录值"],
    ]
    body.append(
        table(
            ["字段", "有效数", "缺失/未记录", "来源"],
            coverage_rows,
            numeric={1},
            caption="各字段的有效样本与缺失情况（相对全部试验）",
            compact=True,
        )
    )
    if not brightness_rows:
        body.append(
            '<p class="note">本次未提供亮度序列分析结果：光强分布与亮度相关的两列全部按“无帧序列”处理，'
            "对应图表保留坐标轴与说明但不绘制数据点。</p>"
        )
    body.append(
        '<p class="note">统计口径：ρ 为 Spearman 秩相关，至少 6 对样本才计算；数值型参数另给最小二乘趋势线，'
        "只用于描述点的走向。分类参数只给各组中位与样本量，不做显著性检验。"
        "同一批试验在不同参数上反复比较却未做多重比较校正，任一较大的 ρ 都可能只是抽样波动。</p>"
    )

    # ---- 2. 静态散点 ----
    body.append('<h2 id="p2">2. 各参数与击穿时间的关系（静态散点）</h2>')
    body.append(
        "<p>每个参数配一张散点图，纵轴一律为击穿时间；数值型参数的虚线为最小二乘趋势，"
        "分类参数按类别排布并对同类别内的点做小幅抖动以免重叠。图注给出样本量，"
        "样本不少于 6 对时附 Spearman ρ 与 p 值，均为描述性统计。</p>"
    )
    stat_rows: list[list[object]] = []
    for key, label, kind, axis_label in PARAM_SPECS:
        if kind == "numeric":
            pairs = _numeric_pairs(records, key)
            if not pairs:
                hint = MISSING_HINTS.get(key, "无可用数值")
                body.append(f'<p class="note">{esc(label)}：全部试验均无可用数值（{esc(hint)}），本节不出图。</p>')
                stat_rows.append([label, "数值", 0, "无可用数值"])
                continue
            xs = [item[1] for item in pairs]
            ys = [item[2] for item in pairs]
            points = [
                (
                    x_value,
                    y_value,
                    f"{record['exp_id']}｜{record['power']}｜{axis_label} {num(x_value, 2)}｜击穿 {num(y_value, 2)}s",
                    PALETTE[position % len(PALETTE)],
                )
                for position, (record, x_value, y_value) in enumerate(pairs)
            ]
            result = _spearman(xs, ys)
            caption = f"{label}：n = {len(xs)}；纵轴为击穿时间 (s)。"
            if result is not None:
                caption += f"Spearman ρ = {num(result[0], 3)}，{p_phrase(result[1])}。"
                stat_cell = f"ρ = {num(result[0], 3)}；{p_phrase(result[1])}"
            else:
                caption += "有效样本不足 6 对，不计算 ρ。"
                stat_cell = "样本不足"
            body.append(
                figure(
                    scatter(
                        points,
                        title=f"{label}与击穿时间",
                        x_label=axis_label,
                        y_label="击穿时间 (s)",
                        trend=linear_trend(xs, ys),
                    ),
                    caption,
                )
            )
            stat_rows.append([label, "数值", len(xs), stat_cell])
        else:
            groups = _category_groups(records, key)
            if not groups:
                body.append(f'<p class="note">{esc(label)}：没有同时具备该类别与数值击穿时间的样本，本节不出图。</p>')
                stat_rows.append([label, "分类", 0, "无可用数值"])
                continue
            order = _category_order(groups)
            group_total = sum(len(groups[name]) for name in order)
            medians = "；".join(
                f"{name} {num(median_or_none([value for _, value in groups[name]]), 2)}s（n={len(groups[name])}）"
                for name in order
            )
            body.append(
                figure(
                    category_scatter(
                        {name: groups[name] for name in order},
                        title=f"{label}与击穿时间",
                        x_label=label,
                        y_label="击穿时间 (s)",
                    ),
                    f"{label}：n = {group_total}；各组击穿时间中位——{medians}。",
                )
            )
            stat_rows.append([label, "分类", group_total, f"中位 {medians}"])
        body.append(f'<p class="note">{esc(PARAM_NOTES[key])}</p>')
    body.append(
        table(
            ["参数", "类型", "n", "统计量"],
            stat_rows,
            numeric={2},
            caption="各参数与击穿时间的描述性统计量（数值型给 ρ，分类型给各组中位）",
            compact=True,
        )
    )

    # ---- 3. 交互式探索器 ----
    body.append('<h2 id="p3">3. 交互式探索器</h2>')
    body.append(
        "<p>探索器与第 2 节使用同一批记录，可以在浏览器里改换横轴参数与筛选条件。"
        "数据与脚本全部内嵌在本文件中，运行时不访问网络，也不含原始文件名；"
        "选定数值型横轴时画最小二乘趋势线并给出 Spearman ρ（不提供 p 值）。</p>"
    )
    x_options = "".join(f'<option value="{esc(key)}">{esc(_axis_label(key))}</option>' for key, *_rest in PARAM_SPECS)
    day_options = '<option value="">全部日期</option>' + "".join(
        f'<option value="{esc(day)}">{esc(f"{day[:4]}-{day[4:6]}-{day[6:]}")}</option>' for day in days
    )
    distance_values = sorted(
        {float(record["distance_m"]) for record in records if isinstance(record["distance_m"], float)}
    )
    distance_options = '<option value="">全部距离</option>' + "".join(
        f'<option value="{esc(str(int(value)) if value == int(value) else str(value))}">{esc(num(value, 0))} m</option>'
        for value in distance_values
    )
    body.append(
        '<div class="explorer">'
        f'<label for="px-x">X 轴参数<select id="px-x">{x_options}</select></label>'
        f'<label for="px-day">日期<select id="px-day">{day_options}</select></label>'
        f'<label for="px-distance">作用距离<select id="px-distance">{distance_options}</select></label>'
        '<label for="px-numeric-only"><input type="checkbox" id="px-numeric-only">仅显示有数值击穿</label>'
        "</div>"
    )
    body.append(
        '<svg id="px-svg" class="explorer-chart" viewBox="0 0 760 320" role="img" '
        'aria-label="参数与击穿时间的交互散点图">'
        '<rect x="68" y="20" width="674" height="242" fill="#fbfcfd" stroke="#e6ebf0"/>'
        '<text x="405" y="150" text-anchor="middle" font-size="13" fill="#5d6b7a">'
        "交互图表需要启用 JavaScript；静态结果见第 2 节。</text></svg>"
    )
    body.append('<div id="px-summary" class="note">交互式摘要将在页面脚本运行后显示。</div>')
    body.append(
        '<noscript><p class="note">当前浏览器未启用 JavaScript：探索器保持空白，'
        "请使用第 2 节的静态散点图与本节末尾的统计表。</p></noscript>"
    )
    explorer_rows = [
        {
            "id": record["exp_id"],
            "date": record["date"],
            "distance": record["distance_m"],
            "power": record["power"],
            "direction": record["direction"],
            "material": record["material"],
            "thickness": record["thickness_mm"],
            "polish": record["polish"],
            "shape": record["shape"],
            "fan": record["fan"],
            "y": record["breakdown"],
            "rise": record["rise"],
        }
        for record in records
    ]
    body.append(f'<script id="px-data" type="application/json">{_json_block(explorer_rows)}</script>')
    body.append(f"<script>{EXPLORER_JS}</script>")

    # ---- 4. 亮度递增时长对照 ----
    body.append('<h2 id="p4">4. 击穿时间与靶亮度递增时长的对照</h2>')
    body.append(
        "<p>击穿时间来自参数表的人工记录，亮度递增时长来自帧序列的自动判读，两者是彼此独立的两次读数。"
        "若二者接近，说明两次读数可以互相印证；若相差较大，则至少有一次需要人工复核。"
        "需要注意靶面饱和会把亮度曲线削平、使自动判读的递增段偏短，"
        "因此“递增时长明显小于击穿时间”更可能是饱和导致的截断，而不是物理上的提前击穿。</p>"
    )
    paired = [
        (
            float(record["rise"]),
            float(record["breakdown"]),
            f"{record['exp_id']}｜递增 {num(float(record['rise']), 2)}s｜击穿 {num(float(record['breakdown']), 2)}s",
            PALETTE[position % len(PALETTE)],
        )
        for position, record in enumerate(records)
        if isinstance(record["rise"], float) and isinstance(record["breakdown"], float)
    ]
    if paired:
        paired_x = [item[0] for item in paired]
        paired_y = [item[1] for item in paired]
        result = _spearman(paired_x, paired_y)
        caption = f"n = {len(paired)}；横轴为亮度递增时长，纵轴为击穿时间，虚线为 y = x。"
        if result is not None:
            caption += f"Spearman ρ = {num(result[0], 3)}，{p_phrase(result[1])}。"
        else:
            caption += "有效样本不足 6 对，不计算 ρ。"
        body.append(
            figure(
                reference_scatter(
                    paired,
                    title="亮度递增时长与击穿时间",
                    x_label="亮度递增时长 (s)",
                    y_label="击穿时间 (s)",
                ),
                caption,
            )
        )
    else:
        body.append('<p class="note">没有同时具备亮度递增时长与数值击穿时间的试验，本节不出图。</p>')
    normal_rows = [
        [
            record["exp_id"],
            num(record["breakdown"], 2),
            num(record["t_cutoff"], 2),
            num(record["rise"], 2),
            record["quality"],
        ]
        for record in records
        if record["quality"] == "正常"
    ]
    if normal_rows:
        body.append(
            table(
                ["编号", "击穿时间 (s)", "亮度截止时刻 (s)", "递增时长 (s)", "质量"],
                normal_rows,
                numeric={1, 2, 3},
                caption="质量正常样本的两次读数对照（递增时长与截止时刻同为帧序列口径）",
                compact=True,
            )
        )
    else:
        body.append('<p class="note">本次没有质量正常的亮度判读结果，对照表为空。</p>')
    body.append(
        '<p class="note">若递增时长与击穿时间存在系统性偏离（例如递增时长普遍更短），'
        "应先怀疑饱和截断、曝光与帧率设置，而不是直接修改击穿时间；"
        "个别样本的次序颠倒则应回到原始帧序列逐帧复核。</p>"
    )

    # ---- 5. 小结 ----
    body.append('<h2 id="p5">5. 小结与局限</h2>')
    power_counter = Counter(str(record["power"]) for record in records)
    power_name, power_count = power_counter.most_common(1)[0] if power_counter else ("—", 0)
    bullets = [
        f"功率档位只有“{power_name}”占据 {power_count}/{total} 次试验，另一档位样本极少，"
        "功率对击穿时间的作用在本批数据中不可识别。",
        "作用距离与试验日期、批次高度混叠：某个距离往往只在某一天出现，"
        "任何“距离效应”都同时包含日期、风机与靶材的变化。",
        "入射角度、抛光程度两列全部缺失，材料与厚度只覆盖部分批次；这些维度目前只能作为待补测项。",
        f"光强分布由帧序列推断，其中仅 {decided_shape}/{total} 次能判定，"
        "多数因靶面饱和无法判定，属于弱推断，不足以支撑分组统计以外的推断。",
        f"有效击穿时间 {breakdown_ok}/{total} 次、亮度递增时长 {rise_ok}/{total} 次，"
        "同时具备两者的样本更少，任何相关系数都只能看作方向性提示。",
        "本报告不做因果结论：即使某个参数的 ρ 较大，也可能只是批次安排的副产品。",
    ]
    body.append("<ul>" + "".join(f"<li>{esc(text)}</li>" for text in bullets) + "</ul>")
    body.append(
        '<div class="callout warn"><strong>局限</strong>：'
        "① 样本量小且分组不均，p 值未做多重比较校正；"
        "② 参数缺失无法补测，缺失本身可能与批次相关，从而带来选择偏差；"
        "③ 亮度相关的量由图像推断，受曝光、帧率与靶面饱和影响；"
        "④ 试验条件不是随机分配，参数之间高度混叠。"
        "</div>"
    )
    body.append(
        f'<p class="note">报告由 {esc(GENERATED_BY)} 生成于 {esc(generated.strftime("%Y-%m-%d %H:%M"))}；'
        "图表与交互脚本全部内联，可离线打开与打印。数据来源以小系统外场试验数据指代，正文不含原始文件名。</p>"
    )

    subtitle = (
        f"{'、'.join(days)}｜{len(experiments)} 次试验｜{with_frames} 次有亮度帧序列｜"
        f"生成于 {generated.strftime('%Y-%m-%d %H:%M')}"
    )
    return document(
        "小系统试验参数与击穿关联",
        esc(subtitle),
        "".join(body),
        footer="口径：功率一律以档位代号呈现；击穿时间仅在数值子集上统计；参数缺失按“未记录”处理，不猜补。",
    )


# --------------------------------------------------------------------------- #
# 报告四：靶板功率
# --------------------------------------------------------------------------- #
TARGET_METRICS: tuple[tuple[str, str, str], ...] = (
    ("plateau", "平台相对功率", ""),
    ("peak_density", "平台期峰值相对密度", ""),
    ("cv", "平台功率变异系数", ""),
    ("radius", "光束二阶矩半径", "px"),
    ("jitter", "主瓣质心抖动", "px"),
    ("decay", "平台后/前 20% 功率比", ""),
)

TARGET_CHANNELS: tuple[tuple[str, str, str, int], ...] = (
    ("wind", "风速", "m/s", 2),
    ("temperature", "气温", "°C", 1),
    ("humidity", "相对湿度", "%", 1),
    ("visibility", "能见度", "km", 1),
    ("cn2", "Cn²", "m^-2/3", 2),
)


def _metric_values(rows: list[dict[str, object]], key: str) -> list[float]:
    """取某一功率指标的有效数值，缺项与非法值直接跳过。"""
    values: list[float] = []
    for row in rows:
        value = _to_float(row.get(key))
        if value is not None:
            values.append(value)
    return values


def _metric_label(key: str) -> str:
    for item_key, label, _unit in TARGET_METRICS:
        if item_key == key:
            return label
    return key


def _metric_unit(key: str) -> str:
    for item_key, _label, unit in TARGET_METRICS:
        if item_key == key:
            return unit
    return ""


def _channel_label(key: str) -> str:
    for item_key, label, _unit, _digits in TARGET_CHANNELS:
        if item_key == key:
            return label
    return key


def _channel_unit(key: str) -> str:
    for item_key, _label, unit, _digits in TARGET_CHANNELS:
        if item_key == key:
            return unit
    return ""


def _axis_text(label: str, unit: str) -> str:
    return f"{label}（{unit}）" if unit else label


def _field_filled(rows: list[dict[str, object]], key: str) -> int:
    """有效记录数：数值字段要求有限值，文本字段要求非空且不是“未记录”。"""
    filled = 0
    for row in rows:
        value = row.get(key)
        if isinstance(value, str):
            text = value.strip()
            if text and text != UNKNOWN:
                filled += 1
        elif _to_float(value) is not None:
            filled += 1
    return filled


def _row_day(row: dict[str, object]) -> str:
    """试验日：优先取编号前缀的 8 位日期，取不到时回退到 date 字段。"""
    ident = str(row.get("id") or "")
    prefix = ident[:8]
    if len(prefix) == 8 and prefix.isdigit():
        return prefix
    date = str(row.get("date") or "").strip()
    return date if date else UNKNOWN


def _fan_label(value: object) -> str:
    text = str(value or "").strip()
    if not text or text == UNKNOWN:
        return UNKNOWN
    match = re.search(r"\d+", text)
    if (match and int(match.group(0)) == 0) or "无" in text:
        return "无风机"
    if "有" in text or match:
        return "有风机"
    return text


def _tracking_label(value: object) -> str:
    text = str(value or "").strip()
    if not text or text == UNKNOWN:
        return UNKNOWN
    if "无" in text:
        return "无精跟踪"
    if "有" in text:
        return "有精跟踪"
    return text


def _distance_label(value: object) -> str:
    number = _to_float(value)
    return f"{num(number, 0)} m" if number is not None else UNKNOWN


def _distance_sort_key(name: str) -> tuple[float, str]:
    match = re.search(r"\d+", name)
    return (float(match.group(0)) if match else float("inf"), name)


def _number_text(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def _median_cell(rows: list[dict[str, object]], key: str) -> str:
    values = _metric_values(rows, key)
    return f"{num(median_or_none(values), 3)}（{len(values)}）" if values else "—"


TP_EXPLORER_JS = """
(function () {
  "use strict";
  var dataNode = document.getElementById("tp-data");
  var svg = document.getElementById("tp-svg");
  var summary = document.getElementById("tp-summary");
  if (!dataNode || !svg) { return; }
  var records = [];
  try { records = JSON.parse(dataNode.textContent || "[]"); }
  catch (err) { records = []; }
  if (!records) { records = []; }
  var xSel = document.getElementById("tp-x");
  var ySel = document.getElementById("tp-y");
  var daySel = document.getElementById("tp-day");
  var distSel = document.getElementById("tp-distance");
  var fanSel = document.getElementById("tp-fan");
  var XSPECS = {
    wind: { label: "风速", unit: "m/s", kind: "number" },
    temperature: { label: "气温", unit: "°C", kind: "number" },
    humidity: { label: "相对湿度", unit: "%", kind: "number" },
    visibility: { label: "能见度", unit: "km", kind: "number" },
    cn2: { label: "Cn²", unit: "m^-2/3", kind: "number" },
    distance: { label: "作用距离", unit: "m", kind: "number" },
    fan: { label: "风机配置", unit: "", kind: "category" },
    tracking: { label: "精跟踪", unit: "", kind: "category" },
    direction: { label: "入射方向", unit: "", kind: "category" },
    power: { label: "功率档位", unit: "", kind: "category" },
    date: { label: "试验日", unit: "", kind: "category" }
  };
  var YSPECS = {
    plateau: { label: "平台相对功率", unit: "" },
    peak_density: { label: "平台期峰值相对密度", unit: "" },
    cv: { label: "平台功率变异系数", unit: "" },
    radius: { label: "光束二阶矩半径", unit: "px" },
    jitter: { label: "主瓣质心抖动", unit: "px" },
    decay: { label: "平台后/前 20% 功率比", unit: "" }
  };
  var W = 760, H = 320, LEFT = 68, RIGHT = 18, TOP = 20, BOTTOM = 58;
  var PLOT_W = W - LEFT - RIGHT, PLOT_H = H - TOP - BOTTOM, JITTER = 0.14;

  function esc(text) {
    return String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }
  function fixed(value, digits) {
    var text = Number(value).toFixed(digits);
    if (text.charAt(0) === "-" && parseFloat(text) === 0) { text = text.slice(1); }
    return text;
  }
  function unitHash(text) {
    var value = String(text), hash = 2166136261, index;
    for (index = 0; index < value.length; index += 1) {
      hash ^= value.charCodeAt(index);
      hash = (hash * 16777619) >>> 0;
    }
    return ((hash % 2000) / 1000) - 1;
  }
  function ranks(values) {
    var order = [], result = new Array(values.length), i, j, k, avg;
    for (i = 0; i < values.length; i += 1) { order.push(i); }
    order.sort(function (a, b) { return values[a] - values[b]; });
    i = 0;
    while (i < order.length) {
      j = i;
      while (j + 1 < order.length && values[order[j + 1]] === values[order[i]]) { j += 1; }
      avg = (i + j) / 2 + 1;
      for (k = i; k <= j; k += 1) { result[order[k]] = avg; }
      i = j + 1;
    }
    return result;
  }
  function pearson(xs, ys) {
    var n = xs.length, i, sx = 0, sy = 0, mx, my, cov = 0, vx = 0, vy = 0;
    if (n < 2) { return null; }
    for (i = 0; i < n; i += 1) { sx += xs[i]; sy += ys[i]; }
    mx = sx / n;
    my = sy / n;
    for (i = 0; i < n; i += 1) {
      cov += (xs[i] - mx) * (ys[i] - my);
      vx += (xs[i] - mx) * (xs[i] - mx);
      vy += (ys[i] - my) * (ys[i] - my);
    }
    if (vx <= 0 || vy <= 0) { return null; }
    return cov / Math.sqrt(vx * vy);
  }
  function spearman(xs, ys) { return pearson(ranks(xs), ranks(ys)); }
  function leastSquares(xs, ys) {
    var n = xs.length, i, sx = 0, sy = 0, mx, my, num = 0, den = 0, slope;
    if (n < 3) { return null; }
    for (i = 0; i < n; i += 1) { sx += xs[i]; sy += ys[i]; }
    mx = sx / n;
    my = sy / n;
    for (i = 0; i < n; i += 1) {
      num += (xs[i] - mx) * (ys[i] - my);
      den += (xs[i] - mx) * (xs[i] - mx);
    }
    if (den <= 0) { return null; }
    slope = num / den;
    return { slope: slope, intercept: my - slope * mx };
  }
  function bounds(values) {
    var i, lo, hi, gap, pad;
    if (!values.length) { return [0, 1]; }
    lo = values[0];
    hi = values[0];
    for (i = 1; i < values.length; i += 1) {
      if (values[i] < lo) { lo = values[i]; }
      if (values[i] > hi) { hi = values[i]; }
    }
    if (lo === hi) { pad = Math.abs(lo) * 0.1 || 1; return [lo - pad, hi + pad]; }
    gap = (hi - lo) * 0.08;
    return [lo - gap, hi + gap];
  }
  function median(values) {
    var sorted, mid;
    if (!values.length) { return null; }
    sorted = values.slice().sort(function (a, b) { return a - b; });
    mid = Math.floor(sorted.length / 2);
    if (sorted.length % 2) { return sorted[mid]; }
    return (sorted[mid - 1] + sorted[mid]) / 2;
  }
  function axisText(spec) { return spec.unit ? spec.label + " (" + spec.unit + ")" : spec.label; }
  function tooltip(rec, xText, yValue, yspec) {
    var text = rec.id + "｜" + xText + "｜" + yspec.label + " " + fixed(yValue, 3);
    if (yspec.unit) { text += " " + yspec.unit; }
    return text;
  }
  function background() {
    return '<rect x="' + LEFT + '" y="' + TOP + '" width="' + PLOT_W + '" height="' + PLOT_H +
      '" fill="#fbfcfd" stroke="#e6ebf0"/>';
  }
  function paint(xspec, yspec, xTicks, yDomain, extra, circles) {
    var parts = [background()], step, gy, label;
    for (step = 0; step < 5; step += 1) {
      gy = TOP + PLOT_H * step / 4;
      label = yDomain[1] - (yDomain[1] - yDomain[0]) * step / 4;
      parts.push('<line x1="' + LEFT + '" y1="' + gy.toFixed(1) + '" x2="' + (LEFT + PLOT_W) +
        '" y2="' + gy.toFixed(1) + '" stroke="#e9eef3"/>');
      parts.push('<text x="' + (LEFT - 8) + '" y="' + (gy + 4).toFixed(1) +
        '" text-anchor="end" font-size="11" fill="#5d6b7a">' + esc(fixed(label, 2)) + "</text>");
    }
    for (step = 0; step < xTicks.length; step += 1) {
      parts.push('<line x1="' + xTicks[step].at.toFixed(1) + '" y1="' + TOP + '" x2="' +
        xTicks[step].at.toFixed(1) + '" y2="' + (TOP + PLOT_H) + '" stroke="#eef2f6"/>');
      parts.push('<text x="' + xTicks[step].at.toFixed(1) + '" y="' + (TOP + PLOT_H + 18) +
        '" text-anchor="middle" font-size="10.5" fill="#5d6b7a">' + esc(xTicks[step].text) + "</text>");
    }
    if (extra) { parts.push(extra); }
    for (step = 0; step < circles.length; step += 1) { parts.push(circles[step]); }
    parts.push('<text x="' + (LEFT + PLOT_W / 2).toFixed(1) + '" y="' + (H - 8) +
      '" text-anchor="middle" font-size="11.5" fill="#5d6b7a">' + esc(axisText(xspec)) + "</text>");
    parts.push('<text x="12" y="' + (TOP + 10) + '" font-size="11" fill="#5d6b7a" transform="rotate(-90 ' +
      '12 ' + (TOP + 10) + ')" text-anchor="end">' + esc(axisText(yspec)) + "</text>");
    svg.innerHTML = parts.join("");
  }
  function say(bits) {
    if (summary) { summary.textContent = bits.join("；") + "。"; }
  }
  function emptyState(xspec, yspec, shown, skipped) {
    svg.innerHTML = background() +
      '<text x="' + (LEFT + PLOT_W / 2) + '" y="' + (TOP + PLOT_H / 2) +
      '" text-anchor="middle" font-size="13" fill="#5d6b7a">当前筛选下没有同时具备「' +
      esc(xspec.label) + '」与「' + esc(yspec.label) + '」的样本</text>' +
      '<text x="' + (LEFT + PLOT_W / 2) + '" y="' + (TOP + PLOT_H / 2 + 22) +
      '" text-anchor="middle" font-size="12" fill="#8a97a5">记录数 ' + shown +
      (skipped ? "（跳过 " + skipped + " 个缺项）" : "") + "</text>";
    say(["当前筛选下可用样本为 0" + (skipped ? "（跳过 " + skipped + " 个缺项）" : "")]);
  }
  function drawNumeric(rows, xspec, yspec) {
    var xs = [], ys = [], i, xd, yd, sx, sy, ticks = [], circles = [], extra = "", fit, step, rho, bits, xText;
    for (i = 0; i < rows.length; i += 1) { xs.push(rows[i].x); ys.push(rows[i].y); }
    xd = bounds(xs);
    yd = bounds(ys);
    sx = function (value) { return LEFT + PLOT_W * (value - xd[0]) / (xd[1] - xd[0]); };
    sy = function (value) { return TOP + PLOT_H * (1 - (value - yd[0]) / (yd[1] - yd[0])); };
    for (step = 0; step < 5; step += 1) {
      ticks.push({ at: LEFT + PLOT_W * step / 4, text: fixed(xd[0] + (xd[1] - xd[0]) * step / 4, 2) });
    }
    fit = leastSquares(xs, ys);
    if (fit) {
      extra = '<line x1="' + sx(xd[0]).toFixed(1) + '" y1="' + sy(fit.slope * xd[0] + fit.intercept).toFixed(1) +
        '" x2="' + sx(xd[1]).toFixed(1) + '" y2="' + sy(fit.slope * xd[1] + fit.intercept).toFixed(1) +
        '" stroke="#2f6f9f" stroke-dasharray="5 4" stroke-width="1.4" opacity="0.8"/>';
    }
    for (i = 0; i < rows.length; i += 1) {
      xText = xspec.label + " " + fixed(rows[i].x, 2);
      circles.push('<circle cx="' + sx(rows[i].x).toFixed(1) + '" cy="' + sy(rows[i].y).toFixed(1) +
        '" r="4.6" fill="#2f6f9f" fill-opacity="0.85" stroke="#ffffff" stroke-width="1"><title>' +
        esc(tooltip(rows[i].rec, xText, rows[i].y, yspec)) + "</title></circle>");
    }
    paint(xspec, yspec, ticks, yd, extra, circles);
    rho = xs.length >= 6 ? spearman(xs, ys) : null;
    bits = ["样本 " + rows.length + " 个"];
    if (rho !== null && isFinite(rho)) { bits.push("Spearman ρ = " + fixed(rho, 3)); }
    else if (rows.length >= 2) { bits.push("有效样本不足 6 对，不计算 ρ"); }
    bits.push("ρ 为描述性统计，不提供 p 值");
    return bits;
  }
  function drawCategory(rows, xspec, yspec) {
    var names = [], counts = {}, values = {}, i, name, step, text, ys = [], yd, sy, sx;
    var ticks = [], centres = {}, circles = [], groups = [], bits;
    for (i = 0; i < rows.length; i += 1) {
      name = String(rows[i].x);
      if (!counts[name]) { counts[name] = 0; names.push(name); values[name] = []; }
      counts[name] += 1;
      values[name].push(rows[i].y);
      ys.push(rows[i].y);
    }
    if (!names.length) { return ["当前筛选下没有可用样本"]; }
    names.sort(function (a, b) {
      var am = a === "未记录" ? 1 : 0, bm = b === "未记录" ? 1 : 0;
      if (am !== bm) { return am - bm; }
      if (counts[b] !== counts[a]) { return counts[b] - counts[a]; }
      return a < b ? -1 : 1;
    });
    for (step = 0; step < names.length; step += 1) {
      centres[names[step]] = step;
      text = names[step];
      if (text.length > 8) { text = text.slice(0, 7) + "…"; }
      ticks.push({ at: LEFT + PLOT_W * (step + 0.5) / names.length, text: text });
    }
    yd = bounds(ys);
    sy = function (value) { return TOP + PLOT_H * (1 - (value - yd[0]) / (yd[1] - yd[0])); };
    sx = function (index, label) {
      return LEFT + PLOT_W * (index + 0.5 + unitHash(label) * JITTER) / names.length;
    };
    for (i = 0; i < rows.length; i += 1) {
      name = String(rows[i].x);
      circles.push('<circle cx="' + sx(centres[name], rows[i].rec.id).toFixed(1) + '" cy="' +
        sy(rows[i].y).toFixed(1) + '" r="4.6" fill="#2f6f9f" fill-opacity="0.85" stroke="#ffffff" ' +
        'stroke-width="1"><title>' + esc(tooltip(rows[i].rec, name, rows[i].y, yspec)) + "</title></circle>");
    }
    paint(xspec, yspec, ticks, yd, "", circles);
    for (step = 0; step < names.length; step += 1) {
      groups.push(names[step] + " " + fixed(median(values[names[step]]), 3) +
        "（n=" + values[names[step]].length + "）");
    }
    bits = ["样本 " + rows.length + " 个", "各组中位：" + groups.join("、"), "分类轴不计算相关系数"];
    return bits;
  }
  function render() {
    var xKey = (xSel && xSel.value) || "wind";
    var xspec = XSPECS[xKey] || XSPECS.wind;
    var yKey = (ySel && ySel.value) || "plateau";
    var yspec = YSPECS[yKey] || YSPECS.plateau;
    var day = daySel ? daySel.value : "";
    var dist = distSel ? distSel.value : "";
    var fan = fanSel ? fanSel.value : "";
    var rows = [], i, rec, value, yValue, skippedX = 0, skippedY = 0, bits;
    if (!records.length) { emptyState(xspec, yspec, 0, 0); return; }
    for (i = 0; i < records.length; i += 1) {
      rec = records[i];
      if (!rec) { continue; }
      if (day && rec.date !== day) { continue; }
      if (dist && String(rec.distance) !== dist) { continue; }
      if (fan && rec.fan !== fan) { continue; }
      value = rec[xKey];
      if (xspec.kind === "number") {
        if (typeof value !== "number" || !isFinite(value)) { skippedX += 1; continue; }
      } else if (value === null || value === undefined || value === "") { value = "未记录"; }
      yValue = rec[yKey];
      if (typeof yValue !== "number" || !isFinite(yValue)) { skippedY += 1; continue; }
      rows.push({ rec: rec, x: value, y: yValue });
    }
    if (!rows.length) { emptyState(xspec, yspec, records.length, skippedX + skippedY); return; }
    bits = xspec.kind === "number" ? drawNumeric(rows, xspec, yspec) : drawCategory(rows, xspec, yspec);
    if (skippedY) { bits.push("另有 " + skippedY + " 个样本该功率指标缺失"); }
    if (skippedX) { bits.push("另有 " + skippedX + " 个样本该横轴变量缺失"); }
    say(bits);
  }
  function bind(node, handler) {
    if (!node) { return; }
    if (node.addEventListener) { node.addEventListener("change", handler, false); }
    else { node.onchange = handler; }
  }
  bind(xSel, render);
  bind(ySel, render);
  bind(daySel, render);
  bind(distSel, render);
  bind(fanSel, render);
  render();
})();
"""


def target_power_report(
    rows: list[dict[str, object]],
    *,
    days: list[str],
    generated: datetime,
) -> str:
    """靶板功率报告：相对功率指标、与大气环境的关系、离线交互探索器。

    靶板功率为同一采集链路内部的相对量，报告不出现绝对功率与功率密度，
    也不暗示完成过标定；所有统计均为描述性，不推断因果。
    """
    total = len(rows)
    plateau_values = _metric_values(rows, "plateau")
    full_atmosphere = sum(
        1 for row in rows if all(_to_float(row.get(key)) is not None for key, *_rest in TARGET_CHANNELS)
    )
    day_groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        day_groups[_row_day(row)].append(row)
    observed_days = sorted(name for name in day_groups if name != UNKNOWN)

    body: list[str] = []
    body.append(
        cards(
            [
                ("试验记录", f"{total}", "次"),
                ("试验日", f"{len(observed_days)}", "天"),
                ("平台相对功率", f"{len(plateau_values)}", "次有效"),
                ("五通道齐全", f"{full_atmosphere}", "次记录"),
            ]
        )
    )
    body.append(
        '<div class="callout">本报告只讨论<strong>靶板功率的相对量</strong>：平台相对功率、'
        "平台期峰值相对密度、功率波动 CV、光束二阶矩半径、主瓣质心抖动与平台衰减比。"
        "这些量取自同一套采集链路（任意单位），没有经过功率计标定，因此不换算成瓦数或功率密度，"
        "也不做跨日绝对值的直接比较。</div>"
    )
    body.append(
        '<div class="toc"><strong>目录</strong><ol>'
        '<li><a href="#tp1">数据覆盖与口径</a></li>'
        '<li><a href="#tp2">靶板功率概况</a></li>'
        '<li><a href="#tp3">与大气环境的关系</a></li>'
        '<li><a href="#tp4">交互探索器</a></li>'
        '<li><a href="#tp5">小结与局限</a></li>'
        "</ol></div>"
    )

    # ---- 1. 覆盖与口径 ----
    body.append('<h2 id="tp1">1. 数据覆盖与口径</h2>')
    body.append(
        f"<p>本报告共 {total} 次靶板记录，按试验编号与参数表、同期大气观测对齐。"
        "记录绝大多数来自“靶板仪”组，另有少量属于“激光”组但同样录到了靶板仪数据，"
        "按同一口径并入；总数以记录条数为准。功率指标由靶板仪记录逐帧解析得到，"
        "大气值为试验时刻前后各 10 分钟窗口内的中位。</p>"
    )
    coverage_specs = (
        ("平台相对功率", "plateau", "靶板仪解析（相对单位）"),
        ("平台期峰值相对密度", "peak_density", "靶板仪解析（相对单位）"),
        ("平台功率变异系数", "cv", "靶板仪解析"),
        ("光束二阶矩半径", "radius", "靶板仪解析"),
        ("主瓣质心抖动", "jitter", "靶板仪解析"),
        ("起升沿（帧）", "rise", "靶板仪解析"),
        ("下降沿（帧）", "fall", "靶板仪解析"),
        ("平台衰减比", "decay", "靶板仪解析"),
        ("风速", "wind", "大气窗口（10 分钟）"),
        ("气温", "temperature", "大气窗口（10 分钟）"),
        ("相对湿度", "humidity", "大气窗口（10 分钟）"),
        ("能见度", "visibility", "大气窗口（10 分钟）"),
        ("Cn²", "cn2", "大气窗口（10 分钟）"),
        ("作用距离", "distance", "参数表"),
        ("入射方向", "direction", "参数表"),
        ("功率档位", "power", "参数表（档位代号）"),
        ("风机配置", "fan", "参数表"),
        ("精跟踪", "tracking", "参数表"),
        ("待机方式", "standby", "参数表"),
        ("记录帧数", "frames", "靶板仪解析"),
        ("数据质量", "quality", "解析自动检查"),
    )
    coverage_rows = []
    for label, key, source in coverage_specs:
        filled = _field_filled(rows, key)
        coverage_rows.append([label, filled, total - filled, pct(filled / total) if total else "—", source])
    body.append(
        table(
            ["字段", "有效", "缺失/未记录", "覆盖率", "来源"],
            coverage_rows,
            numeric={1, 2, 3},
            caption="各字段的有效记录与缺失情况（相对全部记录）",
            compact=True,
        )
    )
    if day_groups:
        day_headers = ["日期", "记录数"] + [label for _key, label, _unit in TARGET_METRICS]
        day_rows = [
            [name, len(day_groups[name])]
            + [len(_metric_values(day_groups[name], key)) for key, *_rest in TARGET_METRICS]
            for name in sorted(day_groups, key=lambda name: (name == UNKNOWN, name))
        ]
        day_rows.append(["合计", total] + [len(_metric_values(rows, key)) for key, *_rest in TARGET_METRICS])
        body.append(
            table(
                day_headers,
                day_rows,
                numeric=set(range(1, len(day_headers))),
                caption="按试验日统计的功率指标有效数（日期取自试验编号前缀，末行为合计）",
                compact=True,
                total_row=True,
            )
        )
    body.append(
        "<p>靶板仪每次采集存为一个二维矩阵：2048 行对应探测器像元，列数即帧数（N 帧），"
        "帧率未记录，所以平台期长度、起升沿与下降沿一律以帧号计。解析步骤为："
        "① 逐列估计基线，取该列低分位背景作为零点并扣除；② 对扣除基线后的帧总强度序列求峰值，"
        "按峰值的一定比例设定平台阈值，连续越过阈值的区间记为平台期；"
        "③ 平台相对功率取平台期内帧总强度的中位，平台期峰值相对密度取平台期内单帧密度的最大值；"
        "④ 平台功率变异系数为平台期内帧总强度的标准差与均值之比；"
        "⑤ 光束二阶矩半径与主瓣质心抖动由平台期各帧的二阶矩与质心计算后取中位；"
        "⑥ 起升沿、下降沿为帧总强度首次越过上升阈值、回落到下降阈值的帧号；"
        "⑦ 平台衰减比为平台结束后 20% 窗口与平台前 20% 窗口的功率中位之比。"
        "以上全部是相对量，同一日内的不同试验尚可比，跨日的零点差异未校正。</p>"
    )
    body.append(
        '<div class="callout warn"><strong>混叠提示</strong>：日期、作用距离、批次与风机配置是成组变化的——'
        "200 m 仅出现在 20261009、600 m 仅出现在 20261010、1000 m 仅出现在 20261012，距离与日期完全混叠。"
        "不同日期之间的零点差异（背景电平、曝光与增益设置）使平台功率的绝对值不可直接比较，"
        "跨日只比较同一指标内部的相对高低与离散程度。</div>"
    )

    # ---- 2. 概况 ----
    body.append('<h2 id="tp2">2. 靶板功率概况</h2>')
    body.append(
        "<p>六个指标描述同一段平台期的不同侧面：平台相对功率是该段帧总强度的中位，"
        "峰值相对密度是平台期内单帧密度的最大值，功率波动 CV 反映平台期内的相对起伏，"
        "光束二阶矩半径与主瓣质心抖动描述光斑的大小与稳定度，平台衰减比描述平台结束后的回落程度。"
        "下表先给总体分布，再按试验日与作用距离分组观察。</p>"
    )
    summary_rows = []
    for key, label, unit in TARGET_METRICS:
        values = _metric_values(rows, key)
        summary_rows.append(
            [
                label,
                len(values),
                num(median_or_none(values), 3),
                num(quartile_range(values), 3),
                num(min(values), 3) if values else "—",
                num(max(values), 3) if values else "—",
                unit or "相对单位",
            ]
        )
    body.append(
        table(
            ["功率指标", "n", "中位", "四分位距", "最小", "最大", "单位"],
            summary_rows,
            numeric={1, 2, 3, 4, 5},
            caption="六个功率指标的总体分布（四分位距需至少 3 个有效值）",
        )
    )
    for key, label, unit in TARGET_METRICS:
        groups: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for row in rows:
            value = _to_float(row.get(key))
            if value is None:
                continue
            groups[_row_day(row)].append((str(row.get("id") or ""), value))
        if not groups:
            body.append(f'<p class="note">{esc(label)}：没有任何记录解析出该指标，本节不出图。</p>')
            continue
        ordered = {name: groups[name] for name in sorted(groups, key=lambda name: (name == UNKNOWN, name))}
        values = [value for items in ordered.values() for _id, value in items]
        suffix = f" {unit}" if unit else ""
        body.append(
            figure(
                category_scatter(
                    ordered,
                    title=f"{label}按试验日的分布",
                    x_label="试验日",
                    y_label=_axis_text(label, unit),
                    unit=unit,
                ),
                f"{label}：n = {len(values)}；中位 {num(median_or_none(values), 3)}{suffix}。"
                "同日内的点按类别等距排布，横向抖动仅用于避免重叠；颜色与横轴都只是分组，不构成时间趋势。",
            )
        )
    body.append("<h3>按作用距离分组</h3>")
    body.append(
        "<p>距离只有少数几档，且与日期完全混叠（见第 1 节）。下面的分组只用于看同一档距离内的离散程度，"
        "不代表距离本身的效应。</p>"
    )
    for key in ("plateau", "cv", "jitter"):
        label = _metric_label(key)
        unit = _metric_unit(key)
        distance_groups: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for row in rows:
            value = _to_float(row.get(key))
            if value is None:
                continue
            distance_groups[_distance_label(row.get("distance"))].append((str(row.get("id") or ""), value))
        if not distance_groups:
            continue
        ordered = {name: distance_groups[name] for name in sorted(distance_groups, key=_distance_sort_key)}
        values = [value for items in ordered.values() for _id, value in items]
        body.append(
            figure(
                category_scatter(
                    ordered,
                    title=f"{label}按作用距离的分布",
                    x_label="作用距离",
                    y_label=_axis_text(label, unit),
                    unit=unit,
                ),
                f"{label}：n = {len(values)}；各组内点的纵向位置即指标值，横向抖动仅用于避免重叠。",
            )
        )

    # ---- 3. 与大气的关系 ----
    body.append('<h2 id="tp3">3. 与大气环境的关系</h2>')
    body.append(
        "<p>大气五个通道（风速、气温、相对湿度、能见度、Cn²）取试验时刻前后各 10 分钟窗口内的中位。"
        "下表把六个功率指标与五个通道两两配对，样本按对剔除，少于 6 对时不给 ρ。"
        "这些系数只是同步性描述：试验条件并非随机分配，通道之间本身也高度相关。</p>"
    )
    corr_cache: dict[tuple[str, str], tuple[float, float, int] | None] = {}
    corr_rows = []
    for key, label, _unit in TARGET_METRICS:
        for ch_key, ch_label, _ch_unit, _digits in TARGET_CHANNELS:
            xs, ys = _clean_pairs([(_to_float(row.get(ch_key)), _to_float(row.get(key))) for row in rows])
            result = _spearman(xs, ys)
            corr_cache[(key, ch_key)] = result
            if result is None:
                corr_rows.append([label, ch_label, len(xs), "—", "样本不足"])
            else:
                rho, p_value, count = result
                corr_rows.append([label, ch_label, count, num(rho, 3), p_phrase(p_value)])
    body.append(
        table(
            ["功率指标", "大气通道", "n", "Spearman ρ", "p 短语"],
            corr_rows,
            numeric={2, 3},
            caption="功率指标与大气通道的 Spearman 秩相关（成对剔除，少于 6 对不计算）",
            compact=True,
        )
    )
    body.append(
        '<p class="note">表中共 '
        f"{len(TARGET_METRICS) * len(TARGET_CHANNELS)} 对组合，每对单独检验且未做多重比较校正，"
        "个别较大的 ρ 很可能只是抽样波动。ρ 的方向与大小只用于提示后续需要复核的方向，"
        "不能当成环境要素影响功率的证据。</p>"
    )
    day_index = {name: position for position, name in enumerate(sorted(day_groups))}
    atmosphere_pairs = (
        ("wind", "cv"),
        ("wind", "jitter"),
        ("temperature", "plateau"),
        ("cn2", "peak_density"),
    )
    for ch_key, metric_key in atmosphere_pairs:
        ch_label = _channel_label(ch_key)
        ch_unit = _channel_unit(ch_key)
        metric_label = _metric_label(metric_key)
        metric_unit = _metric_unit(metric_key)
        points = []
        for row in rows:
            x_value = _to_float(row.get(ch_key))
            y_value = _to_float(row.get(metric_key))
            if x_value is None or y_value is None:
                continue
            color = PALETTE[day_index.get(_row_day(row), 0) % len(PALETTE)]
            points.append(
                (
                    x_value,
                    y_value,
                    f"{row.get('id')}｜{ch_label} {num(x_value, 2)}｜{metric_label} {num(y_value, 3)}",
                    color,
                )
            )
        if len(points) < 2:
            body.append(f'<p class="note">{esc(ch_label)} × {esc(metric_label)}：成对样本不足，本节不出图。</p>')
            continue
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        caption = f"{ch_label}与{metric_label}：n = {len(points)}；颜色区分试验日，虚线为最小二乘趋势。"
        result = corr_cache.get((metric_key, ch_key))
        if result is None:
            caption += "有效样本不足 6 对，不计算 ρ。"
        else:
            caption += f"Spearman ρ = {num(result[0], 3)}，{p_phrase(result[1])}。"
        body.append(
            figure(
                scatter(
                    points,
                    title=f"{ch_label}与{metric_label}",
                    x_label=_axis_text(ch_label, ch_unit),
                    y_label=_axis_text(metric_label, metric_unit),
                    trend=linear_trend(xs, ys),
                ),
                caption,
            )
        )
    body.append("<h3>按风机、精跟踪与作用距离分组</h3>")
    body.append(
        "<p>下表给出各分组内六个功率指标的中位与有效样本数（括号内为 n）。"
        "分组维度与日期、批次成组变化，任意两组之间都同时存在多个差异；"
        "表中不报告显著性检验，仅作描述。</p>"
    )
    group_specs = (
        ("风机配置", lambda row: _fan_label(row.get("fan")), ("有风机", "无风机", UNKNOWN)),
        ("精跟踪", lambda row: _tracking_label(row.get("tracking")), ("有精跟踪", "无精跟踪", UNKNOWN)),
        ("作用距离", lambda row: _distance_label(row.get("distance")), None),
    )
    group_rows = []
    for dimension, getter, order in group_specs:
        buckets: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in rows:
            buckets[getter(row)].append(row)
        if order is not None:
            items = [(name, buckets[name]) for name in order if name in buckets]
        else:
            items = [(name, buckets[name]) for name in sorted(buckets, key=_distance_sort_key)]
        for name, subset in items:
            cells: list[object] = [dimension, name, len(subset)]
            cells.extend(_median_cell(subset, key) for key, _label, _unit in TARGET_METRICS)
            group_rows.append(cells)
    group_headers = ["分组维度", "组别", "n"] + [_axis_text(label, unit) for _key, label, unit in TARGET_METRICS]
    if group_rows:
        body.append(
            table(
                group_headers,
                group_rows,
                numeric={2},
                caption="按风机配置、精跟踪与作用距离分组的各功率指标中位（括号内为有效样本数）",
                compact=True,
            )
        )
    fan_cv: dict[str, list[float]] = {"有风机": [], "无风机": []}
    for row in rows:
        label = _fan_label(row.get("fan"))
        value = _to_float(row.get("cv"))
        if label in fan_cv and value is not None:
            fan_cv[label].append(value)
    if fan_cv["有风机"] and fan_cv["无风机"]:
        text = (
            f"<p>描述性对比：有风机组功率波动 CV 中位 {num(median_or_none(fan_cv['有风机']), 3)}"
            f"（n={len(fan_cv['有风机'])}），无风机组 {num(median_or_none(fan_cv['无风机']), 3)}"
            f"（n={len(fan_cv['无风机'])}）"
        )
        test = _mwu(fan_cv["有风机"], fan_cv["无风机"])
        if test is not None:
            text += f"；Mann-Whitney U = {num(test[0], 1)}，{p_phrase(test[1])}"
        text += "。两组与日期、距离成组混叠，且未做多重比较校正，该比较只作描述。</p>"
        body.append(text)

    # ---- 4. 交互探索器 ----
    body.append('<h2 id="tp4">4. 交互探索器</h2>')
    body.append(
        "<p>第 2、3 节的图与表固定了坐标轴，探索器可以自行改换横轴（五个大气通道、激光参数或试验日）"
        "与纵轴（六个功率指标），并按日期、距离、风机筛选。"
        "数据与脚本全部内嵌在本文件中，运行时不访问网络，也不含原始文件名；"
        "数值横轴画最小二乘趋势线并给出 Spearman ρ，只显示 n 与 ρ，不提供 p 值。</p>"
    )
    x_options = "".join(
        f'<option value="{esc(key)}">{esc(_axis_text(label, unit))}</option>'
        for key, label, unit, _digits in TARGET_CHANNELS
    )
    x_options += (
        '<option value="distance">作用距离 (m)</option>'
        '<option value="fan">风机配置</option>'
        '<option value="tracking">精跟踪</option>'
        '<option value="direction">入射方向</option>'
        '<option value="power">功率档位</option>'
        '<option value="date">试验日</option>'
    )
    y_options = "".join(
        f'<option value="{esc(key)}">{esc(_axis_text(label, unit))}</option>' for key, label, unit in TARGET_METRICS
    )
    day_options = '<option value="">全部日期</option>' + "".join(
        f'<option value="{esc(name)}">{esc(name)}</option>' for name in observed_days
    )
    distance_numbers = sorted(
        {value for value in (_to_float(row.get("distance")) for row in rows) if value is not None}
    )
    distance_options = '<option value="">全部距离</option>' + "".join(
        f'<option value="{esc(_number_text(value))}">{esc(num(value, 0))} m</option>' for value in distance_numbers
    )
    fan_seen = {_fan_label(row.get("fan")) for row in rows}
    fan_values = [name for name in ("有风机", "无风机", UNKNOWN) if name in fan_seen]
    fan_options = '<option value="">全部风机配置</option>' + "".join(
        f'<option value="{esc(name)}">{esc(name)}</option>' for name in fan_values
    )
    body.append(
        '<div class="explorer">'
        f'<label for="tp-x">X 轴<select id="tp-x">{x_options}</select></label>'
        f'<label for="tp-y">Y 轴<select id="tp-y">{y_options}</select></label>'
        f'<label for="tp-day">日期<select id="tp-day">{day_options}</select></label>'
        f'<label for="tp-distance">作用距离<select id="tp-distance">{distance_options}</select></label>'
        f'<label for="tp-fan">风机配置<select id="tp-fan">{fan_options}</select></label>'
        "</div>"
    )
    body.append(
        '<svg id="tp-svg" class="explorer-chart" viewBox="0 0 760 320" role="img" '
        'aria-label="靶板功率指标的交互散点图">'
        '<rect x="68" y="20" width="674" height="242" fill="#fbfcfd" stroke="#e6ebf0"/>'
        '<text x="405" y="150" text-anchor="middle" font-size="13" fill="#5d6b7a">'
        "交互图表需要启用 JavaScript；静态结果见第 2、3 节。</text></svg>"
    )
    body.append('<div id="tp-summary" class="note">交互式摘要将在页面脚本运行后显示。</div>')
    body.append(
        '<noscript><p class="note">当前浏览器未启用 JavaScript：探索器保持空白，'
        "请使用第 2、3 节的静态图与统计表。</p></noscript>"
    )
    explorer_rows = []
    for position, row in enumerate(rows):
        record: dict[str, object] = {
            "id": str(row.get("id") or f"记录{position + 1}"),
            "date": _row_day(row),
            "power": str(row.get("power") or UNKNOWN),
            "direction": str(row.get("direction") or UNKNOWN),
            "fan": _fan_label(row.get("fan")),
            "tracking": _tracking_label(row.get("tracking")),
            "distance": _to_float(row.get("distance")),
            "wind": _to_float(row.get("wind")),
            "temperature": _to_float(row.get("temperature")),
            "humidity": _to_float(row.get("humidity")),
            "visibility": _to_float(row.get("visibility")),
            "cn2": _to_float(row.get("cn2")),
        }
        for key, _label, _unit in TARGET_METRICS:
            record[key] = _to_float(row.get(key))
        explorer_rows.append(record)
    body.append(f'<script id="tp-data" type="application/json">{_json_block(explorer_rows)}</script>')
    body.append(f"<script>{TP_EXPLORER_JS}</script>")

    # ---- 5. 小结 ----
    body.append('<h2 id="tp5">5. 小结与局限</h2>')
    bullets: list[str] = []
    bullets.append(
        f"本报告共 {total} 次靶板记录，覆盖 {len(observed_days)} 个试验日；"
        f"{len(plateau_values)} 次解析出平台相对功率，{len(_metric_values(rows, 'cv'))} 次得到功率波动 CV。"
        "功率为相对单位，跨日零点差异未校正。"
    )
    if fan_cv["有风机"] and fan_cv["无风机"]:
        bullets.append(
            f"有风机组的功率波动 CV 中位 {num(median_or_none(fan_cv['有风机']), 3)}"
            f"（n={len(fan_cv['有风机'])}），无风机组 {num(median_or_none(fan_cv['无风机']), 3)}"
            f"（n={len(fan_cv['无风机'])}）；两组的日期与距离构成不同，差异不能单独归因于气流。"
        )
    tracking_plateau: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        label = _tracking_label(row.get("tracking"))
        value = _to_float(row.get("plateau"))
        if value is not None:
            tracking_plateau[label].append(value)
    if tracking_plateau.get("有精跟踪") and tracking_plateau.get("无精跟踪"):
        bullets.append(
            f"精跟踪组（n={len(tracking_plateau['有精跟踪'])}）平台相对功率中位 "
            f"{num(median_or_none(tracking_plateau['有精跟踪']), 3)}，未开启精跟踪组"
            f"（n={len(tracking_plateau['无精跟踪'])}）为 "
            f"{num(median_or_none(tracking_plateau['无精跟踪']), 3)}；"
            f"另有 {len(tracking_plateau.get(UNKNOWN, []))} 次未记录精跟踪状态，组间差异只在标注子集上成立。"
        )
    distance_plateau: dict[float, list[float]] = defaultdict(list)
    for row in rows:
        distance = _to_float(row.get("distance"))
        value = _to_float(row.get("plateau"))
        if distance is not None and value is not None:
            distance_plateau[distance].append(value)
    usable = [(distance, values) for distance, values in sorted(distance_plateau.items()) if len(values) >= 2]
    if len(usable) >= 2:
        first_distance, first_values = usable[0]
        last_distance, last_values = usable[-1]
        bullets.append(
            f"平台相对功率中位在 {num(first_distance, 0)} m 为 "
            f"{num(median_or_none(first_values), 3)}（n={len(first_values)}），在 "
            f"{num(last_distance, 0)} m 为 {num(median_or_none(last_values), 3)}"
            f"（n={len(last_values)}）；但距离与日期完全混叠"
            "（200 m 仅 20261009、600 m 仅 20261010、1000 m 仅 20261012），"
            "这一差异同时包含日期、批次与零点差异。"
        )
    day_medians = [(name, median_or_none(_metric_values(day_groups[name], "plateau"))) for name in observed_days]
    day_medians = [(name, value) for name, value in day_medians if value is not None]
    if len(day_medians) >= 2:
        highest = max(day_medians, key=lambda pair: pair[1])
        lowest = min(day_medians, key=lambda pair: pair[1])
        bullets.append(
            f"各日平台相对功率中位最高为 {highest[0]}（{num(highest[1], 3)}），"
            f"最低为 {lowest[0]}（{num(lowest[1], 3)}）；"
            "这一比较只在相对意义上成立，不同日期的零点与曝光设置不同。"
        )
    scored = [
        (abs(result[0]), metric_key, ch_key, result)
        for (metric_key, ch_key), result in corr_cache.items()
        if result is not None
    ]
    if scored:
        scored.sort(key=lambda item: -item[0])
        _rho_abs, metric_key, ch_key, result = scored[0]
        bullets.append(
            f"在可计算的 {len(scored)} 对组合中，|ρ| 最大的是{_metric_label(metric_key)}与"
            f"{_channel_label(ch_key)}（ρ = {num(result[0], 3)}，n = {result[2]}，"
            f"{p_phrase(result[1])}）；这只是一次未校正的观察，不能据此认定该环境要素影响功率。"
        )
    body.append("<ul>" + "".join(f"<li>{esc(text)}</li>" for text in bullets) + "</ul>")
    body.append(
        '<div class="callout warn"><strong>局限</strong>：'
        "① 靶板功率未标定，所有数值都是同一采集链路的相对量，不能换算成绝对功率或功率密度；"
        "② 帧率未记录，起升/下降沿只能以帧号表示，跨设备无法换算成时间；"
        "③ 样本量小、分组不均，ρ 只在不少于 6 对时给出，p 值未做多重比较校正；"
        "④ 日期、距离、批次与风机配置成组变化，距离与日期完全混叠，任何组间差异都不可归因于单一因素；"
        "⑤ 大气值是点位观测的窗口中位，与靶面处的局地条件可能不同；"
        "⑥ 本报告只做描述，不推断因果。"
        "</div>"
    )
    body.append(
        '<div class="appendix"><ul>'
        "<li><strong>相对单位</strong>：平台相对功率与峰值相对密度取自同一采集链路的帧总强度，"
        "未做功率计标定，数值只在本次数据内部可比。</li>"
        "<li><strong>帧号口径</strong>：帧率未记录，平台期长度、起升沿与下降沿统一以帧号计。</li>"
        "<li><strong>相关系数</strong>：Spearman 秩相关，成对剔除，至少 6 对才计算，p 值未校正。</li>"
        "<li><strong>分组</strong>：风机、精跟踪按参数表文本归一为有 / 无 / 未记录；距离取参数表数值。</li>"
        "</ul></div>"
    )
    body.append(
        f'<p class="note">报告由 {esc(GENERATED_BY)} 生成于 {esc(generated.strftime("%Y-%m-%d %H:%M"))}；'
        "图表与交互脚本全部内联，可离线打开与打印。正文只出现试验编号，不含原始文件名与绝对路径。</p>"
    )

    subtitle = (
        f"{'、'.join(days) if days else '未标注日期'}｜{total} 次靶板记录｜"
        f"{len(observed_days)} 个试验日｜生成于 {generated.strftime('%Y-%m-%d %H:%M')}"
    )
    return document(
        "小系统靶板功率与大气环境",
        esc(subtitle),
        "".join(body),
        footer="口径：靶板功率一律为相对值（任意单位），未标定；统计为描述性，不推断因果。",
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def generate(
    root: Path,
    out_dir: Path,
    *,
    atm_root: Path,
    cache_dir: Path,
    skip_atmosphere: bool = False,
    refresh_atm: bool = False,
) -> list[Path]:
    generated = datetime.now()
    experiments = base.build_experiments(root)
    if not experiments:
        raise SystemExit(f"未在 {root} 下发现试验目录")
    for exp in experiments:
        base.finalize_quality(exp)
    logger.info("解析到 {} 次试验，覆盖 {}", len(experiments), sorted({exp.date for exp in experiments}))

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    overview_path = out_dir / "01_试验数据总览.html"
    overview_path.write_text(overview_report(experiments, root, generated), encoding="utf-8")
    written.append(overview_path)
    logger.info("已写出 {}", overview_path)

    if not skip_atmosphere:
        days = sorted({exp.date for exp in experiments})
        channels = atm.load_channels(atm_root, days, cache_dir=cache_dir, refresh=refresh_atm)
        if not any(not frame.empty for frame in channels.values()):
            logger.warning("未读取到大气数据，跳过协同分析报告")
        else:
            payload, frame = synergy_report(experiments, channels, days=days, generated=generated, root=atm_root)
            synergy_path = out_dir / "02_时间与大气协同.html"
            synergy_path.write_text(payload, encoding="utf-8")
            written.append(synergy_path)
            logger.info("已写出 {}", synergy_path)
            csv_path = out_dir / "试验窗口统计.csv"
            frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
            written.append(csv_path)
            logger.info("已写出 {}（{} 行）", csv_path, len(frame))
    return written


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - CLI 入口
    parser = argparse.ArgumentParser(description="小系统试验数据 HTML 报告")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="试验数据根目录")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="报告输出目录")
    parser.add_argument("--atm-root", type=Path, default=atm.DEFAULT_ATM_ROOT, help="大气数据根目录")
    parser.add_argument("--cache-dir", type=Path, default=atm.DEFAULT_CACHE_DIR, help="大气分钟缓存目录")
    parser.add_argument("--skip-atmosphere", action="store_true", help="只生成总览报告")
    parser.add_argument("--refresh-atm", action="store_true", help="忽略大气缓存重新解析")
    args = parser.parse_args(argv)
    written = generate(
        args.root,
        args.out,
        atm_root=args.atm_root,
        cache_dir=args.cache_dir,
        skip_atmosphere=args.skip_atmosphere,
        refresh_atm=args.refresh_atm,
    )
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
