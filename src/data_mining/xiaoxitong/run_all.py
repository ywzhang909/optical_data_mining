#!/usr/bin/env python
"""小系统报告一键生成脚本（兼容数据错误）。

运行一次即可生成四份自包含 HTML 报告、窗口统计 CSV、靶亮度时序统计 CSV、靶板功率统计 CSV 和运行日志。对数据错误的处理原则：

* 单个试验目录解析失败：跳过并记录，继续其余试验；
* 采集文件名时间戳无效：忽略该时间戳，其余字段照常解析；
* 单日/单通道大气数据损坏或缓存损坏：跳过或回退原始文件，继续其余通道；
* 大气整体不可用：仍生成总览报告，并在日志中说明协同报告缺席的原因；
* 某次试验无帧序列或帧损坏：跳过该次亮度测量，其余试验照常统计；
* 某次试验无 `.dat` 或格式不符：跳过该次靶板功率测量，其余试验照常统计；
* 默认以「尽力产出」为原则返回 0；``--strict`` 下有任一异常返回 1。

Usage:
    uv run python -m data_mining.xiaoxitong.run_all
    uv run python -m data_mining.xiaoxitong.run_all --refresh-atm --strict
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

from loguru import logger

from . import atm, brightness, html, target_power
from . import report as base


def record(issues: list[tuple[str, str]], scope: str, detail: object) -> None:
    """记录一条数据异常；功率数值一律脱敏后再落盘。"""
    issues.append((scope, base.sanitize_power(str(detail))))


def write_issues(out_dir: Path, issues: list[tuple[str, str]]) -> Path:
    path = out_dir / "数据异常清单.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["范围", "问题"])
        writer.writerows(issues)
    return path


def write_summary(
    out_dir: Path,
    *,
    generated: datetime,
    root: Path,
    atm_root: Path,
    experiments: int,
    written: list[Path],
    issues: list[tuple[str, str]],
    strict: bool,
) -> Path:
    lines = [
        "小系统报告一键生成记录",
        f"生成时间：{generated:%Y-%m-%d %H:%M:%S}",
        f"试验数据根目录：{root}",
        f"大气数据根目录：{atm_root}",
        f"解析试验数：{experiments}",
        f"数据异常数：{len(issues)}",
        f"严格模式：{'是' if strict else '否'}",
        "",
        "已生成产物：",
    ]
    lines.extend(f"  - {path.name}" for path in written)
    if issues:
        lines.extend(["", "异常明细见 数据异常清单.csv；以下对象未参与或仅部分参与统计："])
        lines.extend(f"  - {scope}：{detail}" for scope, detail in issues)
    else:
        lines.extend(["", "本次运行未发现数据异常。"])
    path = out_dir / "运行说明.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def environment_values(
    experiment: object,
    channels: dict[str, object],
    pad_minutes: int = 10,
) -> dict[str, float | None]:
    """取单次试验的环境窗口中位（采集时段前后各扩 ``pad_minutes`` 分钟）。"""
    values: dict[str, float | None] = {}
    start = getattr(experiment, "capture_start", None)
    end = getattr(experiment, "capture_end", None)
    for key, frame in channels.items():
        if start is None or frame is None or getattr(frame, "empty", True):
            values[key] = None
            continue
        stop = end or start
        try:
            stats = atm.window_stats(
                frame["中位"],
                start - timedelta(minutes=pad_minutes),
                stop + timedelta(minutes=pad_minutes),
            )
        except Exception:
            values[key] = None
            continue
        values[key] = stats.get("median")
    return values


def power_rows(
    experiments: list[base.Experiment],
    results: list[target_power.TargetPowerResult],
    channels: dict[str, object],
) -> list[dict[str, object]]:
    """把靶板功率指标、试验参数与环境窗口合并成报告行。"""
    index = {result.exp_id: result for result in results}
    rows: list[dict[str, object]] = []
    for experiment in experiments:
        result = index.get(experiment.exp_id)
        if result is None:
            continue
        env = environment_values(experiment, channels)
        row: dict[str, object] = {
            "id": experiment.exp_id,
            "date": experiment.date,
            "distance": html.distance_m(experiment),
            "power": experiment.power or "未记录",
            "direction": experiment.incident_direction or "未记录",
            "fan": html.fan_group(experiment),
            "standby": experiment.standby or "未记录",
            "tracking": experiment.tracking or "未记录",
        }
        row.update(target_power.to_report_row(result))
        for key in ("wind", "temperature", "humidity", "visibility", "cn2"):
            row[key] = env.get(key)
        rows.append(row)
    return rows


def run(args: argparse.Namespace) -> int:
    generated = datetime.now()
    issues: list[tuple[str, str]] = []
    out_dir: Path = args.out
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.error("无法创建输出目录 {}：{}", out_dir, exc)
        return 1

    raw_issues: list[str] = []
    try:
        experiments = base.build_experiments(args.root, issues=raw_issues)
    except Exception as exc:
        record(issues, "试验数据根目录", f"扫描失败（{type(exc).__name__}: {exc}）")
        experiments = []
    for text in raw_issues:
        record(issues, "试验目录", text)
    if not experiments:
        record(issues, "试验数据", "未解析到任何试验")
    for exp in experiments:
        try:
            base.finalize_quality(exp)
        except Exception as exc:
            record(issues, f"试验 {exp.exp_id}", f"质量补全失败（{type(exc).__name__}: {exc}）")

    written: list[Path] = []
    if experiments:
        try:
            path = out_dir / "01_试验数据总览.html"
            path.write_text(html.overview_report(experiments, args.root, generated), encoding="utf-8")
            written.append(path)
            logger.info("已写出 {}", path)
        except Exception as exc:
            record(issues, "总览报告", f"生成失败（{type(exc).__name__}: {exc}）")

    days = sorted({exp.date for exp in experiments}) if experiments else []
    channels: dict[str, object] = {}
    if not args.skip_atmosphere and experiments:
        for channel in atm.CHANNELS:
            try:
                merged = atm.load_channels(
                    args.atm_root,
                    days,
                    channels=(channel,),
                    cache_dir=args.cache_dir,
                    refresh=args.refresh_atm,
                )[channel.key]
            except Exception as exc:
                record(issues, f"大气通道 {channel.label}", f"读取失败（{type(exc).__name__}: {exc}）")
                continue
            if not merged.empty:
                channels[channel.key] = merged
        if channels:
            try:
                payload, frame = html.synergy_report(
                    experiments, channels, days=days, generated=generated, root=args.atm_root
                )
                synergy = out_dir / "02_时间与大气协同.html"
                synergy.write_text(payload, encoding="utf-8")
                written.append(synergy)
                csv_path = out_dir / "试验窗口统计.csv"
                frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
                written.append(csv_path)
                logger.info("已写出 {}（{} 行窗口）", synergy, len(frame))
            except Exception as exc:
                record(issues, "协同报告", f"生成失败（{type(exc).__name__}: {exc}）")
        else:
            record(issues, "大气数据", "全部通道无有效数据，已跳过协同报告")

    if experiments:
        results: list[brightness.BrightnessResult] = []
        rows: list[dict[str, object]] = []
        try:
            results = brightness.build(
                experiments,
                out_dir / ".cache" / "brightness",
                refresh=args.refresh_brightness,
            )
            rows = [brightness.to_report_row(result) for result in results]
            csv_path = brightness.write_csv(results, out_dir / "靶亮度时序统计.csv")
            written.append(csv_path)
            logger.info("已写出 {}（{} 次测量）", csv_path, len(results))
        except Exception as exc:
            record(issues, "靶亮度时序", f"统计失败（{type(exc).__name__}: {exc}）")
        if len(results) < len(experiments):
            logger.warning("亮度测量覆盖 {}/{} 次试验（其余无可用帧序列）", len(results), len(experiments))
        try:
            payload = html.parameter_report(experiments, rows, days=days, generated=generated)
            parameter = out_dir / "03_参数与击穿关联.html"
            parameter.write_text(payload, encoding="utf-8")
            written.append(parameter)
            logger.info("已写出 {}", parameter)
        except Exception as exc:
            record(issues, "参数关联报告", f"生成失败（{type(exc).__name__}: {exc}）")

    if experiments:
        measured: list[target_power.TargetPowerResult] = []
        try:
            measured = target_power.build(
                experiments,
                out_dir / ".cache" / "target_power",
                refresh=args.refresh_power,
            )
            csv_path = target_power.write_csv(measured, out_dir / "靶板功率统计.csv")
            written.append(csv_path)
            logger.info("已写出 {}（{} 次测量）", csv_path, len(measured))
        except Exception as exc:
            record(issues, "靶板功率", f"统计失败（{type(exc).__name__}: {exc}）")
        if len(measured) < len(experiments):
            logger.warning("靶板功率覆盖 {}/{} 次试验（其余无 .dat 记录）", len(measured), len(experiments))
        try:
            payload = html.target_power_report(
                power_rows(experiments, measured, channels),
                days=days,
                generated=generated,
            )
            target = out_dir / "04_靶板功率与大气关联.html"
            target.write_text(payload, encoding="utf-8")
            written.append(target)
            logger.info("已写出 {}", target)
        except Exception as exc:
            record(issues, "靶板功率报告", f"生成失败（{type(exc).__name__}: {exc}）")

    write_issues(out_dir, issues)
    write_summary(
        out_dir,
        generated=generated,
        root=args.root,
        atm_root=args.atm_root,
        experiments=len(experiments),
        written=written,
        issues=issues,
        strict=args.strict,
    )
    for path in written:
        print(path)
    if not written:
        logger.error("未生成任何报告，详见 {}", out_dir / "运行说明.txt")
        return 1
    if args.strict and issues:
        logger.warning("严格模式：存在 {} 条数据异常", len(issues))
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="小系统报告一键生成（兼容数据错误）")
    parser.add_argument("--root", type=Path, default=html.DEFAULT_ROOT, help="试验数据根目录")
    parser.add_argument("--out", type=Path, default=html.DEFAULT_OUT, help="报告输出目录")
    parser.add_argument("--atm-root", type=Path, default=atm.DEFAULT_ATM_ROOT, help="大气数据根目录")
    parser.add_argument("--cache-dir", type=Path, default=atm.DEFAULT_CACHE_DIR, help="大气分钟缓存目录")
    parser.add_argument("--skip-atmosphere", action="store_true", help="跳过大气协同报告（仍生成总览与参数关联报告）")
    parser.add_argument("--refresh-atm", action="store_true", help="忽略大气缓存重新解析")
    parser.add_argument("--refresh-brightness", action="store_true", help="忽略亮度缓存重新测量帧序列")
    parser.add_argument("--refresh-power", action="store_true", help="忽略靶板功率缓存重新解析 .dat")
    parser.add_argument("--strict", action="store_true", help="有任一数据异常即返回非零状态")
    return run(parser.parse_args(argv))


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
