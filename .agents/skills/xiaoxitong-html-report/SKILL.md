---
name: xiaoxitong-html-report
description: "生成或修改小系统外场试验的自包含 HTML 报告：一键产出 01 总览 / 02 时间与大气协同 / 03 参数与击穿关联 / 04 靶板功率与大气关联，以及新增报告章节、图表、交互探索器。Use when asked to 生成小系统试验报告, 改/加 HTML 报告, 靶亮度/靶板功率/参数关联分析, or regenerate data/小系统/试验报告/html."
---

# 小系统试验 HTML 报告

`data/小系统` 外场试验数据的报告生成与维护。所有报告都是单文件自包含 HTML：内联 CSS/SVG/JS，不依赖 CDN 或 matplotlib，可离线打开与打印。

## 一键生成

```bash
# 四份 HTML + 三份 CSV（运行说明与异常清单另计），默认读 data/小系统、写 试验报告/html
uv run python -m data_mining.xiaoxitong.run_all

# 缓存失效时强制重算
uv run python -m data_mining.xiaoxitong.run_all --refresh-atm
uv run python -m data_mining.xiaoxitong.run_all --refresh-brightness
uv run python -m data_mining.xiaoxitong.run_all --refresh-power

# 严格模式：任一数据异常即返回 1
uv run python -m data_mining.xiaoxitong.run_all --strict

# 非默认数据位置：显式指定根目录与输出目录
uv run python -m data_mining.xiaoxitong.run_all --root <试验数据根> --atm-root <大气数据根> --out <输出目录>
```

产物在 `data/小系统/试验报告/html/`：

| 文件 | 生成函数 | 内容 |
|---|---|---|
| `01_试验数据总览.html` | `html.overview_report` | 批次、文件类型、距离/功率/材料、击穿分布、趋势与相关性 |
| `02_时间与大气协同.html` | `html.synergy_report` | 时间结构、大气背景、窗口对比、滞后剖面 |
| `03_参数与击穿关联.html` | `html.parameter_report` | 逐参数散点 + 交互探索器（`px-*`）+ 亮度时长对照 |
| `04_靶板功率与大气关联.html` | `html.target_power_report` | 靶板相对功率指标 × 大气/激光分组 + 交互探索器（`tp-*`） |
| `试验窗口统计.csv` / `靶亮度时序统计.csv` / `靶板功率统计.csv` | `atm` / `brightness` / `target_power` | 逐次试验的窗口、亮度、功率指标 |

模块地图：

| 模块 | 职责 |
|---|---|
| `report.py` | 解析试验目录为 `Experiment`、质量补全、`sanitize_power` |
| `atm.py` | 大气分钟聚合、`window_stats`、背景与滞后剖面（parquet 缓存） |
| `brightness.py` | `frame_*.jpg` → 靶面亮度曲线、亮度递增时长、光强分布弱推断 |
| `target_power.py` | 靶板仪 `.dat`（2048×N 帧剖面）→ 相对功率、峰值密度、CV、半径、抖动、升降沿 |
| `html.py` | 四份报告的 HTML/SVG/JS 构建器与共享绘图工具 |
| `run_all.py` | 一键入口、错误隔离、异常清单与运行说明 |

## 不可违反的口径

1. **自包含**：CSS/SVG/JS 全部内联；禁止 CDN、外部字体、`http(s)` 资源、matplotlib 输出。
2. **功率脱敏**：正文、SVG 标注、CSV、内嵌 JSON 只出现档位代号（标准功率 / 低功率），不得出现原始瓦数（`500W`、`5000W`、`W/cm2` 等）。靶板功率只有相对值（任意单位），不得暗示已标定。
3. **不泄露路径**：不打印绝对路径或原始文件名；只出现试验编号（`YYYYMMDD-NN`）。
4. **中文正文，描述性统计**：n≥6 才给 Spearman ρ；不做多重比较校正；不推断因果；p 值不得写成 `p = <...`（统一用 `p_phrase`）。
5. **原始数据只读**：`data/` 是符号链接（→ `E:\Data\data-mining`），不复制、不改动。派生缓存分两处：大气分钟缓存走 `--cache-dir`（默认 `data/小系统/试验报告/.cache/atm`），亮度与靶板功率缓存写在输出目录下 `<out>/.cache/{brightness,target_power}`（默认即 `试验报告/html/.cache/…`）。
6. **不改既有报告结构**：新增内容用新报告编号与新控件前缀（如 `tp-`），不要复用 `px-`；`category_scatter` 等共享函数的默认输出必须保持不变。

## 新增一份报告

1. 在 `html.py` 增加 `xxx_report(...) -> str`，复用 `esc` / `num` / `table` / `figure` / `scatter` / `category_scatter` / `_spearman` / `p_phrase` 与统一页头页脚。
2. 输入优先用「已归一化的行 dict」（如 `target_power_report(rows, days=..., generated=...)`），把跨模块合并留在 `run_all.py`，便于合成数据测试。
3. 交互探索器：独立控件 id 前缀、`<script id="xxx-data" type="application/json">`（用 `_json_block` 转义 `<`）、`<svg id="xxx-svg">`、摘要 `<div id="xxx-summary">`、`<noscript>` 兜底；JS 用 ES5，只报 n 与 ρ，不报 p。
4. 在 `run_all.py` 接线：`try/except` 记录到 `数据异常清单.csv`、产物加入 `written`、必要时新增 `--refresh-*`。
5. 更新 `docs/小系统试验数据报告.md`（产物、运行、口径）与 `README.md` 模块表。
6. 补合成数据测试到 `tests/test_xiaoxitong_html.py`；不读 `data/`。

## 验证清单

```bash
uv run pytest tests/test_xiaoxitong_html.py tests/test_xiaoxitong_run_all.py \
  tests/test_xiaoxitong_brightness.py tests/test_xiaoxitong_target_power.py -q
uv run ruff check src/data_mining/xiaoxitong/ tests/test_xiaoxitong_*.py
uv run ruff format --check src/data_mining/xiaoxitong/ tests/test_xiaoxitong_*.py
uv run python -m data_mining.xiaoxitong.run_all
```

生成后逐项检查：

- 控件 id 齐全（`px-x/px-day/px-distance/px-numeric-only/px-svg/px-data`；`tp-x/tp-y/tp-day/tp-distance/tp-fan/tp-svg/tp-data`）；
- `json.loads` 能解析内嵌数据，行数与试验数一致，键集合固定；
- `500W` / `5000W` / `W/cm2` / `p = <` / `D:\` / `E:\` 计数为 0；
- `运行说明.txt` 列出全部产物，`数据异常清单.csv` 只有表头（无异常时）。

## 坑

- **Windows 控制台**：先 `$env:PYTHONIOENCODING='utf-8'`；PowerShell 会把 git/uv 的 stderr 当错误，判断结果看 `$LASTEXITCODE`，重定向用 `*> $null`。
- **scipy 偶发崩溃**：本机 `scipy.signal`/`scipy.stats` 导入偶发 access violation；重试即可，不要在报告代码里新增 scipy 顶层 import（`_spearman` 已 try/except 兜底）。
- **键名口径**：`brightness.to_row` / `target_power.to_row` 是中文 CSV 键；给 HTML 用 `to_report_row`（英文键）。
- **共享变量**：`run_all.py` 的 `days` 与 `channels` 必须在 02/03/04 之前统一计算，不要在单个报告块里重新定义。
- **pandas**：`Timestamp.to_pydatetime()` 本机抛 `SystemError`，用 `to_dt()`；`itertuples()` 不能取中文列名，用 `zip()`。
- **缓存位置不统一**：`run_all` 里大气缓存跟 `--cache-dir` 走，亮度/靶板功率缓存在 `<out>/.cache/` 下。找缓存先看这两处，别只看 `试验报告/.cache/`。
- **全仓测试**：`uv run pytest tests/` 有 5 个既有环境相关失败，与本功能无关，不要修。

## 参考

- `docs/小系统试验数据报告.md`：产物清单、运行方式、功率/大气/亮度/靶板功率的完整口径。
- `src/data_mining/xiaoxitong/html.py`：报告构建器与共享绘图函数。
