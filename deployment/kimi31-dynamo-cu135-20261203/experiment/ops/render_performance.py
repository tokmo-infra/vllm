# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Render the two-table report from one immutable benchmark capture."""

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

capture = Path(sys.argv[1]).resolve()
report = json.loads((capture / "analysis-1p1d.json").read_text())
config = json.loads((capture / "benchmark-config.json").read_text())
receipt = json.loads((capture / "launch-receipt.json").read_text())
scheduler = config["pipeline"]["scheduler"]["settings"]
target, active = scheduler["max_concurrency"], scheduler["max_active_sessions"]
window = report.get("window")
sample = report["report_type"] in ("temporary_sample", "user_selected_sample")
state = {
    "running": "进行中",
    "completed": "已完成",
    "failed": "失败",
    "cancelled": "按用户要求取消",
}[report["status"]]


def number(value, digits=3):
    return "—" if value is None else f"{value:,.{digits}f}"


def percent(value):
    return "—" if value is None else f"{value * 100:.3f}%"


def wall(value):
    return datetime.fromtimestamp(value / 1e9, ZoneInfo("Asia/Shanghai")).strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def hbm(role):
    item = report.get("hbm", {}).get(role, {})
    pool, current = item.get("pool_gib_per_rank"), item.get("current")
    used = pool * current if pool is not None and current is not None else None
    return (
        f"当前 {percent(current)}（{number(used)} / {number(pool)} GiB/卡）；"
        f"同窗均值 {percent(item.get('mean'))}，峰值 {percent(item.get('peak'))}"
    )


label = (
    "临时抽样，非最终成绩"
    if sample
    else ("正式合格窗口预览，尚无最终成绩" if state == "进行中" else "正式统计")
)
progress = (
    f"轮次 {report['terminal_turns']:,}/{report['reference_turns']:,}，"
    f"进度 {report['progress_percent']:.3f}%"
)
lines = [
    f"**{state} · {label}**。Kimi K3.1 Pro，P92+D93，1P1D，",
    f"C{target}/A{active}，P8+D8=16 ranks。Run `{receipt['run_id']}`。",
    "",
]
if window:
    concurrency = report.get("actual_concurrency", {})
    lines += [
        f"窗口 {wall(window['start_wall_ns'])}—{wall(window['end_wall_ns'])}，",
        f"Asia/Shanghai；{window['minutes']:g} 个完整分钟，",
        f"成功 {report['successes']:,} 条。{progress}。",
        f"原生轨迹平均并发 {number(concurrency.get('time_weighted_mean'))}，",
        f"C{target} 占时 {number(concurrency.get('time_at_target_percent'))}%。",
        "",
    ]
else:
    reason = report.get("reason") or report.get("formal_boundary", {}).get("reason")
    lines += [f"{progress}；尚无完整合格分钟，尚无最终成绩。原因：{reason}。", ""]
column = "抽样结果" if sample else ("预览结果" if state == "进行中" else "最终结果")
revenue = report.get("revenue_discounted")
rows = [
    ("输入 TPM", number(report.get("input_tpm"), 1)),
    ("输出 TPM", number(report.get("output_tpm"), 1)),
    ("平均输入长度", number(report.get("average_input")) + " token/请求"),
    ("平均输出长度", number(report.get("average_output")) + " token/请求"),
    ("**合计 maxtpm**", "—" if sample else number(report.get("total_tpm"), 1)),
    ("TPS / rank（P+D）", number(report.get("tps_per_rank")) + " tok/s/rank"),
    (
        "总 KV 缓存命中率（GPU + CPU L2 + SSD L3）",
        percent(report.get("kv_cache_total_ratio")),
    ),
]
rows.append(
    (
        "已确认 P 侧 KV 复用率（GPU + L2 + L3，去重）",
        percent(report.get("prefill_usage_cache_ratio")),
    )
)
reuse = report.get("prefill_cache_reuse")
if reuse:
    rows.append(("P 侧服务端 KV 复用率（同窗计数）", percent(reuse.get("ratio"))))
rows += [
    ("P HBM KV 占用", hbm("P92")),
    ("D HBM KV 占用", hbm("D93")),
    (
        "原价估算收入",
        number(revenue / 0.2 if revenue is not None else None) + " 元/分钟",
    ),
    ("收入×0.2", number(revenue) + " 元/分钟"),
]
lines += [f"| 指标 | {column} |", "| --- | ---: |"]
lines += [f"| {key} | {value} |" for key, value in rows]
lines += [""]
if sample:
    lines += [f"抽样合计 TPM {number(report.get('total_tpm'), 1)}，非正式 maxtpm。", ""]
latencies = report.get("latencies", {})
decode = latencies.get("decode_throughput", {})
skewed = bool(decode.get("p50") and decode.get("mean", 0) > decode["p50"] * 10)
lines += ["| 指标 | Mean | P50 | P90 | P99 |", "| --- | ---: | ---: | ---: | ---: |"]
for name, title in (
    ("ttft", "TTFT / 秒"),
    ("tpot", "TPOT / 毫秒"),
    ("decode_throughput", "Decode / tok/s"),
):
    values = [
        number(latencies.get(name, {}).get(k)) for k in ("mean", "p50", "p90", "p99")
    ]
    if name == "decode_throughput" and skewed:
        values[0] += "*"
    lines.append("| " + " | ".join([title, *values]) + " |")
counts = report.get("full_status_counts", {})
monitor = report.get("monitoring", {})
preemptions, waiting = (
    monitor.get("preemptions", {}),
    monitor.get("waiting_requests", {}),
)
tokenizer = report.get("tokenizer_full_run") or {}
errors = json.dumps(report.get("full_error_counts", {}), ensure_ascii=False)
missing = json.dumps(report.get("usage_missing", {}), ensure_ascii=False)
output = report.get("output_tpm")
lines += [
    "",
    f"全程成功 {counts.get('succeeded', 0):,}、失败 {counts.get('failed', 0):,}、",
    f"取消 {counts.get('cancelled', 0):,}；错误分类 {errors}。",
    f"本窗失败 {number(report.get('window_failures'), 0)}；usage 缺失计数 {missing}。",
    "",
    f"本窗 P/D 抢占 {number(preemptions.get('P92'), 0)}/",
    f"{number(preemptions.get('D93'), 0)}；平均 waiting 请求数：",
    f"P92 {number(waiting.get('P92'))}、D93 {number(waiting.get('D93'))}。",
    "",
    f"全轮 Tokenizer 复用率 {percent(tokenizer.get('ratio'))}；",
    "覆盖范围以分析 JSON 的计数来源为准，与 KV 命中率不同。",
    "总 KV 精确值须核验同窗成功请求跨层去重；P→D 新生成 KV 的传输不算历史命中。",
    "无法核验时保留 —；服务端同窗计数不能当作逐请求精确并集。",
    "",
    f"Decode 有效样本 {decode.get('samples', 0):,}，",
    f"聚合输出 {number(output / 60 if output is not None else None)} tok/s。",
    "Mean 标 * 时表示极短流式间隔抬高算术均值，不代表集群吞吐。" if skewed else "",
    "HBM 约每 5 秒采样；缺物理 KV 池容量证据时 GiB 保留 —，不拿 GPU 总显存代替。",
    "TPS/rank 同时计入输入和输出，分母为实际 P8+D8=16 GPU。",
    "收入沿用实验价假设；YAML 已折扣一次，原价为同窗收入÷0.2。",
    "这不是当前官方报价或实际到账收入；缓存 usage 无法核验时收入保留 —。",
    "",
]
if window:
    for role, item in report.get("hbm", {}).items():
        stamp = item.get("current_wall_ns")
        lines.append(
            f"{role} HBM 当前采样 {wall(stamp) if stamp else '—'}；"
            f"同窗覆盖 {number(item.get('covered_seconds'), 1)} / "
            f"{window['minutes'] * 60:g} 秒。"
        )
    lines.append("")
for label, name in (
    ("同窗分析", "analysis-1p1d.json"),
    ("启动回执", "launch-receipt.json"),
    ("请求数值", "turns.bin"),
    ("并发轨迹", "in-flight.bin"),
    ("监控", "server-metrics.jsonl.gz"),
):
    lines.append(f"[{label}]({capture / name})")
text = "\n".join(lines) + "\n"
(capture / "performance.md").write_text(text)
(capture / "performance.sha256").write_text(
    hashlib.sha256(text.encode()).hexdigest() + "\n"
)
print(text)
