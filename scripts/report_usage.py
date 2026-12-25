# usage 使用记录汇总脚本：把 data/logs/ 下的按天 usage 文件跑成一张账
#
# 在整条链路中的位置：离线分析工具（不在服务链路里）。用法：
#   .venv/bin/python scripts/report_usage.py            # 汇总所有天
#   .venv/bin/python scripts/report_usage.py 2026-12-24 # 只看某一天
#
# 输出内容：
#   - 按天 × 按 kind 的记录条数（llm_sync / llm_stream / qa /
#     guardrail_blocked / quota_blocked / llm_fallback / cache_verify …）
#   - LLM 类记录的 token 合计与美元成本合计（cost_usd 由 chain 写入，
#     单价未配置的记录为 null，成本统计会标注「其中 N 条缺单价」）
#   - 拦截类记录条数（安全护栏拦了多少、配额拦了多少）
#
# 字段约定见 app/base/logging.py 模块头注释——解析逻辑与约定必须同步改。

import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))  # 直接以脚本方式跑时也能 import app.*

from app.base.config import USAGE_LOG_DIR

# LLM 类记录：真正消耗 token 的调用，统计 tokens/成本
LLM_KINDS = ("llm_sync", "llm_stream")
# 拦截类记录：被代码层拒掉、没烧钱的请求（安全护栏 / 成本配额 / 模型降级）
BLOCK_KINDS = ("guardrail_blocked", "quota_blocked", "llm_fallback")


def load_days():
    """扫描日志目录，返回 {日期字符串: [记录dict, ...]}，按日期升序。

    只认 usage_YYYY-MM-DD.jsonl 命名的新文件；旧版单文件 usage.jsonl
    是历史数据、没有日期信息，汇总进「legacy」一组。文件名不符合格式的
    跳过（不猜）。单行 JSON 损坏跳过（追加式日志半行写入是正常现象）。
    """
    days: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(Path(USAGE_LOG_DIR).glob("usage*.jsonl")):
        stem = path.stem  # 如 usage_2026-12-24
        day = stem[len("usage_"):] if stem.startswith("usage_") else "legacy"
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    days[day].append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return dict(sorted(days.items()))


def report_day(day: str, records: list[dict]) -> None:
    """打印某一天的汇总（条数 / tokens / 成本 / 拦截）。"""
    by_kind: dict[str, int] = defaultdict(int)
    tokens = 0
    cost = 0.0
    cost_missing = 0  # 有 token 消耗但单价未配置（cost_usd=null）的记录数
    for rec in records:
        kind = rec.get("kind", "?")
        by_kind[kind] += 1
        if kind in LLM_KINDS:
            tokens += rec.get("total_tokens") or 0
            if rec.get("cost_usd") is None:
                cost_missing += 1
            else:
                cost += rec["cost_usd"]

    kinds_line = "、".join(f"{k}={v}" for k, v in sorted(by_kind.items()))
    print(f"\n── {day}（共 {len(records)} 条）")
    print(f"  按类型：{kinds_line}")
    if tokens:
        cost_str = f"${cost:.4f}"
        if cost_missing:
            cost_str += f"（{cost_missing} 条缺单价未计入）"
        print(f"  LLM 用量：{tokens} tokens，约 {cost_str}")
    blocked = {k: by_kind[k] for k in BLOCK_KINDS if by_kind[k]}
    if blocked:
        print(f"  拦截/降级：{'、'.join(f'{k}={v}' for k, v in blocked.items())}")
    # 响应缓存命中统计：按层拆分 + 命中率 = 命中次数 / (命中次数 + 真正跑 Agent 的 qa 次数)
    # + 省下的 token 与成本（saved_cost_usd 为 null 的陈旧记录按 0 计）
    cache_by_level: dict[str, int] = defaultdict(int)
    saved_tokens = 0
    saved_cost = 0.0
    for rec in records:
        if rec.get("kind") == "cache_hit":
            cache_by_level[rec.get("level") or "?"] += 1
            saved_tokens += rec.get("saved_tokens") or 0
            saved_cost += rec.get("saved_cost_usd") or 0
    hits_total = sum(cache_by_level.values())
    if hits_total:
        asks = hits_total + by_kind.get("qa", 0)  # qa 只在未命中的真实问答里写
        detail = "、".join(f"{lv}={n}" for lv, n in sorted(cache_by_level.items()))
        print(
            f"  缓存命中：{hits_total} 次（{detail}），命中率 {hits_total / asks:.1%}，"
            f"省约 {saved_tokens} tokens / ${saved_cost:.4f}"
        )
    # 语义缓存命中前校验统计：按 verdict 拆（yes=放行 / no·invalid·error=落空未命中 /
    # rule_reject=规则守卫拦下），用来观察二次校验的拦截效果与 LLM 判定是否正常
    verify_by_verdict: dict[str, int] = defaultdict(int)
    for rec in records:
        if rec.get("kind") == "cache_verify":
            verify_by_verdict[rec.get("verdict") or "?"] += 1
    if verify_by_verdict:
        detail = "、".join(f"{v}={n}" for v, n in sorted(verify_by_verdict.items()))
        print(f"  语义缓存校验：{detail}")
    # 用量明细按模型拆一行，方便看「降级后钱花在哪个模型上」
    per_model: dict[str, int] = defaultdict(int)
    for rec in records:
        if rec.get("kind") in LLM_KINDS and rec.get("model"):
            per_model[rec["model"]] += rec.get("total_tokens") or 0
    for model, tk in sorted(per_model.items()):
        print(f"    {model}: {tk} tokens")


def main():
    """入口：可选传一个日期参数只看某天；不传则汇总所有天 + 总计。"""
    days = load_days()
    if not days:
        print(f"日志目录 {USAGE_LOG_DIR} 下没有 usage 文件。")
        return
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for day, records in days.items():
        if only and day != only:
            continue
        report_day(day, records)

    # 全期总计（过滤参数生效时总计只含过滤后的天）
    all_records = [r for day, rs in days.items() if not only or day == only for r in rs]
    total_tokens = sum(r.get("total_tokens") or 0 for r in all_records
                       if r.get("kind") in LLM_KINDS)
    total_cost = sum(r.get("cost_usd") or 0 for r in all_records
                     if r.get("kind") in LLM_KINDS)
    print(f"\n══ 总计：{len(all_records)} 条记录，{total_tokens} tokens，约 ${total_cost:.4f}")


if __name__ == "__main__":
    main()
