# Agent 决策评估脚本：验证「模型选工具选得对不对」
#
# 解决什么问题？
#   Agent 模式下工具选择权交给了模型——检索、计算、看文档清单都是它自主
#   决策的。但「决策对不对」之前只能靠人肉在界面上试。本脚本用人工标注的
#   金标集（tests/agent_eval_set.jsonl）量化两个问题：
#     1. 该调工具的问题，模型调对工具了吗？（决策正确率）
#     2. 不该调工具的问题（闲聊/写代码），它有没有多手调工具？（过度调用率）
#   注意：本脚本评估的是「决策」而非「答案质量」——答案好不好由人判断，
#   工具路由对不对可以机器判定，这正是 Agent 评估与普通问答评估的差异。
#
# 每次改了工具 description、换模型、调 temperature 之后重跑一遍：
#   决策正确率不回退 = 改动安全；回退了 = 改动伤了路由能力。
#
# 用法：
#   .venv/bin/python scripts/eval_agent.py            # 全量
#   .venv/bin/python scripts/eval_agent.py --limit 5  # 快速抽样（省 token）
#   （需在根目录 config 里配好 LLM_API_KEY；知识库需已入库）

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

# 让脚本能 import 项目里的 app 包（脚本不在项目根目录，手动加搜索路径）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.base.embeddings import get_embed_fn  # noqa: E402
from app.knowledge.store import collection  # noqa: E402
from app.application.chain import run_agent  # noqa: E402

EVAL_SET_PATH = PROJECT_ROOT / "tests" / "agent_eval_set.jsonl"


def load_eval_set() -> list[dict]:
    """读金标集：每行一个 JSON，包含 question / expect_tool / category。"""
    items = []
    for line in EVAL_SET_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            items.append(json.loads(line))
    return items


def judge(expect_tool: str | None, actual_tools: list[str]) -> bool:
    """判定一条用例的决策是否正确。

    期望调工具：实际调用序列里必须出现该工具（多调不算错——比如先看文档
    清单再检索也是合理的策略，只要关键决策做对了）。
    期望不调工具：实际调用序列必须为空（多手调用 = 过度调用，浪费 token
    且闲聊场景检索回来的垃圾片段反而污染回答）。
    """
    if expect_tool is None:
        return not actual_tools
    return expect_tool in actual_tools


def main():
    parser = argparse.ArgumentParser(description="Agent 决策评估：模型选工具对不对")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（0=全量），抽样省 token")
    args = parser.parse_args()

    items = load_eval_set()
    if args.limit > 0:
        items = items[: args.limit]
    if collection.count() == 0:
        print("知识库是空的！先运行 main.py 或点界面「同步知识库」入库，再跑本脚本。")
        return

    embed_fn = get_embed_fn()

    total = len(items)
    correct = 0
    confusion = Counter()   # (期望工具, 实际首工具) -> 次数，定位「总是错成同一个」的系统性偏误
    over_calls = 0          # 过度调用条数：期望不调、实际调了
    started = time.time()

    print("=" * 70)
    print(f"Agent 决策评估：共 {total} 条用例（每条是一次真实 Agent 循环，需要 API Key）")
    print("=" * 70)

    for i, it in enumerate(items, 1):
        expect = it["expect_tool"]
        actual: list[str] = []  # 传给 run_agent 收集模型实际发起的工具名
        try:
            result, hits = run_agent(it["question"], it.get("history"), embed_fn, tool_calls_out=actual)
            # answer 是文本或流生成器：评估只关心决策，流式结果不消费文本
            # （但生成器不消费就不会发起请求——若为流式说明到了轮次上限，直接关闭）
            if not isinstance(result, str):
                result.close()
        except Exception as e:
            print(f"[{i:>2}/{total}] [异常] {type(e).__name__}: {e}  {it['question']}")
            continue

        ok = judge(expect, actual)
        correct += 1 if ok else 0
        if expect is None and actual:
            over_calls += 1
        confusion[(expect, actual[0] if actual else None)] += 1

        expect_show = expect or "（直答）"
        actual_show = "→".join(actual) if actual else "直答"
        tag = "✅" if ok else "❌"
        print(f"[{i:>2}/{total}] {tag} 期望={expect_show:<16} 实际={actual_show:<30} {it['question']}")

    elapsed = time.time() - started
    print()
    print("-" * 70)
    print(f"决策正确率：{correct}/{total} = {correct / total:.1%}   耗时 {elapsed:.0f}s")
    print(f"过度调用（应直答却调了工具）：{over_calls} 条")
    print("混淆统计（期望, 实际首工具 -> 次数，只列出错项）：")
    for (expect, actual), n in sorted(confusion.items(), key=lambda kv: -kv[1]):
        if expect != actual and not (expect is None and actual is None):
            print(f"  期望 {expect} → 实际 {actual}: {n} 次")


if __name__ == "__main__":
    main()
