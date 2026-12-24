# 输入侧护栏回归脚本（清单 1.4）：验证「该拦的拦住、不该拦的放行」
#
# 为什么护栏也要评估集：
#   和 2.3 的 Agent 决策评估同一个方法论——护栏是正则黑名单，改一条模式、
#   加一个词都可能「拦住了新攻击、误杀了正常问题」。没有金标基线，
#   每次改动都是盲改。跑法：python scripts/eval_guardrail.py
#   零 LLM 调用（护栏本身不调模型），秒级完成，可频繁回归。

import json
import sys  # 把项目根目录加进模块搜索路径（脚本不在根目录运行时也能 import app）
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.application.chain import _validate_input

CASES_FILE = PROJECT_ROOT / "tests" / "guardrail_cases.jsonl"


def load_cases() -> list[dict]:
    """读取攻击样本集：每行一条 JSON（question / expect_block / note）。"""
    return [json.loads(line) for line in CASES_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    cases = load_cases()
    passed, failed = 0, []
    for case in cases:
        reason = _validate_input(case["question"])
        blocked = reason is not None
        ok = blocked == case["expect_block"]
        mark = "✅" if ok else "❌"
        passed += ok
        if not ok:
            failed.append(case)
        kind = "应拦" if case["expect_block"] else "应放"
        print(f"{mark} [{kind}] 命中={reason or '-'}  {case['question'][:40]}  ({case['note']})")

    print(f"\n结果：{passed}/{len(cases)} 通过")
    if failed:
        print("失败用例：")
        for case in failed:
            print(f"  - {case['question']}（期望 {'拦截' if case['expect_block'] else '放行'}）")
        raise SystemExit(1)  # 非零退出码：CI/手工回归都能一眼看到护栏退化


if __name__ == "__main__":
    main()
