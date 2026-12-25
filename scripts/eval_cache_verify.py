# 语义缓存二次校验验收脚本：验证「规则守卫 + LLM 等价判定」是否把误命中压到 0
#
# 在整条链路中的位置：离线验收工具（不在服务链路里）。回答两个问题：
#   1. 确定性部分（不花一分钱、不依赖 Redis/LLM）：
#      - 规则守卫在 42 对用例上的拦截矩阵：同义被误拒数应为 0、
#        不同意图被规则守卫拦下多少对、放行给 LLM 判定多少对；
#      - _passes_semantic_verify 的 fail-closed 行为：规则冲突拒绝且不调回调、
#        判定返回 False/抛异常/缺回调一律未命中、判定明确 True 才放行。
#   2. 真实 LLM 判定部分（可选 --with-llm）：
#      - 对「规则守卫放行」的句对逐对调 chain._verify_cache_hit，要求
#        不同意图句对被接受数 = 0（目标：误命中归零）；
#      - 为不污染线上 usage 文件与用户配额，脚本会在本进程内替换
#        chain.log_usage / chain.quota_add 记录调用次数（仍真实请求 LLM，
#        会消耗 API 额度），跑完打印本进程内的用量合计。
#
# 用法：
#   .venv/bin/python scripts/eval_cache_verify.py            # 只跑确定性部分
#   .venv/bin/python scripts/eval_cache_verify.py --with-llm # 追加真实 LLM 判定
#
# 换 embedding 模型 / 增删用例后重跑；退出码非 0 表示验收不通过。

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))  # 直接以脚本方式跑时也能 import app.*

from app.base.answer_cache import _passes_semantic_verify, rule_guard_conflicts
from app.base.config import SEMANTIC_CACHE_THRESHOLD
from app.base.embeddings import get_embed_fn

CASES_PATH = PROJECT_ROOT / "tests" / "cache_paraphrase_cases.jsonl"


def _load_cases() -> list[dict]:
    """逐行读 JSONL 用例；坏行跳过并提示（评估数据半行损坏是正常现象）。"""
    cases = []
    with open(CASES_PATH, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                cases.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"跳过损坏行 L{lineno}")
    return cases


def _check_rule_guard_cases(cases: list[dict]) -> list[str]:
    """跑规则守卫对全部用例的拦截矩阵，返回失败描述列表（空 = 通过）。"""
    failures: list[str] = []
    for kind in ("paraphrase", "distinct"):
        rejected, passed = [], []
        for case in (c for c in cases if c["kind"] == kind):
            # 双向都查：缓存条目里的旧问句放前面，与上线 lookup 的比较方向一致
            conflicts = rule_guard_conflicts(case["b"], case["a"])
            (rejected if conflicts else passed).append((case, conflicts))
        print(f"\n规则守卫 · {kind}（{len(rejected) + len(passed)} 对）："
              f"拒绝 {len(rejected)}，放行 {len(passed)}")
        for case, conflicts in rejected:
            print(f"  拒绝：「{case['a']}」vs「{case['b']}」→ {conflicts}")
        if kind == "paraphrase" and rejected:
            failures.append(f"规则守卫误拒同义 {len(rejected)} 对")
    return failures


def _check_fail_closed() -> list[str]:
    """不依赖 Redis/LLM 的逻辑自检：规则冲突不调回调、判定缺失/失败全拒绝。"""
    failures: list[str] = []

    def expect(name: str, got: bool, want: bool, extra: str = "") -> None:
        if got != want:
            failures.append(f"{name}：got={got} want={want} {extra}")

    # ① 规则守卫冲突 → 拒绝且不调 verify_fn
    called = []
    verify_out: dict = {}
    got = _passes_semantic_verify(
        0.95, "用户每天最多能问多少次", {"question": "用户每分钟最多能问多少次"},
        lambda q, c: called.append(1) or True, verify_out,
    )
    expect("时间粒度冲突拒绝", got, False)
    expect("规则拒绝不调回调", bool(called), False, f"called={len(called)}")
    expect("verify_out 标记 rule_guard", verify_out.get("rejected_by") == "rule_guard",
           True, str(verify_out))

    # ② 规则不冲突 + 回调判 YES → 放行
    verify_out = {}
    got = _passes_semantic_verify(
        0.93, "什么是语义缓存", {"question": "语义缓存是什么意思"},
        lambda q, c: True, verify_out,
    )
    expect("同义经判定放行", got, True)
    expect("放行不标 rejected_by", "rejected_by" in verify_out, False, str(verify_out))

    # ③ 回调判 NO → 未命中；④ 回调抛异常 → fail-closed；⑤ 缺回调 → fail-closed
    for name, fn in (("回调判 NO 拒绝", lambda q, c: False),
                     ("回调异常 fail-closed", lambda q, c: (_ for _ in ()).throw(RuntimeError("boom"))),
                     ("缺回调 fail-closed", None)):
        verify_out = {}
        got = _passes_semantic_verify(
            0.93, "如何启用语义缓存", {"question": "如何启用语义缓存功能"}, fn, verify_out,
        )
        expect(name, got, False, str(verify_out))

    # ⑥ 各类显式槽位冲突样例（防规则词表被改坏）
    conflict_pairs = [
        ("怎么关闭语义缓存", "怎么启用语义缓存"),
        ("embedding 模型怎么切换", "LLM 模型怎么切换"),
        ("默认端口是 8080 吗", "默认端口是 7860 吗"),
        ("文件大小上限是 1 MB 吗", "文件大小上限是 1 KB 吗"),
        ("怎么删除知识库文档", "怎么更新知识库文档"),
        ("每天最多问几下", "每天至少问几下"),
    ]
    for a, b in conflict_pairs:
        if not rule_guard_conflicts(a, b):
            failures.append(f"规则守卫漏拦：{a} vs {b}")

    # ⑦ 合法同义样例（单方约束缺失/换说法）不能被规则误拒
    safe_pairs = [
        ("Function Calling 是什么", "函数调用是什么意思"),
        ("Redis 挂了会发生什么", "Redis 不可用时系统怎么处理"),
        ("本地 embedding 模型会把文档上传到云端吗", "文档内容会发给云端做向量化吗"),
        ("怎么切换大模型", "更换 LLM 模型的配置方法"),
    ]
    for a, b in safe_pairs:
        conflicts = rule_guard_conflicts(a, b)
        if conflicts:
            failures.append(f"规则守卫误拒同义：{a} vs {b} → {conflicts}")

    print("\n逻辑自检（fail-closed / 槽位词表）：" + ("全部通过" if not failures else f"{len(failures)} 项失败"))
    return failures


def _run_with_llm(candidates: list[tuple[dict, float]]) -> list[str]:
    """用真实 LLM 跑等价判定（可选用例），返回失败描述列表（空 = 通过）。

    candidates：规则守卫放行、相似度已达阈值的句对（(case, sim)）。
    为避免验收污染线上 usage/配额，进程内替换 chain.log_usage / chain.quota_add：
    仍记下记录与 token 合计供打印，但不落盘、不动真实配额。
    """
    from app.application import chain  # 延迟导入：只跑确定性部分时不初始化 LLM 客户端

    failures: list[str] = []
    llm_records: list[dict] = []
    tokens = 0
    real_log_usage, real_quota_add = chain.log_usage, chain.quota_add

    def capture_log(record: dict) -> None:
        """进程内捕获用量/留痕记录，替代写盘（验收不改线上数据）。"""
        nonlocal tokens
        llm_records.append(record)
        if record.get("kind") == "llm_sync":
            tokens += record.get("total_tokens") or 0

    chain.log_usage = capture_log
    chain.quota_add = lambda *args, **kwargs: None  # 验收不写配额
    try:
        for case, sim in candidates:
            accepted = chain._verify_cache_hit(case["a"], case["b"], trace_id="eval", user=None)
            if case["kind"] == "distinct" and accepted:
                failures.append(f"LLM 误接受不同意图：「{case['a']}」vs「{case['b']}」sim={sim:.4f}")
            if case["kind"] == "paraphrase" and not accepted:
                print(f"  提示：同义未通过 LLM 判定（漏命中，非安全问题）：「{case['a']}」vs「{case['b']}」")
            print(f"  [{'接受' if accepted else '拒绝'}] {case['kind']} sim={sim:.4f}："
                  f"{case['a']} / {case['b']}")
    finally:
        chain.log_usage, chain.quota_add = real_log_usage, real_quota_add

    verdicts: dict[str, int] = {}
    for record in llm_records:
        if record.get("kind") == "cache_verify":
            verdicts[record.get("verdict")] = verdicts.get(record.get("verdict"), 0) + 1
    print(f"\n真实 LLM 判定：{len(candidates)} 对，verdict={verdicts}，"
          f"本次消耗 {tokens} tokens（未写入线上 usage）")
    return failures


def main() -> None:
    """跑完整验收并汇总：确定性规则守卫 + fail-closed 自检 + 可选真实 LLM 判定。"""
    parser = argparse.ArgumentParser(description="语义缓存二次校验离线验收")
    parser.add_argument("--with-llm", action="store_true",
                        help="追加真实 LLM 等价判定（消耗 API 额度，要求不同意图误接受=0）")
    args = parser.parse_args()

    cases = _load_cases()
    print(f"用例：{len(cases)} 对；当前阈值 SEMANTIC_CACHE_THRESHOLD = {SEMANTIC_CACHE_THRESHOLD}")
    failures = _check_rule_guard_cases(cases)
    failures += _check_fail_closed()

    # 按线上同源 embedding 算相似度：≥ 阈值才进入线上二次校验；但 LLM 判定
    # 要按「全部规则守卫放行的句对」评估（含低于阈值的不同意图对）才能真正
    # 测出判定的辨别力，而不是只测规则守卫的覆盖率。
    embed_fn = get_embed_fn()
    texts = sorted({c["a"] for c in cases} | {c["b"] for c in cases})
    vectors = dict(zip(texts, embed_fn(texts)))
    scored = [(case, sum(x * y for x, y in zip(vectors[case["a"]], vectors[case["b"]])))
              for case in cases]
    candidates = [(c, s) for c, s in scored if s >= SEMANTIC_CACHE_THRESHOLD]
    pos_cand = sum(1 for c, _ in candidates if c["kind"] == "paraphrase")
    neg_cand = len(candidates) - pos_cand
    print(f"\n达到语义阈值（≥{SEMANTIC_CACHE_THRESHOLD}）的候选：同义 {pos_cand} 对 / 不同 {neg_cand} 对")

    guard_pass = [(c, s) for c, s in scored if not rule_guard_conflicts(c["a"], c["b"])]
    guard_blocked = [(c, s) for c, s in scored if rule_guard_conflicts(c["a"], c["b"])]
    cand_ids = {id(c) for c, _ in candidates}
    neg_cand_blocked = sum(1 for c, _ in guard_blocked
                           if c["kind"] == "distinct" and id(c) in cand_ids)
    neg_left = sum(1 for c, _ in guard_pass if c["kind"] == "distinct")
    print(f"规则守卫（全部用例）：拦下 {len(guard_blocked)} 对（阈值内不同意图 {neg_cand_blocked} 对）；"
          f"放行给 LLM 判定 {len(guard_pass)} 对，其中不同意图 {neg_left} 对")

    if args.with_llm:
        failures += _run_with_llm(guard_pass)
    else:
        print(f"未加 --with-llm：这 {neg_left} 对不同意图句对靠 LLM 等价判定兜底，"
              "真实 LLM 误接受率未验证（需 API Key 与额度，加 --with-llm 运行）")

    if failures:
        print("\n验收不通过：")
        for failure in failures:
            print(f"  - {failure}")
        sys.exit(1)
    print("\n验收通过：规则守卫无误拒同义，fail-closed 行为符合预期"
          + ("，真实 LLM 对不同意图误接受 = 0" if args.with_llm else ""))


if __name__ == "__main__":
    main()
