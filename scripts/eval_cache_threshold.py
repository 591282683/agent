# 语义缓存阈值标定脚本：给 SEMANTIC_CACHE_THRESHOLD 找有依据的默认值
#
# 在整条链路中的位置：离线评估工具（不在服务链路里）。做法：
#   读 tests/cache_paraphrase_cases.jsonl —— 两类问句对：
#     paraphrase（同义改写，语义层应该命中） / distinct（同主题不同意图，不应命中）
#   用与线上同源的本地 embedding（get_embed_fn）算每对的余弦相似度，输出：
#     - paraphrase 最低分（命中要 ≥ 阈值 → 阈值不能高于它）
#     - distinct 最高分（不命中要 < 阈值 → 阈值要高于它）
#     - 建议阈值 = 两类分界的中点；并回显当前配置阈值下的误判情况
#
# 用法：.venv/bin/python scripts/eval_cache_threshold.py
# 换了 embedding 模型 / 增删用例后重跑，据此更新 config.py 默认值和 config 文件。

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))  # 直接以脚本方式跑时也能 import app.*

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


def main() -> None:
    """算两类问句相似度分布，打印推荐阈值与当前阈值下的误判明细。"""
    cases = _load_cases()
    embed_fn = get_embed_fn()
    texts = sorted({c["a"] for c in cases} | {c["b"] for c in cases})
    # 一次批量编码（同源 embedding，向量已归一化 → 点积即余弦相似度）
    vectors = dict(zip(texts, embed_fn(texts)))

    pos, neg = [], []
    for c in cases:
        sim = sum(x * y for x, y in zip(vectors[c["a"]], vectors[c["b"]]))
        (pos if c["kind"] == "paraphrase" else neg).append((sim, c))

    print(f"用例：同义 {len(pos)} 对 / 不同 {len(neg)} 对")
    print("同义最低分：%.4f  「%s」 vs 「%s」" % (min(pos, key=lambda x: x[0])[0],
                                           min(pos, key=lambda x: x[0])[1]["a"],
                                           min(pos, key=lambda x: x[0])[1]["b"]))
    print("不同最高分：%.4f  「%s」 vs 「%s」" % (max(neg, key=lambda x: x[0])[0],
                                           max(neg, key=lambda x: x[0])[1]["a"],
                                           max(neg, key=lambda x: x[0])[1]["b"]))

    # 两类有重叠（同义里的弱改写分低、不同里的近义问法分高），线性分界不可行；
    # 扫描所有候选阈值（相邻分数的中点），选「命中同义数 - 误命中不同数」最大者：
    # 误命中（答非所问）代价最大，所以并列时偏向更高（更保守）的阈值。
    sims = sorted(s for s, _ in pos + neg)
    candidates = [(sims[i] + sims[i + 1]) / 2 for i in range(len(sims) - 1)]
    best_t, best_score = None, None
    for t in candidates:
        tp = sum(1 for s, _ in pos if s >= t)
        fp = sum(1 for s, _ in neg if s >= t)
        score = (tp - fp, t)  # 并列取更大阈值（更谨慎）
        if best_score is None or score > best_score:
            best_t, best_score = t, score
    if best_t is not None:
        print(f"建议阈值（命中-误命中 最优）：{best_t:.4f} → 取两位小数 {round(best_t, 2)}")
    print(f"当前配置阈值 SEMANTIC_CACHE_THRESHOLD = {SEMANTIC_CACHE_THRESHOLD}")

    # 当前阈值下回显误判：同义漏命中（sim < 阈值）/ 不同误命中（sim >= 阈值）
    missed = [c for sim, c in pos if sim < SEMANTIC_CACHE_THRESHOLD]
    wrong = [c for sim, c in neg if sim >= SEMANTIC_CACHE_THRESHOLD]
    print(f"同义命中 {len(pos) - len(missed)}/{len(pos)} 对；漏命中：{[c['a'] + ' / ' + c['b'] for c in missed]}")
    print(f"不同误命中 {len(wrong)}/{len(neg)} 对：{[c['a'] + ' / ' + c['b'] for c in wrong]}")


if __name__ == "__main__":
    main()
