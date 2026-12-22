# 检索质量评估脚本：RAG 系统的"考试成绩单"
#
# 解决什么问题？
#   之前检索质量全靠感觉（"我觉得它答对了"）。这个脚本用一套人工标注的
#   金标集（tests/eval_set.jsonl）量化回答三个问题：
#     1. 该命中的问题，Top-5 里有没有命中？（Hit@5）
#     2. 命中了的话排第几？（MRR，衡量排序质量）
#     3. 库外问题和库内问题的距离分布能不能分开？（用来标定"拒答阈值"）
#
# 金标集分三类：
#   in_easy —— 库内有明确答案，问法直白（必中，中不了说明检索坏了）
#   in_hard —— 库内有答案但问法拐弯/需要换说法（考验语义匹配）
#   out     —— 库里根本没有相关内容（考验"知道自己不知道"的能力）
#
# 用法：
#   .venv/bin/python scripts/eval_retrieval.py
#   （先确保知识库已入库：跑过 main.py 或界面同步按钮都行）

import json
import sys
from pathlib import Path

# 让脚本能 import 项目里的 app 包（脚本不在项目根目录，手动把根目录加进模块搜索路径）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.base.config import RETRIEVE_DISTANCE_THRESHOLD  # noqa: E402
from app.base.embeddings import get_embed_fn  # noqa: E402
from app.knowledge.retriever import retrieve  # noqa: E402
from app.knowledge.store import collection  # noqa: E402

EVAL_SET_PATH = PROJECT_ROOT / "tests" / "eval_set.jsonl"
RAW_TOP_N = 5  # 标定阈值时用原始查询，看每题 Top-5 的距离


def load_eval_set() -> list[dict]:
    """读金标集：每行一个 JSON，包含 question / expected_source / category。"""
    items = []
    for line in EVAL_SET_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            items.append(json.loads(line))
    return items


def raw_query(query: str, embed_fn, n: int = RAW_TOP_N) -> list[dict]:
    """绕过阈值和 rerank 的"裸查询"：只拿原始的 Top-N 距离，供阈值标定用。

    （生产路径 retrieve() 会按阈值过滤，被过滤掉的距离就看不到了，
    所以标定必须用裸查询拿全量分布。）
    """
    results = collection.query(query_embeddings=embed_fn([query]), n_results=n)
    return [
        {"filename": m.get("filename", ""), "distance": d}
        for m, d in zip(results["metadatas"][0], results["distances"][0])
    ]


def hit_rank(hits: list[dict], expected_source: str) -> int:
    """第一个命中期望来源的排名（1 开始）；没命中返回 0。"""
    for i, h in enumerate(hits, 1):
        if Path(h["source"]).name == expected_source:
            return i
    return 0


def main():
    items = load_eval_set()
    if collection.count() == 0:
        print("知识库是空的！先运行 main.py 或点界面「同步知识库」入库，再跑本脚本。")
        return

    embed_fn = get_embed_fn()

    # ---------- 第 1 部分：生产路径评估（走真实的 retrieve，含阈值/rerank） ----------
    print("=" * 70)
    print("第 1 部分：生产检索路径评估（当前 config：阈值 = %.2f）" % RETRIEVE_DISTANCE_THRESHOLD)
    print("=" * 70)

    # 每类指标累计：命中数、 reciprocal rank 之和
    stats = {"in_easy": [0, 0.0], "in_hard": [0, 0.0], "out": [0, 0.0]}
    total = {"in_easy": 0, "in_hard": 0, "out": 0}

    for it in items:
        cat = it["category"]
        total[cat] += 1
        hits = retrieve(it["question"], embed_fn)

        if cat == "out":
            # 库外问题：理想行为是返回空（被阈值全部拦下）
            stats[cat][0] += 1 if not hits else 0
            top1 = hits[0]["distance"] if hits else None
            tag = "已拒答" if not hits else "仍返回片段！"
            print(f"[out ] {tag:<10} top1_distance={top1 if top1 is None else round(top1, 3)}  {it['question']}")
        else:
            rank = hit_rank(hits, it["expected_source"]) if hits else 0
            stats[cat][0] += 1 if rank > 0 else 0
            stats[cat][1] += 1 / rank if rank > 0 else 0
            tag = f"命中@{rank}" if rank > 0 else "未命中"
            print(f"[{cat:<5}] {tag:<10} {it['question']}")

    print()
    print("-" * 70)
    # out 类的"命中"含义是正确拒答（返回空），MRR 对它不适用
    print(f"{'类别':<10}{'条数':<6}{'Hit@5/拒答率':<14}{'MRR':<8}")
    for cat in ("in_easy", "in_hard", "out"):
        hit, rr = stats[cat]
        n = total[cat]
        # out 类的"命中"含义是正确拒答，MRR 不适用
        print(f"{cat:<10}{n:<6}{hit / n if n else 0:>6.0%}   {rr / n if n else 0:.3f}")

    # ---------- 第 2 部分：阈值标定（用裸查询看距离分布） ----------
    print()
    print("=" * 70)
    print("第 2 部分：拒答阈值标定（裸查询 Top-5 距离分布，不受当前阈值影响）")
    print("=" * 70)

    in_best = []   # 每个库内问题「正确片段」的最好（最小）距离
    out_best = []  # 每个库外问题 Top-5 里最好（最小）的距离

    for it in items:
        raw = raw_query(it["question"], embed_fn)
        if it["category"] == "out":
            if raw:
                out_best.append(raw[0]["distance"])
        else:
            # 库内问题：找正确来源片段的最小距离（拿不到说明检索本身就失败）
            correct = [h["distance"] for h in raw if h["filename"] == it["expected_source"]]
            if correct:
                in_best.append(min(correct))
            else:
                print(f"警告：库内问题裸查也未命中，无法用于标定 → {it['question']}")

    if not in_best or not out_best:
        print("样本不足，无法标定（in: %d 条, out: %d 条）" % (len(in_best), len(out_best)))
        return

    in_worst = max(in_best)     # 库内正确片段的"最差成绩"——阈值必须 >= 它才不误杀
    out_closest = min(out_best)  # 库外问题的"最好成绩"——阈值必须 < 它才能全部拒答

    print(f"库内正确片段距离：最差(最大) = {in_worst:.3f}，最好(最小) = {min(in_best):.3f}")
    print(f"库外问题最好距离：最接近(最小) = {out_closest:.3f}，最远(最大) = {max(out_best):.3f}")

    if in_worst <= out_closest:
        recommended = (in_worst + out_closest) / 2
        print(f"两组分布有干净的分界 → 推荐阈值 = ({in_worst:.3f} + {out_closest:.3f}) / 2 = {recommended:.3f}")
        if abs(recommended - RETRIEVE_DISTANCE_THRESHOLD) > 0.05:
            print(f"提示：当前 config 阈值 {RETRIEVE_DISTANCE_THRESHOLD} 与推荐值差距较大，建议更新。")
    else:
        print(f"警告：分布重叠（库内最差 {in_worst:.3f} > 库外最近 {out_closest:.3f}），")
        print("      单一阈值无法同时做到'不误杀'和'全拒答'。")
        print("      建议：换更大的 embedding 模型，或启用 rerank 精排（config 里配 RERANK_MODEL）。")


if __name__ == "__main__":
    main()
