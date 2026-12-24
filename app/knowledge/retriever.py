# 检索模块：RAG 流程的第二半——「拿用户的问题去知识库里找最相关的知识片段」
#
# 原理简介：
#   问题文字 --embedding--> 向量；数据库里的每个片段也有向量。
#   在向量空间里，意思相近的文字向量距离越近。
#   所以"找最相关的片段"就变成了"找距离问题向量最近的几个片段向量"。
#
# 混合检索（清单 2.6）：向量路 ∥ BM25 关键词路 → RRF 按排名融合
#   - 向量路擅长语义（同义改写、概念），BM25 路擅长精确词（型号、订单号、专名）
#   - 两路每次都并行跑（不存在"选哪条路"的判断），RRF 用 1/(k+排名) 合并：
#     两套分数量纲不可比（距离 0~1 vs BM25 分 0~几十），只有「第几名」中立可比
#   - BM25-only 的片段没有向量距离，融合后补算余弦距离，阈值过滤照常生效
#
# 检索质量的三道保障（都可通过 config 调整）：
#   1. 距离阈值：距离超过 RETRIEVE_DISTANCE_THRESHOLD 的片段直接丢弃，
#      避免"矮子里的将军"——库里没有相关内容时也硬凑 Top-K 垃圾结果。
#      全部被丢弃时返回空列表，上层会走「知识库没有相关内容」的如实说明分支。
#   2. 可选 rerank 精排：RERANK_MODEL 配置了模型时，
#      先粗召回 RERANK_CANDIDATES 个候选，再用交叉编码器逐对打分重排。
#   3. Agent 决策评估与检索评估：scripts/eval_agent.py / eval_retrieval.py
#      （Hit@5 / MRR / 阈值推荐），改检索逻辑后重跑防退化。

import numpy as np

from app.base.config import (
    BM25_ENABLED,
    BM25_TOP_K,
    RERANK_CANDIDATES,
    RERANK_MODEL,
    RETRIEVE_DISTANCE_THRESHOLD,
    RETRIEVE_TOP_K,
    RRF_K,
)
from app.base.reranker import score_pairs
from app.knowledge.bm25_index import search as bm25_search
from app.knowledge.store import collection


def _rerank(query: str, hits: list[dict]) -> list[dict]:
    """用交叉编码器对候选片段精排，返回按相关分数从高到低的新列表。

    交叉编码器每处理一对「问题, 片段」都要跑一次模型，
    所以只精排粗召回的少量候选（这就是"召回-精排"两段式架构）。

    打分统一走 reranker.score_pairs——模型加载与加锁都在那里面，
    避免并发调用同一个模型实例。
    """
    scores = score_pairs([(query, h["text"]) for h in hits])
    # 按分数从高到低排序；把 rerank 分数也放进结果，方便调试和评估
    ranked = sorted(zip(hits, scores), key=lambda pair: pair[1], reverse=True)
    return [{**h, "rerank_score": score} for h, score in ranked]


def _cosine_distance(query_vec: list[float], chunk_vec) -> float:
    """算「查询向量 vs 片段向量」的余弦距离（1 - 余弦相似度），越小越相关。

    什么时候用：BM25 路独有（向量路没召回到）的片段没有现成距离，
    而下游的距离阈值过滤需要它——从 ChromaDB 拿该片段的向量本地补算。
    与 ChromaDB 的 hnsw:space=cosine 保持同一种度量，阈值才有意义。
    """
    q = np.asarray(query_vec, dtype=float)
    c = np.asarray(chunk_vec, dtype=float)
    denom = float(np.linalg.norm(q) * np.linalg.norm(c))
    if denom == 0:
        return 2.0  # 零向量无法算余弦，按「最不相关」处理
    return float(1.0 - (q @ c) / denom)


def _rrf_fuse(vector_hits: list[dict], bm25_hits: list[dict], query_vec: list[float]) -> list[dict]:
    """RRF（倒数排名融合）：把向量路和 BM25 路的排名合并成一个统一排序。

    核心公式：score(片段) = Σ 各路的 1/(RRF_K + 该路的排名)
    - 只用排名不用原始分数：向量的距离和 BM25 的分数量纲不可比，排名中立
    - 相加天然奖励「两路都靠前」的片段：单路第 1 名(≈.016) 拼不过两路都进前 2(≈.032)
    - RRF_K 压平头部名次差距，真正的区分度来自「出现在几路里」

    BM25-only 片段没有向量距离：按融合后的顺序统一从 ChromaDB 拿向量补算
    （一批 ids 一次 get，避免逐条查询）。返回按融合分降序的完整 hits 列表。
    """
    scores: dict[str, float] = {}
    hits_by_id: dict[str, dict] = {}
    for ranked_hits in (vector_hits, bm25_hits):
        for rank, h in enumerate(ranked_hits, start=1):
            cid = h["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
            hits_by_id.setdefault(cid, h)

    # 按融合分从高到低排；分数相同时保持插入顺序（sorted 稳定）
    ranked_ids = sorted(scores, key=scores.get, reverse=True)

    # 给 BM25-only 的片段补算余弦距离（阈值过滤与契约字段都需要它）
    missing = [cid for cid in ranked_ids if "distance" not in hits_by_id[cid]]
    if missing:
        dump = collection.get(ids=missing, include=["embeddings"])
        vecs = dict(zip(dump["ids"], dump["embeddings"]))
        for cid in missing:
            if cid in vecs:
                hits_by_id[cid]["distance"] = _cosine_distance(query_vec, vecs[cid])

    return [hits_by_id[cid] for cid in ranked_ids if "distance" in hits_by_id[cid]]


def retrieve(query: str, embed_fn, top_k: int = RETRIEVE_TOP_K) -> list[dict]:
    """混合检索最相关的知识片段（向量语义 + BM25 关键词，RRF 融合）。

    参数：
        query    —— 用户的问题（自然语言）
        embed_fn —— 「文本列表 -> 向量列表」的函数（和入库时必须用同一个模型！
                     不同模型生成的向量空间不通用，混用会检索出错）
        top_k    —— 最多返回几个片段

    返回：按相关度从高到低排序的列表，每项包含
        text  —— 片段原文
        filename —— 来自哪个文件
        source    —— 文件完整路径
        chunk_index —— 第几块
        distance —— 向量余弦距离（越小越相似，余弦距离 0~2）
        rerank_score —— 精排分数（仅启用 RERANK_MODEL 时存在，越大越相关）

    注意：距离超过 RETRIEVE_DISTANCE_THRESHOLD 的片段会被丢弃，
    所以返回数量可能少于 top_k，甚至为空（表示库里没有相关内容）。
    """
    # 库是空的就直接返回，否则查询会报错
    if collection.count() == 0:
        return []

    query_vecs = embed_fn([query])

    # 融合需要足够的候选池（只召回 top_k 个的话融合没有空间），
    # 所以开启混合检索或精排时都按候选数召回；关闭时维持原来的轻量召回
    recall_n = min(RERANK_CANDIDATES, collection.count()) if (RERANK_MODEL or BM25_ENABLED) else min(top_k, collection.count())
    # query_embeddings 传入问题向量后，内部会对所有片段算余弦距离并返回最近的 recall_n 个
    results = collection.query(query_embeddings=query_vecs, n_results=recall_n)

    # 把返回结果拼装成方便上层使用的字典列表（保留 chunk_id 供融合去重/补距离）
    vector_hits = []
    for cid, doc, meta, dist in zip(results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]):
        vector_hits.append({
            "chunk_id": cid,
            "text": doc,
            "filename": meta.get("filename", ""),
            "source": meta.get("source", ""),
            "chunk_index": meta.get("chunk_index", 0),
            "distance": dist,
        })

    # 双路并行召回 + RRF 融合；BM25 关闭时退化为纯向量（对照实验/排查用）
    if BM25_ENABLED:
        hits = _rrf_fuse(vector_hits, bm25_search(query, BM25_TOP_K), query_vecs[0])
    else:
        hits = vector_hits

    # 距离阈值过滤：超过阈值的片段与问题基本无关，属于"凑数"，直接丢掉
    hits = [h for h in hits if h["distance"] <= RETRIEVE_DISTANCE_THRESHOLD]

    # 可选精排：把粗召回的候选重新排序后再截取 top_k
    if RERANK_MODEL and hits:
        hits = _rerank(query, hits)

    # 剥掉内部用的 chunk_id，保持对外契约字段干净
    return [{k: v for k, v in h.items() if k != "chunk_id"} for h in hits[:top_k]]

