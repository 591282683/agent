# 检索模块：RAG 流程的第二半——「拿用户的问题去向量库里找最相关的知识片段」
#
# 原理简介：
#   问题文字 --embedding--> 向量；数据库里的每个片段也有向量。
#   在向量空间里，意思相近的文字向量距离越近。
#   所以"找最相关的片段"就变成了"找距离问题向量最近的几个片段向量"。
#
# 检索质量的两道保障（都可通过 config 调整）：
#   1. 距离阈值：距离超过 RETRIEVE_DISTANCE_THRESHOLD 的片段直接丢弃，
#      避免"矮子里的将军"——库里没有相关内容时也硬凑 Top-K 垃圾结果。
#      全部被丢弃时返回空列表，上层会走「知识库没有相关内容」的如实说明分支。
#   2. 可选 rerank 精排：RERANK_MODEL 配置了模型时，
#      先向量粗召回 RERANK_CANDIDATES 个候选，再用交叉编码器逐对打分重排。
#      标定工具：scripts/eval_retrieval.py（Hit@5 / MRR / 阈值推荐）

from app.base.config import RERANK_CANDIDATES, RERANK_MODEL, RETRIEVE_DISTANCE_THRESHOLD, RETRIEVE_TOP_K
from app.base.reranker import score_pairs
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


def retrieve(query: str, embed_fn, top_k: int = RETRIEVE_TOP_K) -> list[dict]:
    """按语义检索最相关的知识片段。

    参数：
        query    —— 用户的问题（自然语言）
        embed_fn —— 「文本列表 -> 向量列表」的函数（和入库时必须用同一个模型！
                     不同模型生成的向量空间不通用，混用会检索出错）
        top_k    —— 最多返回几个片段

    返回：按相似度从高到低排序的列表，每项包含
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

    # 启用 rerank 时先多召回一些候选（精排需要"海选"空间），否则只取 top_k
    recall_n = min(RERANK_CANDIDATES, collection.count()) if RERANK_MODEL else min(top_k, collection.count())
    # query_embeddings 传入问题向量后，内部会对所有片段算余弦距离并返回最近的 recall_n 个
    results = collection.query(query_embeddings=embed_fn([query]), n_results=recall_n)

    # 把返回结果拼装成方便上层使用的字典列表
    hits = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        hits.append({
            "text": doc,
            "filename": meta.get("filename", ""),
            "source": meta.get("source", ""),
            "chunk_index": meta.get("chunk_index", 0),
            "distance": dist,
        })

    # 距离阈值过滤：超过阈值的片段与问题基本无关，属于"凑数"，直接丢掉
    hits = [h for h in hits if h["distance"] <= RETRIEVE_DISTANCE_THRESHOLD]

    # 可选精排：把粗召回的候选重新排序后再截取 top_k
    if RERANK_MODEL and hits:
        hits = _rerank(query, hits)

    return hits[:top_k]

