# BM25 关键词召回索引：混合检索的「关键词路」（清单 2.6）
#
# 它是什么：
#   一个【内存里】的倒排索引 + BM25 打分器，数据来自 ChromaDB 里已入库的片段原文。
#   不引入任何新数据库——ChromaDB 仍是唯一事实源，本索引只是原文的「派生缓存」，
#   进程重启后丢掉也没关系，启动时（或首次使用前）从 ChromaDB 全量重建。
#
# 它解决什么问题：
#   向量检索对「精确词」弱——产品型号、订单号、专有名词在语义空间里容易被
#   当成普通文本，匹配不准。BM25（关键词匹配：词越稀有越值钱 + 词频饱和 +
#   长度归一化）正好补这个短板。两路并行召回 + RRF 按排名融合（在 retriever.py）。
#
# 为什么用 jieba 分词：
#   中文没有空格分词，BM25 的倒排表按「词」建——不切词的话整句话就是一个词，
#   倒排表完全失效。jieba 是最常用的中文分词库（纯 Python，词典本地）。
#
# 增量维护：
#   ingest.py 的写路径（持 store.write_lock）在片段增删时同步调用本文件的
#   add_chunks / remove_file。BM25Okapi 的 IDF 是对整个语料库预算的，
#   语料变了必须整体重建——所以这里只缓存「每个片段的分词结果」（贵的一步），
#   重建时直接用缓存，几千个片段毫秒级完成。

import logging
import threading

import jieba  # 中文分词：把片段原文和查询切成词，喂给 BM25
from rank_bm25 import BM25Okapi  # BM25 公式的现成实现（词频饱和 + IDF + 长度归一化）

from app.base.config import BM25_ENABLED
from app.knowledge.store import collection

logger = logging.getLogger("app.bm25")

# 模块级锁：保护下面四个共享结构的读写。
# 与 store.write_lock 的关系：ingest 在 write_lock 内调用本文件的增删方法，
# 本锁嵌套在其内部；本文件绝不会反向去拿 write_lock，所以不会死锁。
_lock = threading.RLock()

_built = False                 # 是否已完成首次全量构建
_docs: dict[str, str] = {}     # chunk_id -> 片段原文（返回检索结果要用原文）
_tokens: dict[str, list[str]] = {}  # chunk_id -> 分词结果（重建 BM25 用的缓存，避免重复分词）
_metas: dict[str, dict] = {}   # chunk_id -> 元数据（filename/source/chunk_index）
_bm25: BM25Okapi | None = None      # BM25 打分器（corpus 变化时整体重建）


def _rebuild() -> None:
    """用当前缓存的分词结果重建 BM25 打分器（调用方须已持锁）。

    为什么整体重建而不是增量加：BM25Okapi 的 IDF 需要「每个词出现在几个片段里」
    这个全库统计，任何片段增删都会改变它，没有廉价的增量更新办法。
    好在重建只对缓存的词列表做统计（分词已被缓存），几千片段毫秒级。
    """
    global _bm25
    _bm25 = BM25Okapi(list(_tokens.values())) if _tokens else None


def ensure_built() -> None:
    """确保索引已从 ChromaDB 全量构建（进程启动后调一次即可，重复调用是空操作）。

    main.py 在同步知识库后调用；增删/查询方法内部也会兜底调用，
    保证「先查后建」的顺序问题不会导致空索引。
    """
    with _lock:
        _ensure_built_locked()


def _ensure_built_locked() -> None:
    """确保索引已从 ChromaDB 全量构建（调用方须已持锁；仅构建一次）。"""
    global _built
    if _built:
        return
    dump = collection.get(include=["documents", "metadatas"])
    for cid, doc, meta in zip(dump["ids"], dump["documents"], dump["metadatas"]):
        _docs[cid] = doc
        _tokens[cid] = jieba.lcut(doc)
        _metas[cid] = meta
    _rebuild()
    _built = True
    logger.info("BM25 关键词索引构建完成：%d 个片段", len(_tokens))


def add_chunks(ids: list[str], documents: list[str], metadatas: list[dict]) -> None:
    """入库新片段后同步更新索引（ingest 在 write_lock 内调用）。

    调用顺序保证：ingest 先写 Chroma 再调这里，所以「索引还没构建」时
    先构建（dump 会把刚写入的片段一起拉下来），后面的循环只是用相同的
    内容覆盖相同 id——不会重复，只是白分一次词，无副作用。
    """
    if not BM25_ENABLED:
        return
    with _lock:
        _ensure_built_locked()
        for cid, doc, meta in zip(ids, documents, metadatas):
            _docs[cid] = doc
            _tokens[cid] = jieba.lcut(doc)
            _metas[cid] = meta
        _rebuild()


def remove_file(source: str) -> None:
    """删除某文件的全部片段后同步更新索引（ingest 在 write_lock 内调用）。

    Chroma 的删除是按 where 条件（source 字段），拿不到被删片段的 id 列表；
    索引这边自己按 source 过滤即可（元数据里记录了来源路径）。
    """
    if not BM25_ENABLED:
        return
    with _lock:
        _ensure_built_locked()
        stale = [cid for cid, m in _metas.items() if m.get("source") == source]
        for cid in stale:
            _docs.pop(cid, None)
            _tokens.pop(cid, None)
            _metas.pop(cid, None)
        if stale:
            _rebuild()


def search(query: str, top_k: int) -> list[dict]:
    """BM25 关键词召回：返回与 query 关键词最匹配的 top_k 个片段（按分数降序）。

    返回字典与 retriever 的 hits 同构，但【没有 distance】——BM25 分数和
    向量距离量纲不可比，距离由 retriever 对 BM25-only 的片段补算余弦距离。
    BM25 分数为 0（没有任何词命中）的片段直接丢弃。
    索引未构建（BM25_ENABLED=False 时）返回空列表，retriever 自动退化为纯向量。
    """
    if not BM25_ENABLED:
        return []
    with _lock:
        _ensure_built_locked()
        if _bm25 is None:
            return []
        # 查询也要分词（与建索引用同一套分词，词表才能对上）
        tokens = [t for t in (s.strip() for s in jieba.lcut(query)) if t]
        if not tokens:
            return []
        scores = _bm25.get_scores(tokens)
        # 按分数降序取前 top_k；分数 <= 0 说明一个查询词都没命中，没有召回价值
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        id_list = list(_tokens.keys())
        hits = []
        for i in order[:top_k]:
            if scores[i] <= 0:
                break
            cid = id_list[i]
            meta = _metas[cid]
            hits.append({
                "chunk_id": cid,
                "text": _docs[cid],
                "filename": meta.get("filename", ""),
                "source": meta.get("source", ""),
                "chunk_index": meta.get("chunk_index", 0),
            })
        return hits
