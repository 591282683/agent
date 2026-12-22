# Reranker（精排）模块：可选启用的「交叉编码器」重排序
#
# 和 embedding 的区别（面试常问）：
#   - Embedding（双塔）：问题和片段各自独立编码成向量，再算余弦距离。
#     优点是片段向量可以离线算好，检索快；缺点是两个文本没有"见过面"，
#     精细的相关性判断不如交叉编码器。
#   - Reranker（交叉编码器）：把「问题, 片段」拼成一对送进模型，
#     内部让两段文字的每个词互相"看见"（cross-attention），直接输出一个相关分数。
#     精度高得多，但每对都要跑一次模型，没法离线预计算，所以只用来精排少量候选。
#
# 因此典型链路是：向量粗召回 20 个候选（快）→ reranker 精排（准）→ 取 Top-5。
# 这个模式叫"召回-精排"（retrieve & rerank），是工业界搜索/推荐的标准两段式架构。

import threading
from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.base.config import RERANK_MODEL

# 精排互斥锁：串行化对同一个交叉编码器的 predict 调用。
# 原因和 embeddings.py 的 _ENCODE_LOCK 相同——Gradio 的多个事件会并发跑，
# 共用同一个模型实例，而模型的预处理环节不是线程安全的。
# 这里连「加载模型」也放进锁内：lru_cache 只保证缓存查询原子，
# 不保证函数体只执行一次，两个线程同时首次调用会重复加载上百 MB 的模型。
_PREDICT_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder | None:
    """加载 reranker 模型（进程内只加载一次）。

    RERANK_MODEL 没配置时返回 None，调用方据此跳过精排——
    这样「关闭 rerank」不需要任何特殊分支，只需要不下载模型。
    """
    if not RERANK_MODEL:
        return None
    return CrossEncoder(RERANK_MODEL)


def score_pairs(pairs: list[tuple[str, str]]) -> list[float]:
    """对若干「问题, 片段」配对打分，返回与 pairs 顺序一致的分数列表。

    这是对交叉编码器的唯一调用入口（加锁、加载、类型转换都在这里），
    调用方（retriever）不需要关心模型细节，也不用自己处理并发。
    """
    with _PREDICT_LOCK:
        reranker = get_reranker()
        return [float(s) for s in reranker.predict(pairs)]
