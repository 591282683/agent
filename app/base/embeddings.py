# Embedding 模块：加载本地的 bge-small-zh-v1.5 模型，并提供一个嵌入函数
#
# 什么是 embedding？
#   把一段文字变成一串浮点数（向量，长度 512），语义相近的文字向量也相近。
#   入库时给每个片段算向量；提问时给问题算向量；然后在向量库里比距离。
#
# 注意：这个模型是下载到本地磁盘运行的，你的文档内容不会发给任何服务器。

import threading
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.base.config import EMBEDDING_MODEL

# 编码互斥锁：串行化对同一个模型实例的 encode 调用。
#
# 为什么需要它：Gradio 的「提问」和「同步知识库」是两个独立事件监听，
# 会跑在不同线程里，而两边共用 get_model() 返回的同一个模型实例。
# SentenceTransformer.encode 的预处理（分词、批次切分）内部有共享状态，
# 不是线程安全的——两个线程交错时实测出现严重阻塞（单条查询只要几十毫秒，
# 却互相拖到秒级）。加锁后编码串行执行，用一点吞吐换取确定性。
_ENCODE_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """加载 embedding 模型（整个进程只加载一次，之后复用）。

    lru_cache(maxsize=1) 是 Python 自带的记忆化：第一次调用时真正执行
    函数体（加载模型），以后直接返回缓存的结果，不会重复加载。

    首次运行会从 HuggingFace 自动下载模型（约 100MB）。
    默认 HF_OFFLINE=1 强制离线：只用本地缓存、不联网检查更新（避免国内连接
    huggingface.co 被重置导致启动卡死）；需要下载新模型时在 config 文件里
    设 HF_OFFLINE=0，并可用 HF_ENDPOINT=https://hf-mirror.com 走镜像加速。
    """
    return SentenceTransformer(EMBEDDING_MODEL)


def get_embed_fn():
    """返回一个「文字列表 -> 向量列表」的函数，供检索和入库共用。

    为什么包这么一层？
      统一接口：ingest.py 和 retriever.py 都只管调用 embed_fn(文本列表)，
      不需要关心具体是什么模型。

    normalize_embeddings=True 表示把向量归一化到单位长度，
    这样「余弦距离」计算更标准一致。
    """
    model = get_model()

    def embed_fn(texts: list[str]) -> list[list[float]]:
        # encode 批量编码；tolist() 把 numpy 数组转成普通嵌套列表（Chroma 要求）
        # 整个 encode 持 _ENCODE_LOCK：见文件顶部对并发问题的说明
        with _ENCODE_LOCK:
            return model.encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()

    return embed_fn
