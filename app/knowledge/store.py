# 共享的 ChromaDB 连接模块：全项目唯一的「数据库客户端 + collection + 写锁」
#
# 为什么要单独抽一个文件？
#   以前 ingest.py 和 retriever.py 各自创建 PersistentClient。虽然新版 Chroma
#   在同一进程内会按路径缓存、两个客户端底层其实是同一套实例，但代码上重复建了
#   两遍，容易让人误会"两边数据不一致"。现在统一从这里 import，保证：
#   1. 只有一个客户端对象（消除重复）
#   2. 想加锁/换连接方式（比如以后改成 HttpClient 连 Chroma 服务）时只改这一处

import threading

import chromadb

from app.base.config import CHROMA_DIR

# 进程内唯一的 ChromaDB 客户端（持久化模式：数据写到 CHROMA_DIR，重启不丢）
client = chromadb.PersistentClient(path=str(CHROMA_DIR))

# 项目唯一使用的 collection。hnsw:space=cosine 表示用「余弦相似度」衡量向量相似，
# 余弦相似度越大越相似（文本检索常用这个）
collection = client.get_or_create_collection("knowledge_base", metadata={"hnsw:space": "cosine"})

# 模块级写锁：保护「查指纹 → 删旧块 → 写新块」这类多步写操作。
# Chroma 单条 add/delete/query 内部有锁，但应用层的多步序列没有保护；
# Gradio 不同事件跑在不同线程里，同时触发"同步文档"就会互相踩，
# 入库前先 with write_lock: 即可让写路径串行化（读检索不受影响）。
write_lock = threading.Lock()
