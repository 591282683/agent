# 文档入库模块：把 data/docs 里的 md/txt 文档「切块 → 向量化 → 存进 ChromaDB」
#
# RAG 的第一半流程就在这个文件：
#   原始文档 ──切块──> 一个个小片段(chunk) ──embedding──> 一串数字(向量) ──存入──> 向量数据库
#
# 增量入库的核心思路：
#   给每个文件算一个「内容指纹」（MD5 哈希值）。每次同步时对比指纹：
#   - 指纹没变  → 文件没被修改过，跳过（这就是"不用重跑"的原因）
#   - 指纹变了  → 删掉该文件的旧片段，重新切块入库
#   - 文件被删了 → 顺手把库里残留的旧片段清掉

import hashlib  # 计算 MD5 哈希（指纹）
import re       # 正则表达式，用来清理文本
from pathlib import Path

from app.base import answer_cache  # 知识库内容变化时让 LLM 响应缓存失效
from app.base.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    DEFAULT_EMBEDDING_MODEL,
    DOCS_DIR,
    EMBEDDING_MODEL,
)
from app.knowledge import bm25_index
from app.knowledge.store import collection, write_lock


# 句子切分正则：遇到中文句末标点（。！？；）或英文句末标点（!?;）就断一句
# findall 会把标点留在句子末尾（比如 "你好。" 是一个单元）
# 注意：英文句号 . 故意【不】作为断句点——它会误伤版本号/小数（如 3.10、v1.5）；
# 英文长句会因缺乏断点而走超长兜底逻辑，个人笔记类文档以中文为主，影响很小
_SENTENCE_RE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]|[^。！？!?；;\n]+")


def _split_sentences(text: str) -> list[str]:
    """把文本按句子边界切分成一个个「句子单元」。

    原则：句子是语义上最小的完整单位，块永远在句子边界处开合，
    而**不会把一个句子从中间切断**（超长句子例外，见 _chunk_text 的兜底逻辑）。
    """
    return _SENTENCE_RE.findall(text)


def _sub_split_long(sentence: str, size: int) -> list[str]:
    """兜底：超长句子（比如一行几千字的表格/代码，没有任何标点）
    按 size 定长切，否则会无限撑大chunk。普通文档几乎不会走到这里。"""
    pieces = []
    for i in range(0, len(sentence), size):
        if piece := sentence[i : i + size].strip():
            pieces.append(piece)
    return pieces


def _chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """句子级切分：把文本按句子打包，目标块大小约 size 字符（不要求刚好），
    相邻块之间按「句子」重叠约 overlap 字符。

    新策略（对比旧的固定字符滑窗）：
      旧做法 text[start:start+size] 可能从句子/词中间切断；
      现在永远在句子边界处开刀，语义更完整，检索和回答质量更好。

    「约等于」的含义：
      按句子打包：装下一个句子不会超 size 太多（最多超一个句长），
      装不下就封口。所以块大小会在 size 附近浮动，不必刚好 500。

    重叠的实现：
      封口时把当前块末尾、合计约 overlap 字符的句子带到下一块开头，
      等价于旧方案的字符重叠，但重叠处总是完整句子。
    """
    text = re.sub(r"\n{3,}", "\n\n", text.strip())  # 压缩多余空行

    # 第 1 步：切句子；超长句子先兜底切成小块，作为"伪句子"参与打包
    units = []
    for sentence in _split_sentences(text):
        s = sentence.strip()
        if not s:
            continue
        units.extend([p for p in _sub_split_long(s, size)] if len(s) > size else [s])

    # 第 2 步：把句子打包成块（贪心：尽量装满到约 size 再封口）
    chunks: list[str] = []
    cur: list[str] = []        # 当前块里的句子
    cur_len = 0                # 当前块的字符数
    tail: list[str] = []  # 重叠尾：上一块末尾的句子，要带到下一块开头

    for u in units:
        if cur and cur_len + len(u) > size:
            # 装不下了 → 封当前块，并按 overlap 收集重叠尾
            chunks.append("".join(cur))
            tail, t_len = [], 0
            for s in reversed(cur):          # 从块尾往前捞句子
                if t_len + len(s) > overlap:
                    break
                tail.insert(0, s)
                t_len += len(s)
            cur, cur_len = [*tail], t_len    # 新块从重叠句开始
        cur.append(u)
        cur_len += len(u)

    if cur:
        chunks.append("".join(cur).strip())
    return [c for c in chunks if c]


def _file_meta(path: Path) -> dict:
    """计算文件的指纹：内容 MD5 哈希 + 修改时间。用来判断文件是否变化过。"""
    raw = path.read_bytes()  # 按二进制读，与编码无关，算指纹最可靠
    return {"hash": hashlib.md5(raw).hexdigest(), "mtime": str(int(path.stat().st_mtime))}


def _existing_meta(path: Path) -> dict | None:
    """去向量库里查一下这个文件之前入库时记录的指纹。

    查询方式：Chroma 支持 where 条件过滤，按 source（文件完整路径）字段筛选。
    如果这个文件没入库过，返回 None。
    """
    results = collection.get(where={"source": str(path)}, include=["metadatas"])
    if not results["ids"]:
        return None  # 库里没有该文件的记录
    metas = results["metadatas"]
    # 只需要第一条的指纹即可（同一文件的所有 chunk 指纹都一样）
    return {"hash": metas[0].get("hash"), "mtime": metas[0].get("mtime")}


def ingest_file(path: Path, embed_fn) -> int:
    """增量入库单个文件。返回写入了几个 chunk；返回 -1 表示文件没变化、跳过了。

    参数 embed_fn：一个「文本列表 -> 向量列表」的函数（见 app/embeddings.py）

    并发说明：全程持 write_lock（共享 store 提供的模块级写锁）。
    "查指纹 → 删旧块 → 写新块"是三步操作，Chroma 单条写命令内部有锁，
    但这三步合在一起没有保护；Gradio 不同事件跑在不同线程，
    两个人同时点"同步"就会互相踩，所以让整个写路径串行执行。

    BM25 索引同步维护：删旧块/写新块的同时调用 bm25_index 的增删
    （仍在同一把 write_lock 内，保证「向量库 + 关键词索引」两份数据一致变化）。
    """
    with write_lock:
        meta = _file_meta(path)      # 当前文件的指纹
        old = _existing_meta(path)   # 上次入库时记录的指纹

        # 关键的增量判断：指纹一致 = 内容没变 = 跳过
        if old and old.get("hash") == meta["hash"]:
            return -1

        # 内容变了或首次入库：先把该文件的旧片段全部删掉（首次入库时本来就是空）
        if old:
            collection.delete(where={"source": str(path)})
            bm25_index.remove_file(str(path))  # 关键词索引同步清掉该文件的旧片段

        text = path.read_text(encoding="utf-8", errors="ignore")  # errors=ignore 防止个别乱码字符导致崩溃
        chunks = _chunk_text(text)
        if not chunks:
            if old:
                # 文件变空了：旧片段已删，缓存里可能还引用着已删内容，立即失效
                answer_cache.invalidate()
            return 0  # 空文件

        # 生成每个 chunk 的唯一 ID：文件hash前8位-序号
        ids = [f"{meta['hash'][:8]}-{i}" for i in range(len(chunks))]
        # 元数据记录来源信息，方便之后「带引用」和按文件删除/过滤
        metadatas = [{
            "source": str(path),       # 文件完整路径（唯一标识）
            "filename": path.name,     # 文件名（展示用）
            "chunk_index": i,          # 这是该文件的第几块
            "total_chunks": len(chunks),
            "embedding_model": EMBEDDING_MODEL,  # 生成向量的模型名——换模型时靠它识别旧库
            **meta,                    # 把 hash/mtime 也存进来
        } for i in range(len(chunks))]
        # add 是批量写入：ids 唯一标识、documents 原文、metadatas 元数据、embeddings 向量
        collection.add(ids=ids, documents=chunks, metadatas=metadatas, embeddings=embed_fn(chunks))
        # 关键词索引同步加入新片段（原文分词入倒排表，见 bm25_index.py）
        bm25_index.add_chunks(ids, chunks, metadatas)
        # 知识库内容变了：旧答案（含引用片段）全部失效（版本号 +1 + 清旧命名空间）
        answer_cache.invalidate()
        return len(chunks)


# 一致性校验用的抽样条数。判断「有没有别的模型混进来」不需要全量扫描，
# 取前 N 条元数据即可——Chroma 的 get(limit=...) 很轻量，几万条数据也能秒级完成，
# 避免全量拉取 metadata 造成内存压力。
_CHECK_SAMPLE = 100


def check_embedding_consistency() -> tuple[bool, list[str]]:
    """校验向量库里已有片段的 embedding 模型与当前配置是否一致。

    返回 (是否阻止启动, 问题列表)；问题列表为空 = 完全正常。
    为什么必须有这道校验？
      换 embedding 模型后向量空间不兼容，旧向量会静默失效——检索不报错，
      只是"答非所问"，极难排查。如果不拦，启动时的增量同步还会把新文件的
      向量写进旧空间，越写越乱。所以在任何写入【之前】先确认模型一致。

    返回值的两种「问题」：
      - 警告（不阻止启动）：库里全是老版本数据（没有 embedding_model 字段），
        且当前配置仍是默认模型——历史数据就是用默认模型建的，假定兼容，
        但提示用户可清库重建以求彻底放心。
      - 硬错误（阻止启动）：① 明确记录过是别的模型；② 老数据但当前配置已换成
        非默认模型。两种都意味着向量空间不兼容，继续写入只会污染数据，
        必须清空 data/chroma 后重建。
    """
    metas = collection.get(limit=_CHECK_SAMPLE, include=["metadatas"])["metadatas"]
    if not metas:
        return False, []  # 空库：还没有历史数据，首次入库自然用当前模型
    models = {m.get("embedding_model") for m in metas}
    if models == {None}:
        # 全是旧版本入库的数据：没有 embedding_model 字段，无法直接确认来源。
        # 历史版本只用过默认模型（DEFAULT_EMBEDDING_MODEL），所以：
        #   - 当前配置仍是默认模型 → 假定兼容，仅告警（可清库重建求彻底放心）；
        #   - 当前配置已换成别的模型 → 旧数据（默认模型建的）与新配置必然不兼容，
        #     必须当成硬错误拦下，否则增量同步会把新向量写进旧空间、污染全库。
        if EMBEDDING_MODEL == DEFAULT_EMBEDDING_MODEL:
            return False, [
                f"向量库里是旧版本数据（没有 embedding_model 字段），已假定与默认模型 "
                f"「{EMBEDDING_MODEL}」兼容。若想彻底放心，可清空 data/chroma 目录后重建。"
            ]
        return True, [
            f"向量库是旧版本数据（无 embedding_model 字段，历史均用默认模型创建），"
            f"当前配置已改为「{EMBEDDING_MODEL}」，两者向量空间不兼容！"
            "请清空 data/chroma 目录后重新同步，否则检索结果不可信。"
        ]
    models.discard(None)
    if models != {EMBEDDING_MODEL}:
        return True, [
            f"向量库由模型 {models} 创建，当前配置为「{EMBEDDING_MODEL}」，"
            "两者向量空间不兼容！请清空 data/chroma 目录后重新同步，否则检索结果不可信。"
        ]
    return False, []


def sync_docs(embed_fn) -> dict:
    """扫描整个 docs 目录做一次增量同步，返回本次操作的统计结果。

    做三件事：
    1. 处理目录里的每个 md/txt 文件（没变跳过、变了更新）
    2. 发现库里记录的某文件已不存在于目录中 → 删掉它的旧片段
    3. 返回统计信息给界面展示

    参数 embed_fn：同上，由 embeddings.py 提供
    """
    DOCS_DIR.mkdir(parents=True, exist_ok=True)  # 目录不存在就创建
    added, skipped, removed = 0, 0, 0

    # rglob("*") 递归遍历所有子目录，只保留 md/txt 文件（不区分大小写）
    current = {p for p in DOCS_DIR.rglob("*") if p.is_file() and p.suffix.lower() in {".md", ".txt"}}

    # 库里目前记录了哪些文件的来源路径
    stored_sources = {m["source"] for m in collection.get(include=["metadatas"])["metadatas"]}

    # 1. 逐个文件增量入库
    for path in current:
        n = ingest_file(path, embed_fn)
        if n < 0:
            skipped += 1  # -1 表示没变化
        else:
            added += n    # 新写的 chunk 数

    # 2. 清理已删除文件的残留数据：目录里没有，但库里有
    # （delete 也是写操作，同样持写锁，避免和并发触发的另一次同步/检索互相干扰）
    cleaned = set()
    for src in stored_sources:
        if Path(src) not in current:
            with write_lock:
                collection.delete(where={"source": src})
                bm25_index.remove_file(src)  # 关键词索引同步清掉残留片段
            cleaned.add(src)
    if cleaned:
        # 有文件被清理：旧答案缓存可能引用已删文档，统一失效一次（不逐个文件做）
        answer_cache.invalidate()

    # 返回统计信息（供界面/启动日志显示）
    return {"new_chunks": added, "skipped_files": skipped, "removed_sources": len(cleaned)}
