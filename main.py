# 项目入口：`python main.py` 就从这里的 main() 开始执行
#
# 启动流程一共四步：
#  0. 配置日志（终端 + data/logs/app.log 文件）
#  1. 校验向量库 embedding 模型与配置一致（不一致则拒绝启动，防止混库静默损坏）
#  2. 增量同步知识库（把 data/docs 的 md/txt 更新进向量库，没变的自动跳过）
#  3. 启动 Gradio 网页界面，浏览器访问 http://localhost:7860

import logging


def main():
    # 第 0 步：配置日志（终端 + data/logs/app.log），后面的 info 同时写进文件和终端
    from app.base.logging import setup_logging

    setup_logging()
    logger = logging.getLogger("app.main")

    # 第 1 步：校验向量库的 embedding 模型与当前配置是否一致（防换模型后混库静默损坏）
    from app.knowledge.ingest import check_embedding_consistency

    block, problems = check_embedding_consistency()
    if problems:
        logger.info("知识库校验：" + "；".join(problems))
    if block:
        # 模型不兼容是硬错误：继续同步会把新向量写进旧空间、污染整个库，直接拒绝启动
        logger.error("知识库校验：已阻止启动。请按上方提示处理（清空 data/chroma 后重跑 main.py 重建）。")
        return

    # 第 2 步：启动时自动增量同步（延迟导入放在函数里，避免一 import 就加载模型）
    from app.base.embeddings import get_embed_fn
    from app.knowledge.ingest import sync_docs

    stat = sync_docs(get_embed_fn())
    logger.info(
        "知识库同步完成：新增 %s 个片段，跳过 %s 个未变化文件，移除 %s 个已删除文件",
        stat["new_chunks"],
        stat["skipped_files"],
        stat["removed_sources"],
    )

    # 第 2.5 步：构建 BM25 关键词索引（混合检索的关键词路）。
    # 启动后全量建一次；之后入库/删除时由 ingest 增量维护。
    # 放在同步之后：同步刚写完的片段一并进索引。
    from app.base.config import BM25_ENABLED
    from app.knowledge.bm25_index import ensure_built

    if BM25_ENABLED:
        ensure_built()

    # 第 3 步：启动网页界面（会一直运行直到按 Ctrl+C）
    from app.application.ui import launch
    launch()


# 只有直接运行本文件（python main.py）才会启动；
# 别的文件 import main 不会自动执行，这是 Python 的标准写法
if __name__ == "__main__":
    main()
