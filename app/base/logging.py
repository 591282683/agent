# 日志模块：给整个项目提供「运行日志」和「问答使用记录」两类输出
#
# 为什么需要它（项目原先到处是 print）：
#   print 只能看终端、不能留存。服务跑起来后，没法回查"昨天某个问题
#   用了多少 token、耗时多久、当时检索到几段"。生产系统里「可观测性」
#   是底线——出问题第一步永远是翻日志。
#
# 两类输出：
#   1. 运行日志 data/logs/app.log：标准库 logging，终端也照常显示；
#   2. 使用记录 data/logs/usage.jsonl：每行一条 JSON，记录每次问答 /
#      LLM 调用的 token 用量与耗时，方便按天统计成本，也可喂给分析工具。
#
# 本文件属于 base 层：只做「写日志」这件基础设施的事，不含业务逻辑。

import json
import logging
from logging.handlers import RotatingFileHandler

from app.base.config import APP_LOG_FILE, USAGE_LOG_FILE

_configured = False  # 模块级标记，防止 setup_logging 被重复调用


def setup_logging() -> None:
    """配置根日志器：终端 + 文件（app.log，1MB 自动滚动，保留最近 3 份）。

    为什么不用一个巨无霸文件：日志会无限增长撑爆磁盘；按大小滚动后
    磁盘占用有上界（约 4MB），排查问题也能找到最近的记录。
    """
    global _configured
    if _configured:  # 重复配置会叠 handler，导致一行日志打两遍，这里防一下
        return
    _configured = True

    APP_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)  # 首次运行目录还不存在，先建

    # 配根 logger，子模块用 logging.getLogger("app.xxx") 自动继承输出
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    # ① 终端输出（和原来 print 一样看得见）
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)

    # ② 文件输出：超过 1MB 自动滚动，保留最近 3 份
    file_handler = RotatingFileHandler(
        APP_LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)


def log_usage(record: dict) -> None:
    """往 usage.jsonl 追加一条使用记录（每行一个 JSON 对象）。

    用途：统计每次问答/LLM 调用的 token 用量、耗时、重试次数等，
    是成本核算和问题排查的依据（例如查"哪次提问检索效果差"）。

    注意：文件写失败（磁盘满、权限等）不能影响主流程——这里是
    「附加步骤」，失败只记一条日志警告，绝不抛给上层。
    """
    try:
        USAGE_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        # 追加写 + 即时 flush：进程崩溃/重启也不丢最近一条记录
        with open(USAGE_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
    except Exception as e:  # 记录失败不影响主流程（外部边界容错）
        logging.getLogger("app.base.logging").warning("写使用日志失败：%s", e)
