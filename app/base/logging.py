# 日志模块：给整个项目提供「运行日志」和「问答使用记录」两类输出
#
# 为什么需要它（项目原先到处是 print）：
#   print 只能看终端、不能留存。服务跑起来后，没法回查"昨天某个问题
#   用了多少 token、耗时多久、当时检索到几段"。生产系统里「可观测性」
#   是底线——出问题第一步永远是翻日志。
#
# 两类输出：
#   1. 运行日志 data/logs/app.log：标准库 logging，终端也照常显示；
#   2. 使用记录 data/logs/usage_YYYY-MM-DD.jsonl：按天一个文件，每行一条
#      JSON，记录每次问答 / LLM 调用的 token 用量与耗时，方便按天统计成本，
#      也可喂给分析工具。旧版单文件 usage.jsonl 保留为历史数据，不再写入。
#
# usage 记录的字段约定（所有 kind 共同遵守，改约定必须同步 quota.py 和
# scripts/report_usage.py 的解析逻辑）：
#   公共字段：kind（记录类型）、ts（写入时刻 ISO 格式）、trace_id（一次
#     问答的串联键）、user（提问者用户名/IP；脚本直调不带 user 时为 null，
#     配额按 anonymous 桶归集）；
#   业务字段按 kind 扩展：
#     llm_sync / llm_stream —— model、prompt_tokens、prompt_cache_hit_tokens
#       （输入命中缓存的部分，与未命中相加=prompt_tokens，三段计价用）、
#       completion_tokens、total_tokens、cost_usd（三段计价：命中×命中价 +
#       未命中×未命中价 + 输出×输出价；缺单价记 null）、latency_s、retries、
#       user（按用户配额结算与重建当日用量靠它过滤）；
#     qa               —— question、mode、tool_rounds、hits、user；
#     guardrail_blocked —— reason、question（截断前 100 字符）、user；
#     quota_blocked     —— user（当日 token 已超配额）；
#     llm_fallback      —— from、to（下一备用模型，链尾为 null）、error；
#     cache_hit         —— level（exact 精确层 / semantic 语义层）、question
#       （独立改写后的缓存 key，截断留痕）、saved_tokens（本次省下的 token）、
#       saved_cost_usd（省下的美元成本，缺单价 null）、model、user、
#       similarity（仅 semantic：与命中条目的余弦相似度）；
#     cache_verify      —— 语义候选命中前校验留痕：question（本次标准问句，截断）、
#       cached_question（缓存条目标准问句，截断）、verdict（yes 放行 / no 判定不等价 /
#       invalid 输出不合规 / error 调用失败 / rule_reject 规则守卫拦下）、accepted
#       （是否放行回放）、similarity（rule_reject 时的候选余弦）、conflicts（仅
#       rule_reject：冲突槽位名列表）、user；校验调用本身的 token 用量仍记
#       llm_sync（并 quota_add 计入每日配额，不因校验绕过配额）。
#
# 本文件属于 base 层：只做「写日志」这件基础设施的事，不含业务逻辑。

import json
import logging
from datetime import date, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.base.config import APP_LOG_FILE, USAGE_LOG_DIR

_configured = False  # 模块级标记，防止 setup_logging 被重复调用


def usage_file_for(day: date) -> Path:
    """返回某一天对应的 usage 文件路径：data/logs/usage_YYYY-MM-DD.jsonl。

    单独拆出函数是因为它有两个调用方：log_usage 写当天的文件，
    quota.py（配额器）和 report_usage.py 要按天读文件统计——
    文件名规则只在这一处定义，改格式不会出现读写双方对不上的事故。
    """
    return USAGE_LOG_DIR / f"usage_{day.isoformat()}.jsonl"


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
    """往当天的 usage_YYYY-MM-DD.jsonl 追加一条使用记录（每行一个 JSON）。

    用途：统计每次问答/LLM 调用的 token 用量、耗时、成本、重试次数等，
    是成本核算、配额结算和问题排查的依据。

    统一补公共字段：没有 ts 的记录自动补写入时刻（ISO 格式）——调用方
    不用各自传时间，也能保证字段一致；调用方显式传了 ts 则尊重它。

    注意：文件写失败（磁盘满、权限等）不能影响主流程——这里是
    「附加步骤」，失败只记一条日志警告，绝不抛给上层。
    """
    try:
        record.setdefault("ts", datetime.now().isoformat(timespec="seconds"))
        with open(usage_file_for(date.today()), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
    except Exception as e:  # 记录失败不影响主流程（外部边界容错）
        logging.getLogger("app.base.logging").warning("写使用日志失败：%s", e)
