# 每日 token 配额器（quota）：成本控制的「跳闸开关」
#
# 本文件在整条链路中的位置：base 层基础设施（与 ratelimit/sessions 同级）。
# 记账（usage 文件）只是电表，配额是跳闸——只有电表没有跳闸，
# 脚本失控/恶意刷量时钱照样哗哗流。chain.py 在入口护栏之后查配额，
# 超限直接拒答，一次 LLM 调用都不发起（越早拦截越便宜）。
#
# 配额粒度：按用户分桶（与限流器同一粒度）。用户 = 用户名/IP（双出口传入），
# 脚本直调不带 user 的调用统一计入 anonymous 桶。为什么按用户而不是全局：
# 配额的语义是「每个用户的用量上限」——一个用户用超不该把别人的额度吃光。
#
# 设计要点（参考 LiteLLM「查后结算」的简化版）：
#   1. 事实源 = 当天的 usage_YYYY-MM-DD.jsonl 文件：每次检查/累加前先看
#      日期有没有翻篇，翻篇了就从当天文件重建该用户的已用量（复用项目里
#      「事实源 + 派生缓存」的既有模式，如 BM25 索引之于 ChromaDB）。
#      这样进程重启不丢账，也保证账目与记账日志永远一致。
#   2. 内存计数器：每个用户首次检查时从当天文件重建，之后在内存里累加——
#      不能每次 LLM 调用都扫一遍文件（问答高峰时文件有几千行）。
#      按用户结算依赖 llm_sync/llm_stream 记录带 user 字段（chain 写入），
#      按天重建时直接按 user 过滤累加即可。
#   3. 故障语义：配额器自身出错（文件损坏等）fail-open 放行 + 告警日志
#      ——与 log_usage「记录失败不影响主流程」同一哲学；而超限拒绝是
#      fail-closed（宁可错杀请求也不超预算）。两者的取舍方向不同：
#      前者是「基础设施坏了别拖垮业务」，后者是「止损必须真的止得住」。

import json
import logging
import threading
from datetime import date

from app.base.config import DAILY_TOKEN_QUOTA
from app.base.logging import usage_file_for

logger = logging.getLogger("app.base.quota")

# 内存计数器：用户标识 -> {"day": 当天日期, "used": 该用户当日已消耗 token 数}
# 加锁：ui/api 双出口并发提问时会同时读写，防竞态
_lock = threading.Lock()
_state: dict[str, dict] = {}

# 不带 user 的调用（脚本直调/评估脚本）统一计入这个桶
ANONYMOUS_KEY = "anonymous"

# 只统计这两类记录：它们是真正消耗 LLM token 的调用（且都带 user 字段）
_TOKEN_KINDS = ("llm_sync", "llm_stream")


def _bucket_key(user: str | None) -> str:
    """把调用方传入的 user 归一化成配额桶的 key（None → anonymous）。"""
    return user or ANONYMOUS_KEY


def _rebuild_used(day: date, user_key: str) -> int:
    """从某天的 usage 文件重建「某用户当天已消耗 token 总数」。

    只累加 llm_sync/llm_stream 里 user 匹配的记录；单行 JSON 损坏跳过
    （半行写入在追加式日志里是正常现象，不能让一行坏数据炸掉配额器）。
    历史记录没有 user 字段的（老版本数据）视为 anonymous。
    """
    total = 0
    path = usage_file_for(day)
    if not path.exists():
        return 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("kind") in _TOKEN_KINDS and _bucket_key(rec.get("user")) == user_key:
                total += rec.get("total_tokens") or 0
    return total


def _refresh_if_new_day(state: dict, day: date, user_key: str) -> None:
    """日期翻篇时重置该用户计数器并从新一天的文件重建（须持 _lock 调用）。"""
    if state["day"] != day:
        state["day"] = day
        state["used"] = _rebuild_used(day, user_key)


def quota_allow(user: str | None = None) -> bool:
    """某用户当日 token 用量是否还在配额内（True = 放行）。

    DAILY_TOKEN_QUOTA <= 0 视为不限额（默认，只记账不拦人）。
    任何内部异常都 fail-open 放行并告警——配额是省钱手段，
    不能反过来变成「配额器一坏全站不可用」。
    """
    if DAILY_TOKEN_QUOTA <= 0:
        return True
    user_key = _bucket_key(user)
    try:
        today = date.today()
        with _lock:
            state = _state.setdefault(user_key, {"day": None, "used": 0})
            _refresh_if_new_day(state, today, user_key)
            allowed = state["used"] < DAILY_TOKEN_QUOTA
        if not allowed:
            logger.warning(
                "[quota] 用户 %s 当日 token 配额已用尽（%d/%d），本次提问将被拒绝",
                user_key, state["used"], DAILY_TOKEN_QUOTA,
            )
        return allowed
    except Exception as e:  # fail-open：配额器故障不放大火力拦截，只告警
        logger.warning("[quota] 配额检查失败，临时放行：%s", e)
        return True


def quota_add(total_tokens: int, user: str | None = None) -> None:
    """结算：把一次 LLM 调用实际消耗的 token 记入该用户当日累计（查后结算）。

    由 chain.py 在每次 LLM 调用拿到 usage 后调用（user 与该次调用的提问者
    一致）。为何是「查后结算」而不是「预扣」：预扣需要预估本次会花多少、
    答完再退差额，复杂且不准；查后结算最坏情况只超出「一次回答」的量，
    对每日配额足够。失败只告警：记账是附加步骤，不能影响正在进行的回答。
    """
    if DAILY_TOKEN_QUOTA <= 0 or total_tokens <= 0:
        return
    user_key = _bucket_key(user)
    try:
        today = date.today()
        with _lock:
            state = _state.setdefault(user_key, {"day": None, "used": 0})
            _refresh_if_new_day(state, today, user_key)
            state["used"] += total_tokens
    except Exception as e:
        logger.warning("[quota] 用量结算失败：%s", e)
