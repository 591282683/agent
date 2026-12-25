# LLM 响应缓存（answer_cache）：同一问题再问 / 换个说法问，直接回放上次的答案
#
# 本文件在整条链路中的位置：base 层基础设施（与 ratelimit/quota 同级），
# 只提供「查 / 存 / 失效」三件事，不含业务逻辑。chain.py 在护栏+配额之后、
# 调 run_agent 之前查缓存，命中直接回放（零 LLM 调用）；正常回答完成后写缓存。
#
# 两层缓存（key 都是「独立问题改写」后的标准问句，见 chain.py）：
#   L1 精确层：规范化文本（小写 + 压空白）的完整 sha256 直接当条目 id，
#     entries 里存在同 id 条目即命中，完全一致才命中；
#   L2 语义层：把问句本地向量化，和已缓存条目逐个算余弦相似度，最高且
#     ≥ SEMANTIC_CACHE_THRESHOLD 才算「候选」；候选还要过「二次校验」才命中：
#       ① 规则守卫（本模块，确定性零成本）：比对两段标准问句的约束槽位
#          （时间/频率粒度、数字、单位、否定、动作方向、实体、数量限定词），
#          有冲突直接拒绝（如「每天最多问多少」vs「每分钟最多问多少」）；
#       ② LLM 等价判定（回调 verify_fn，由 application 层 chain.py 注入）：
#          规则不冲突时再判「是不是同一个提问意图」，只认明确 YES；
#       任一关不通过 / 回调缺失 / 调用失败或输出不合规 → fail-closed 按未命中
#       （宁可多跑一次 Agent，也不能把「每天」的问题回放成「每小时」的答案）。
#       开关 SEMANTIC_CACHE_VERIFY_ENABLED（默认开；关掉回到只按阈值的旧行为）。
#       注：这里不 import 上层 LLM 客户端——靠调用方注入回调，依赖方向保持
#       application → base。
#
# Redis 数据结构（key 均带 answer_cache 前缀，与限流/配额的 key 互不干扰）：
#   answer_cache:kbver                  STRING  知识库数据版本号（写入/删除时 INCR）
#   answer_cache:namespaces             SET     当前登记过的命名空间（失效时按它逐个清理）
#   <ns> = answer_cache:{版本}:{embedding模型名}
#     <ns>:entries   HASH   问句 sha256 -> JSON（answer/hits/usage/model/question…）
#     <ns>:vecs      HASH   问句 sha256 -> float32 向量（base64），L2 语义层用
#     <ns>:index     ZSET   问句 sha256（score = 最近访问时间戳），LRU 淘汰用
#
# 为什么用完整 sha256 直接当条目 id、不再单设 entry_id 和 :exact 映射表：
#   条目 id 的作用是「同一个问题只留一份答案」，而规范化问句的完整 sha256 本身
#   就唯一标识这个问题：64 位十六进制摘要碰撞概率可忽略（sha1 且截取前 16 位
#   会显著抬高碰撞风险——两条不同问题撞成同一 id 就会互相覆盖答案）。于是
#   entries / vecs / index 三处都用同一个 sha256 当成员名，L1 直接
#   HGET entries <sha256> 取条目，省掉「哈希 → 条目 id」这层目录。
#
# 为什么命名空间带版本号和模型名：
#   - 版本号：知识库变了，旧答案可能引用已删/已改的文档——失效直接 INCR 版本号，
#     新请求自动落到新命名空间（旧 key 不用逐条找），同时按登记表主动 DEL 旧
#     命名空间（回收内存），TTL 只是兜底；
#   - 模型名：换 embedding 模型后向量空间不兼容，照旧向量算相似度会乱命中。
#
# 为什么用 ZSET 做 LRU：命中时把该条目 score 刷新为当前时间（「最近访问」），
# 写入超 ANSWER_CACHE_MAX_ENTRIES 时反复 ZPOPMIN 摘掉最久没被访问的条目，
# 并级联删除它在 entries/vecs 里的数据，容量有上界。
#
# 故障语义：
#   - Redis 不可用/超时：纯 fail-open——查按未命中、写直接跳过，只打 warning
#     告警（与限流器同一哲学：缓存是省钱的附加步骤，不能拖垮问答）；
#   - L2 语义候选的二次校验：纯 fail-closed——判定缺失/判 NO/异常/输出不合规
#     都按未命中走正常问答（缓存可能答错时，安全方向是「不命中」）。

import array  # 存向量：float32 紧凑字节序列
import base64
import hashlib
import json
import logging
import re
import time

import redis  # Redis 客户端（与 ratelimit.py 同一依赖）

from app.base.config import (
    ANSWER_CACHE_MAX_ENTRIES,
    ANSWER_CACHE_TTL_SECONDS,
    EMBEDDING_MODEL,
    REDIS_TIMEOUT_SECONDS,
    REDIS_URL,
    SEMANTIC_CACHE_ENABLED,
    SEMANTIC_CACHE_THRESHOLD,
    SEMANTIC_CACHE_VERIFY_ENABLED,
)

logger = logging.getLogger("app.base.answer_cache")

# 模块级客户端：from_url 只解析地址、不在导入时连接（第一次发命令才建连接）
_redis = redis.Redis.from_url(
    REDIS_URL,
    socket_connect_timeout=REDIS_TIMEOUT_SECONDS,
    socket_timeout=REDIS_TIMEOUT_SECONDS,
)

_VER_KEY = "answer_cache:kbver"  # 全局数据版本号
_NAMESPACES_KEY = "answer_cache:namespaces"  # 已登记命名空间的集合（失效清理用）
# 每个命名空间固定这 3 个后缀（定义在一处，清理/续期都按它遍历）
_NS_SUFFIXES = (":entries", ":vecs", ":index")
# 向量持久化元素类型：float32（与 embedding 输出精度足够，比 float64 省一半内存）
_VEC_DTYPE = "f"


def normalize_question(text: str) -> str:
    """规范化问题文本（L1 精确层的比较口径）：压空白 + 去首尾 + 转小写。

    为什么只做这些：再激进（如去标点）容易把语义不同的短句弄成同一个 key；
    标点差异/啰嗦问法交给「独立问题改写」在更前面收敛。
    """
    return re.sub(r"\s+", " ", text).strip().lower()


def _question_hash(norm: str) -> str:
    """规范化问句的完整 sha256（64 位十六进制），直接当条目 id。

    为什么用 sha256 且不截取：条目 id 就是「同一问题的身份」，截取（如取前
    16 位）会显著抬高碰撞概率——撞了就会让两条不同问题互相覆盖答案；
    完整摘要够长，可预见规模下碰撞概率可忽略，也因此不再需要单独的
    entry_id 映射层，问句哈希本身就是条目 id。
    """
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _current_namespace() -> str:
    """取当前数据版本对应的命名空间字符串：answer_cache:{版本}:{embedding模型名}。

    版本 key 不存在（首次使用/被清）视为版本 0。
    """
    ver = _redis.get(_VER_KEY)
    ver_str = ver.decode() if ver is not None else "0"
    return f"answer_cache:{ver_str}:{EMBEDDING_MODEL}"


def _encode_vector(vector: list[float]) -> bytes:
    """把浮点列表编码成 base64 字符串（bytes）：存进 Redis HASH 的紧凑表示。"""
    return base64.b64encode(array.array(_VEC_DTYPE, vector).tobytes())


def _decode_vector(blob: bytes) -> array.array:
    """把 _encode_vector 的产物还原成 float 数组（逐个元素可迭代算点积）。"""
    vec = array.array(_VEC_DTYPE)
    vec.frombytes(base64.b64decode(blob))
    return vec


def _load_entry(ns: str, entry_hash: str) -> dict | None:
    """按问句 sha256 读出完整条目（JSON 反序列化）；读不到/损坏返回 None。"""
    raw = _redis.hget(f"{ns}:entries", entry_hash)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None  # 损坏条目当不存在（会被 LRU 自然淘汰）


def _touch(ns: str, entry_hash: str) -> None:
    """命中后刷新「最近访问时间」并续 TTL：LRU 的「用过的排到最新」。"""
    pipe = _redis.pipeline()
    pipe.zadd(f"{ns}:index", {entry_hash: time.time()})
    for suffix in _NS_SUFFIXES:
        pipe.expire(f"{ns}{suffix}", ANSWER_CACHE_TTL_SECONDS)
    pipe.execute()


def _semantic_match(ns: str, norm: str, embed_fn) -> tuple[str, float] | None:
    """L2 语义层：向量化问句，与已缓存条目逐个算余弦相似度，返回最佳命中。

    embed_fn 产出的向量已是归一化（单位长度），所以点积即余弦相似度。
    最优分低于 SEMANTIC_CACHE_THRESHOLD 返回 None（宁可未命中也不答错）。
    """
    raw_vecs = _redis.hgetall(f"{ns}:vecs")
    if not raw_vecs:
        return None
    query_vec = embed_fn([norm])[0]
    best_hash, best_sim = None, -1.0
    for entry_hash, blob in raw_vecs.items():
        cached_vec = _decode_vector(blob)
        sim = sum(a * b for a, b in zip(query_vec, cached_vec))
        if sim > best_sim:
            best_hash, best_sim = entry_hash.decode(), sim
    if best_hash is not None and best_sim >= SEMANTIC_CACHE_THRESHOLD:
        return best_hash, best_sim
    return None


# ---------- L2 二次校验第一关：确定性规则守卫（零成本，不调 LLM） ----------
# 为什么要有它：向量相似只说明「说法像」不保证「意图一样」——「每天」vs「每分钟」、
# 「启用」vs「关闭」、「embedding」vs「LLM」往往只差一个词却余弦很高。规则守卫
# 先把显式约束冲突的候选拦下（确定、零成本、可单测），不冲突的才交给 LLM 等价判定。
#
# 比较口径（为了不误杀合法同义改写）：
#   - 时间粒度是核心约束（按天/按分钟限额完全不同），按集合严格比较（含单方缺失）；
#   - 其余槽位只有「双方都出现了该槽位且取值不同」才算冲突——单方没提到该约束
#     时无法断言意图不同（如「怎么切换大模型」vs「更换 LLM 模型的配置方法」），
#     放行交给 LLM 判定；
#   - 槽位词表集中定义在这里，新增约束只需往对应词表加一条模式。

_TIME_GRANULARITY_RE = {
    "second": re.compile(r"每秒|每一秒|按秒|秒"),
    "minute": re.compile(r"每分钟|每一分钟|按分钟|分钟"),
    "hour": re.compile(r"每小时|每一小时|按小时|小时|钟头"),
    "day": re.compile(r"每天|每日|按天|一天|每一天"),
    "week": re.compile(r"每周|每星期|按周|一周|一星期|礼拜"),
    "month": re.compile(r"每月|按月|一个月|每一个月"),
    "year": re.compile(r"每年|按年|一年|每一年"),
}
_UNIT_RE = {
    "token": re.compile(r"token"),
    "char": re.compile(r"字符|字数|个字"),
    "byte": re.compile(r"字节|byte"),
    "kb": re.compile(r"(?<![a-z])kb(?![a-z])"),
    "mb": re.compile(r"(?<![a-z])mb(?![a-z])"),
    "gb": re.compile(r"(?<![a-z])gb(?![a-z])"),
    "percent": re.compile(r"%|百分之|百分比"),
    "currency": re.compile(r"美元|美金|人民币|块钱|rmb|\d+\s*元"),
}
_NEGATION_RE = {
    # 同义否定合并成同一类（「不可用」「不能」「无法」都算 cannot），
    # 防止合法同义改写因为措辞不同被误判为否定冲突
    "deny": re.compile(r"不支持|不允许|禁止|严禁"),
    "cannot": re.compile(r"不能|不可用|不可|不行|无法|不会|不要"),
    "unnecessary": re.compile(r"无需|不用|不必"),
    # 「没有限制」表示不限（不是否定），所以从「没有/没」里挖掉，避免同义误杀
    "absent": re.compile(r"没有(?!限制)|(?<!有)没(?!有限制)"),
    "unlimited": re.compile(r"不限制|不限|没有限制"),
}
_ACTION_RE = {
    "enable": re.compile(r"启用|开启|打开|开通|启动"),
    "disable": re.compile(r"关闭|禁用|停用|关掉|停掉"),
    "add": re.compile(r"新增|添加|增加|加入|注册|创建"),
    "remove": re.compile(r"删除|删掉|移除|去掉|去除|清理|清空"),
    "update": re.compile(r"更新|修改|编辑|变更|改动"),
    "upload": re.compile(r"上传"),
    "download": re.compile(r"下载"),
    "import": re.compile(r"导入"),
    "export": re.compile(r"导出"),
    "allow": re.compile(r"允许"),
    "forbid": re.compile(r"禁止|严禁"),
}
_QUANTIFIER_RE = {
    "max": re.compile(r"最多|最大|上限|最高|至多|不超过|顶多"),
    "min": re.compile(r"最少|最小|下限|最低|至少|不少于"),
}
_ENTITY_TOKEN_RE = re.compile(r"[a-z][a-z0-9_./+\-]*")
# 英文停用词：只滤虚词，项目实体（rag/llm/redis/api/bm25/chunk 等）不在其中
_ENTITY_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "do",
    "does", "did", "can", "could", "will", "would", "should", "may", "might",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how", "to",
    "of", "in", "on", "at", "by", "for", "from", "with", "as", "and", "or", "not",
    "no", "yes", "it", "its", "this", "that", "these", "those", "i", "you", "we",
    "they", "he", "she", "my", "your", "our", "their", "if", "then", "than", "so",
    "but", "about", "into", "over", "after", "before", "up", "down", "out", "off",
    "only", "also", "via", "per",
})
_ARABIC_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_CHINESE_NUMBER_RE = re.compile(r"[零〇一二两三四五六七八九十百千万]+")
# 固定说法里的数词不是「数量」，先剔除避免误抓成 1（如 一下/一样/一起/唯一）
_NON_QUANTITY_RE = re.compile(
    r"一下|一些|一样|一起|一致|一般|一定|一直|一切|一旦|万一|唯一|统一|单一|进一步|一边|一共|一齐|一点儿"
)
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}


def _extract_by_patterns(text: str, patterns: dict[str, re.Pattern]) -> set[str]:
    """按「槽位名 -> 正则」词表抽出文本里命中的槽位名集合（命中即记该槽位）。"""
    return {name for name, pattern in patterns.items() if pattern.search(text)}


def _both_present_conflict(left: set[str], right: set[str], label: str) -> str | None:
    """「双方都给出了该约束且取值不同」才算冲突——单方缺失交给 LLM 判定。

    返回冲突描述（如 "动作方向(enable≠disable)"）或 None。
    """
    if left and right and left != right:
        return f"{label}({'/'.join(sorted(left))}≠{'/'.join(sorted(right))})"
    return None


def _pattern_slot_conflict(left: str, right: str, patterns: dict[str, re.Pattern],
                           label: str) -> str | None:
    """比较一个词表槽位：双方都有值且不同 → 冲突描述；否则 None。"""
    return _both_present_conflict(
        _extract_by_patterns(left, patterns),
        _extract_by_patterns(right, patterns),
        label,
    )


def _time_granularity_conflict(left: str, right: str) -> str | None:
    """时间粒度按集合严格比较（含单方缺失）：每天 vs 每分钟必须拒绝。"""
    a = _extract_by_patterns(left, _TIME_GRANULARITY_RE)
    b = _extract_by_patterns(right, _TIME_GRANULARITY_RE)
    if a != b:
        return f"时间粒度({'/'.join(sorted(a)) or '未限定'}≠{'/'.join(sorted(b)) or '未限定'})"
    return None


def _chinese_to_number(token: str) -> int | None:
    """把简单中文数字串（如 十五、两百、三万）转成整数；转不了返回 None。

    为什么自己写而不引库：规则守卫只需要识别「数字有没有变」，覆盖十百千万
    以内常见写法即可，不值得为它加依赖。
    """
    total, section, digit = 0, 0, None
    for char in token:
        if char in _CN_DIGITS:
            digit = _CN_DIGITS[char]
        elif char in _CN_UNITS:
            unit = _CN_UNITS[char]
            if unit == 10000:
                total += (section + (digit or 0)) * unit
                section = 0
            else:
                section += (digit if digit is not None else 1) * unit
            digit = None
        else:
            return None
    value = total + section + (digit or 0)
    return value if value > 0 else None


def _extract_numbers(text: str) -> set[str]:
    """抽出问句里的数量（阿拉伯数字 + 中文数字），规范成字符串集合比大小。

    比较意义是「数值同不同」：所以 5 和 五 会被规范成同一个值；「一下/一样」
    这类不是数量的固定说法先剔除，避免误抓成「1」。
    """
    cleaned = _NON_QUANTITY_RE.sub(" ", text)
    numbers = {f"{float(m.group()):g}" for m in _ARABIC_NUMBER_RE.finditer(cleaned)}
    for m in _CHINESE_NUMBER_RE.finditer(cleaned):
        value = _chinese_to_number(m.group())
        if value is not None:
            numbers.add(f"{float(value):g}")
    return numbers


def _extract_entities(text: str) -> set[str]:
    """抽出英文/型号类实体词（小写、去尾标点、粗去复数、滤停用词）。

    为什么抓英文 token：本项目的专有名词（RAG/BM25/Redis/embedding/LLM/chunk）
    几乎都是英文，换对象类 hard negative（embedding 换成 LLM）靠它拦最准。
    """
    entities: set[str] = set()
    for raw in _ENTITY_TOKEN_RE.findall(text):
        token = raw.rstrip("._/+\"-")
        if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
            token = token[:-1]
        if token and token not in _ENTITY_STOPWORDS:
            entities.add(token)
    return entities


def rule_guard_conflicts(query: str, cached: str) -> list[str]:
    """规则守卫：比对两段标准问句的约束槽位，返回冲突描述列表（空 = 不冲突）。

    为什么要它：语义缓存 L2 的向量相似度分不清「每天/每分钟」「启用/关闭」
    这类只差一词的约束，放行前先用确定性规则把显式冲突拦下（零成本、可测）。
    返回冲突槽位描述（如 "时间粒度(day≠minute)"）供调用方留痕与离线评估；
    没有冲突不代表等价，还要过 LLM 等价判定那道关。
    """
    left, right = normalize_question(query), normalize_question(cached)
    candidates = [
        _both_present_conflict(_extract_numbers(left), _extract_numbers(right), "数字"),
        _time_granularity_conflict(left, right),
        _pattern_slot_conflict(left, right, _UNIT_RE, "单位"),
        _pattern_slot_conflict(left, right, _NEGATION_RE, "否定"),
        _pattern_slot_conflict(left, right, _ACTION_RE, "动作方向"),
        _pattern_slot_conflict(left, right, _QUANTIFIER_RE, "数量限定"),
        _both_present_conflict(_extract_entities(left), _extract_entities(right), "实体"),
    ]
    return [conflict for conflict in candidates if conflict]


def _call_verify(verify_fn, query: str, cached_question: str) -> bool:
    """调调用方注入的 LLM 等价判定回调；异常/超时按「不等价」返回 False。

    为什么 fail-closed：判定是语义缓存命中的最后一道关，判不了就宁可当未命中
    走一次正常 Agent（多花一次问答的钱），也不能不问意图直接回放候选答案。
    """
    try:
        return bool(verify_fn(query, cached_question))
    except Exception as e:  # 缓存是附加步骤：校验失败回退未命中，不让问答报错
        logger.warning("[answer_cache] 语义候选等价判定失败，按未命中处理：%s", e)
        return False


def _passes_semantic_verify(similarity: float, norm: str, entry: dict,
                            verify_fn=None, verify_out: dict | None = None) -> bool:
    """L2 语义候选的二次校验：规则守卫（确定性）+ LLM 等价判定（注入回调）。

    两关任一不通过 / 未注入回调 / 判定异常都返回 False（fail-closed）。校验结论
    同步写进 verify_out（可选诊断出参，供 chain 落 cache_verify 留痕与测试断言）：
    rejected_by = "rule_guard" / "verify_missing" / "llm_verify"。
    """
    cached_question = entry.get("question") or ""
    if verify_out is not None:
        verify_out.clear()
        verify_out["similarity"] = round(similarity, 4)
        verify_out["cached_question"] = cached_question
    if not SEMANTIC_CACHE_VERIFY_ENABLED:
        return True
    conflicts = rule_guard_conflicts(norm, cached_question)
    if conflicts:
        if verify_out is not None:
            verify_out["rejected_by"] = "rule_guard"
            verify_out["conflicts"] = conflicts
        logger.info("[answer_cache] 语义候选被规则守卫拒绝 %s：「%s」vs「%s」",
                    conflicts, norm, cached_question)
        return False
    if verify_fn is None:  # 开启校验却没注入判定回调：fail-closed，不放行
        if verify_out is not None:
            verify_out["rejected_by"] = "verify_missing"
        logger.warning("[answer_cache] 未注入等价判定回调，语义候选按未命中处理")
        return False
    if not _call_verify(verify_fn, norm, cached_question):
        if verify_out is not None:
            verify_out["rejected_by"] = "llm_verify"
        return False
    return True


def lookup(question: str, embed_fn=None, verify_fn=None,
           verify_out: dict | None = None) -> dict | None:
    """查缓存：先 L1 精确层，未命中且语义层开启再走 L2 语义层（带二次校验）。

    question：已经过独立问题改写的标准问句（缓存 key）；embed_fn：本地
    embedding 函数（L2 用，None 则只查 L1）；verify_fn：LLM 等价判定回调
    (本次标准问句, 缓存条目标准问句) -> bool，由应用层注入（base 层不反向
    依赖 LLM 客户端）；verify_out：可选诊断出参，记录候选相似度/被哪关拒绝/
    冲突槽位，供调用方留痕。

    L2 候选必须过「规则守卫 + LLM 等价判定」才回放（fail-closed：缺回调/
    判否/异常均按未命中）；Redis 故障则 fail-open 按未命中。
    返回缓存条目 dict（命中时附加 level="exact"/"semantic"、semantic 时
    附加 similarity），未命中返回 None。
    """
    try:
        norm = normalize_question(question)
        if not norm:
            return None
        ns = _current_namespace()
        entry_hash = _question_hash(norm)
        entry = _load_entry(ns, entry_hash)
        if entry is not None:
            entry["level"] = "exact"
            _touch(ns, entry_hash)
            return entry
        if SEMANTIC_CACHE_ENABLED and embed_fn is not None:
            matched = _semantic_match(ns, norm, embed_fn)
            if matched is not None:
                matched_hash, similarity = matched
                entry = _load_entry(ns, matched_hash)
                if entry is not None and _passes_semantic_verify(
                        similarity, norm, entry, verify_fn, verify_out):
                    entry["level"] = "semantic"
                    entry["similarity"] = similarity
                    _touch(ns, matched_hash)
                    return entry
        return None
    except redis.RedisError as e:
        logger.warning("[answer_cache] Redis 不可用，本次按未命中处理：%s", e)
        return None
    except Exception as e:  # 缓存是附加步骤：向量化等任何失败都回退主流程
        logger.warning("[answer_cache] 缓存查询失败，按未命中处理：%s", e)
        return None


def _evict_lru(ns: str) -> None:
    """LRU 淘汰：条目数超过 ANSWER_CACHE_MAX_ENTRIES 时删最久没访问的条目。

    index（ZSET）按最近访问时间排序，ZPOPMIN 取出最老的一个，并级联删除
    它的 entries / vecs（成员名都是问句 sha256，三处同一个 id）。
    """
    index_key = f"{ns}:index"
    while _redis.zcard(index_key) > ANSWER_CACHE_MAX_ENTRIES:
        popped = _redis.zpopmin(index_key, 1)
        if not popped:
            break
        entry_hash = popped[0][0].decode()
        _redis.hdel(f"{ns}:entries", entry_hash)
        _redis.hdel(f"{ns}:vecs", entry_hash)


def store(question: str, answer: str, hits: list[dict], embed_fn=None,
          total_tokens: int = 0, cost_usd: float | None = None,
          model: str | None = None) -> None:
    """写缓存：把一次真实回答连同用量、检索片段、L2 向量一起存下。

    question：本次回答对应的标准问句（改写结果，与 lookup 同口径）。
    total_tokens / cost_usd / model：这次回答实际花掉的量——命中时记进
    cache_hit 记录，用来统计「缓存省了多少 token / 多少钱」。
    cost_usd=None 表示模型单价未配置（照实记 null，不冒充 0 元）。

    条目 id 直接取「规范化问句的完整 sha256」：同一问题再次写缓存会覆盖
    同一条目，不会攒出重复副本。写入后触发 LRU 淘汰。
    Redis 故障时 fail-open：告警后静默跳过，不影响已产出的回答。
    """
    try:
        norm = normalize_question(question)
        if not norm or not answer:
            return
        ns = _current_namespace()
        entry_hash = _question_hash(norm)
        entry = {
            "question": norm,
            "answer": answer,
            "hits": hits,
            "total_tokens": total_tokens,
            "cost_usd": cost_usd,
            "model": model,
            "ts": time.time(),
        }
        pipe = _redis.pipeline()
        pipe.hset(f"{ns}:entries", entry_hash, json.dumps(entry, ensure_ascii=False))
        if SEMANTIC_CACHE_ENABLED and embed_fn is not None:
            vec = embed_fn([norm])[0]
            pipe.hset(f"{ns}:vecs", entry_hash, _encode_vector(vec))
        pipe.zadd(f"{ns}:index", {entry_hash: time.time()})
        for suffix in _NS_SUFFIXES:
            pipe.expire(f"{ns}{suffix}", ANSWER_CACHE_TTL_SECONDS)
        # 登记当前命名空间：知识库变化时 invalidate 按它找回旧版本的所有 key
        pipe.sadd(_NAMESPACES_KEY, ns)
        pipe.execute()
        _evict_lru(ns)
    except redis.RedisError as e:
        logger.warning("[answer_cache] Redis 不可用，本次结果不写入缓存：%s", e)
    except Exception as e:  # 缓存是附加步骤：失败不能影响本次回答
        logger.warning("[answer_cache] 写入缓存失败（不影响本次回答）：%s", e)


def invalidate() -> None:
    """知识库写入/删除后调用：让所有旧答案缓存立即失效。

    两步：① INCR answer_cache:kbver —— 之后的请求自动落到新版本命名空间
    （旧 key 不再被查到）；② 按 answer_cache:namespaces 登记表，把旧版本
    命名空间的 3 个 key 主动 DEL 掉（立即释放内存），再清空登记表。
    TTL 仍是兜底：即使失效这步失败，旧条目最迟也会过期。
    Redis 故障时 fail-open：告警后返回（旧缓存靠 TTL 过期）。
    """
    try:
        new_ver = _redis.incr(_VER_KEY)
        old_namespaces = [ns.decode() for ns in _redis.smembers(_NAMESPACES_KEY)]
        pipe = _redis.pipeline()
        for ns in old_namespaces:
            for suffix in _NS_SUFFIXES:
                pipe.delete(f"{ns}{suffix}")
        pipe.delete(_NAMESPACES_KEY)
        pipe.execute()
        logger.info("[answer_cache] 知识库已变更，缓存失效：数据版本 → v%s，清理 %d 个旧命名空间",
                    new_ver, len(old_namespaces))
    except redis.RedisError as e:
        logger.warning("[answer_cache] 缓存失效失败（旧条目靠 TTL 兜底过期）：%s", e)
