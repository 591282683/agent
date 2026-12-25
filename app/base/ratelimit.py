# 滑动窗口限流器（base 层）：控制任意调用方在单位时间内的请求频次
#
# 本文件在整条链路中的位置：base 层基础设施（与 quota/sessions 同级），
# Gradio（ui.py）与 FastAPI（api.py）两个出口共用，只做「计数放行」这一件
# 基础设施的事，不含业务逻辑。
#
# 为什么计数放在 Redis 而不是进程内存（商用化清单 1.2）：
#   多实例/多 worker 部署时，每个进程各有一份私有计数，同一个用户在每个
#   实例里都拥有一份完整配额——总限流 = 单实例上限 × 实例数，形同虚设；
#   扩缩容时实例数变化，实际限流值还会跟着漂移。把计数外置到 Redis 后，
#   所有实例共享同一份窗口记录，任意实例的判定结果一致。
#
# 故障语义（纯 fail-open）：Redis 连不上/超时时放行 + 告警日志。取舍方向
#   与 quota.py 相同——「基础设施坏了别拖垮业务」：限流是保命手段而不是
#   业务功能，不能反过来把用户挡在门外。但要清楚这个选择的代价：Redis
#   故障窗口期内限流保护完全失效，告警日志是唯一发现手段（与 quota 的
#   fail-open 不同的是这里没有内存回退——回退会让「以为在限流」实际没限，
#   静默语义漂移比显式失效更危险）。

import logging
import uuid  # 生成 ZSET member 的唯一后缀（见 _SLIDING_WINDOW_LUA 第 3 步）

import redis

from app.base.config import REDIS_TIMEOUT_SECONDS, REDIS_URL

logger = logging.getLogger("app.base.ratelimit")

# Redis key 前缀：rate:{namespace}:{key}。namespace 区分调用方（gradio/api），
# 因为两个出口本来就是分开计数的（界面点一下和脚本打一波不该互相挤占额度）；
# 没有前缀的话，将来 Redis 里出现别的用途的 key 会互相踩。
KEY_PREFIX = "rate"

# Lua 脚本：一次网络往返完成「清窗 → 计数 → 记录 → 设过期」四步。
# 为什么用 Lua 而不是先 ZCARD 再 ZADD 两条命令：那是 check-then-act 两步，
# 多实例并发时会在两步之间插入别人的判定，导致超放；Redis 执行 Lua 期间
# 不会插入其他命令，原子性由服务端保证（客户端管道只省往返、不保证原子，
# 事务 MULTI/EXEC 又拿不到中间结果做判断，Lua 是唯一同时满足两者的做法）。
# 为什么用 Redis TIME 取时间戳而不是客户端传时间：多实例部署时各机器时钟
# 有漂移，窗口判定必须统一用 Redis 服务端的时钟，否则同一个请求在不同
# 实例眼里属于不同的窗口。
_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local window = tonumber(ARGV[1])
local max_calls = tonumber(ARGV[2])
local member = ARGV[3]

-- 服务端时钟（秒 + 微秒），合成微秒级浮点时间戳
local t = redis.call('TIME')
local now = tonumber(t[1]) + tonumber(t[2]) / 1e6

-- 1. 清窗：剔除窗口外的旧记录（与滑动窗口语义一致：now - ts >= window 视为过期）
redis.call('ZREMRANGEBYSCORE', key, '-inf', now - window)

-- 2. 计数：窗口内已有几次
local count = redis.call('ZCARD', key)
if count >= max_calls then
    return 0  -- 已满额，拒绝（不写入本次记录）
end

-- 3. 记录：score = 时间戳（排序用），member 必须唯一——同一微秒可能有
--    多个请求，时间戳作 member 会互相覆盖导致少计数，所以客户端传入
--    uuid4 作后缀（Redis 内置的 math.random 是确定性种子，不可靠）
redis.call('ZADD', key, now, member)

-- 4. 过期兜底：TTL = 窗口长度。没有它，再也没人访问的 key 会永久留在
--    Redis 里——攻击者伪造海量不同 IP 就能用无数空 key 撑爆 Redis 内存；
--    有了它，key 的生存期在写入那一刻就被封顶，内存上界 = 窗口内活跃
--    key 数（有界），而不是历史出现过的 key 总数（无界）。
redis.call('EXPIRE', key, math.ceil(window))
return 1
"""


class RedisSlidingWindowLimiter:
    """Redis 滑动窗口限流器：每个 key（用户/IP）在每个窗口（秒）内最多放行 max_calls 次。

    为什么用滑动窗口而不是固定窗口（比如每分钟重置一次）：
    固定窗口在边界处能被突刺穿透——59 秒发满后，整点一到计数清零立刻又能
    发一轮，一分钟里实际可以打两轮满额。滑动窗口按时间戳逐个剔除窗口外的
    旧记录，保证「任意一分钟内」的请求数都被严格限制。

    为什么用 ZSET：滑动窗口需要「按时间戳排序 + 按范围剔除 + 计数」三件事，
    ZSET（有序集合）正好原生支持——score 存时间戳，ZREMRANGEBYSCORE 清窗，
    ZCARD 计数。固定窗口只需一个计数器（INCR + EXPIRE），但语义上有突刺。
    """

    def __init__(self, max_calls: int, window_seconds: int, namespace: str):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.namespace = namespace
        # redis.Redis 创建时不会真的连 Redis（首次执行命令才建连接），
        # 所以在模块导入期实例化限流器是安全的；Redis 没启动也不会让服务起不来
        self._redis = redis.Redis.from_url(
            REDIS_URL,
            socket_connect_timeout=REDIS_TIMEOUT_SECONDS,
            socket_timeout=REDIS_TIMEOUT_SECONDS,
        )
        # register_script 把 Lua 脚本注册为可调用对象：首次执行自动 EVALHA
        # （缓存脚本哈希，之后每次只传哈希不传脚本全文，省网络开销）
        self._script = self._redis.register_script(_SLIDING_WINDOW_LUA)

    def allow(self, key: str) -> bool:
        """key 这次是否放行；放行时把本次请求的时刻记入 Redis 窗口。

        Redis 不可用时纯 fail-open 放行 + 告警（取舍见文件头注释）：
        只捕获 redis.RedisError（连接/超时/服务端错误都是它的子类），
        其他异常让它自然抛出——配置写错这类代码级问题不该被静默吞掉。
        """
        rate_key = f"{KEY_PREFIX}:{self.namespace}:{key}"
        try:
            result = self._script(
                keys=[rate_key],
                args=[self.window_seconds, self.max_calls, uuid.uuid4().hex],
            )
            return result == 1
        except redis.RedisError as e:
            logger.warning(
                "[ratelimit] Redis 不可用，限流临时放行（key=%s）：%s", rate_key, e
            )
            return True
