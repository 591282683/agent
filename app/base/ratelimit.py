# 滑动窗口限流器（base 层）：控制任意调用方在单位时间内的请求频次
#
# 为什么放 base 层：Gradio（ui.py）和 FastAPI（api.py）两个出口都要限流，
# 第 2 个消费方出现后按「需求信号驱动抽象」的规则提取到这里共用。
# 本文件只做「计数放行」这一件基础设施的事，不含业务逻辑。

import threading  # 读写共享 dict 防竞态
import time
from collections import defaultdict, deque


class SlidingWindowLimiter:
    """滑动窗口限流器：每个 key（用户/IP）在每个窗口（秒）内最多放行 max_calls 次。

    为什么用滑动窗口而不是固定窗口（比如每分钟重置一次）：
    固定窗口在边界处能被突刺穿透——59 秒发满后，整点一到计数清零立刻又能
    发一轮，一分钟里实际可以打两轮满额。滑动窗口按时间戳逐个剔除窗口外的
    旧记录，保证「任意一分钟内」的请求数都被严格限制。
    """

    def __init__(self, max_calls: int, window_seconds: int):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._records: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()  # 多线程/多请求并发读写共享 dict 必须加锁

    def allow(self, key: str) -> bool:
        """key 这次是否放行；放行时记录下本次请求的时刻。"""
        now = time.time()
        with self._lock:
            dq = self._records[key]
            while dq and now - dq[0] >= self.window_seconds:
                dq.popleft()  # 先把窗口外的旧记录清掉，再数窗口内还剩几次
            if len(dq) >= self.max_calls:
                return False  # 窗口内已满额，拒绝
            dq.append(now)
            return True
