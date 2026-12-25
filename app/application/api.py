# FastAPI 服务出口（api.py）：把 Agent 能力包装成 HTTP API，供程序调用
#
# 本文件在整条链路中的位置：与 ui.py 并列的「第二个出口」。
#   ui.py     —— 人的出口：Gradio 网页，演示用
#   api.py    —— 程序的出口：HTTP API，压测/监控/其他服务从这里访问
# 两者共用同一套 Agent 核心（chain.run_agent），核心链路零改动——
# 这就是当初按三层拆分架构换来的「双出口」能力。
#
# 端点：
#   GET  /api/health  健康检查（Docker/负载均衡探活用，永远不鉴权）
#   POST /api/chat    聊天接口，SSE 流式返回；配置了账号密码时要求 HTTP Basic 认证
#
# 启动方式（与 Gradio 独立，互不影响）：
#   .venv/bin/python -m uvicorn app.application.api:app --host 127.0.0.1 --port 7861
#
# 依赖方向：api → application（chain）+ base（config/限流），符合三层架构。

import functools  # 复用装饰器工具：给路由函数挂限流
import json
import logging
import secrets  # 密码常量时间比较，防时序侧信道（与 ui.py 同一做法）

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field  # 请求体校验：字段类型/长度在进入业务前拦住

from app.application.chain import _strip_display_noise, answer_stream
from app.base.config import (
    GRADIO_PASSWORD,  # 与 Gradio 共用同一对账号密码（统一在根目录 config 配置）
    GRADIO_RATE_LIMIT_MAX,
    GRADIO_RATE_LIMIT_WINDOW,
    GRADIO_USER,
)
from app.base.logging import setup_logging
from app.base.ratelimit import RedisSlidingWindowLimiter
from app.base.sessions import load_history, save_history  # 会话持久化（base 层基础设施）

setup_logging()  # uvicorn 直接加载本模块时不经过 main.py，日志要在这里配置

app = FastAPI(title="Personal Knowledge Agent API", version="1.0.0")

# API 出口独立限流：与 Gradio 分开计数（界面点一下和脚本打一波不该互相挤占额度）；
# 计数存 Redis（多实例共享同一窗口），namespace="api" 与 Gradio 出口互相隔离
_api_limiter = RedisSlidingWindowLimiter(
    GRADIO_RATE_LIMIT_MAX, GRADIO_RATE_LIMIT_WINDOW, namespace="api"
)


class ChatRequest(BaseModel):
    """POST /api/chat 的请求体。Pydantic 自动校验：类型不对/缺字段直接 422，
    恶意/畸形输入在业务代码运行前就被拦下（系统边界校验）。"""

    question: str = Field(min_length=1, max_length=2000)  # 超长问题直接拒绝
    history: list[dict] = Field(default_factory=list, max_length=50)
    # 会话 ID（可选）：带上它服务端自动接续/保存历史，调用方无需每次传全量 history；
    # 同 session_id 重复请求会覆盖为最新完整对话。传了 history 则以 history 为准（显式覆盖）
    # 存储按（用户名, session_id）联合主键隔离：一个用户多个对话互不干扰，跨用户同名也读不到
    session_id: str | None = Field(default=None, max_length=64)


def _require_auth(request: Request) -> str:
    """校验 HTTP Basic 认证，返回限流用的身份 key（用户名或客户端 IP）。

    与 Gradio 同一策略：config 里配置了账号密码才启用鉴权（本地开发留空跳过）；
    密码比较用 secrets.compare_digest 常量时间比较，防时序侧信道。
    校验失败统一 401 并带 WWW-Basic 头，是 HTTP 标准做法。
    """
    if not GRADIO_USER or not GRADIO_PASSWORD:  # 未配置账号 = 本地开发模式，放行
        return request.client.host if request.client else "anonymous"
    import base64

    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Basic "):
        raise HTTPException(status_code=401, headers={"WWW-Authenticate": "Basic"})
    try:
        decoded = base64.b64decode(auth[6:]).decode("utf-8")
        username, _, password = decoded.partition(":")
    except Exception:
        raise HTTPException(status_code=401, headers={"WWW-Authenticate": "Basic"})
    # 常量时间比较，两个都过才放行（用 & 不是 and：and 短路会留下时序侧信道）
    ok = secrets.compare_digest(username, GRADIO_USER) & secrets.compare_digest(
        password, GRADIO_PASSWORD
    )
    if not ok:
        raise HTTPException(status_code=401, headers={"WWW-Authenticate": "Basic"})
    return username


def _rate_limited(func):
    """API 限流装饰器：按用户/IP 查滑动窗口，超限返回 429（含 Retry-After 头）。

    与 ui.py 的装饰器思路一致：限流与业务解耦，谁要限流挂一个 @ 就行。

    为什么身份走 request.state 而不是函数参数：functools.wraps 会让 FastAPI
    按原函数签名解析依赖，若身份是原函数的参数，FastAPI 会把它当 query 参数
    注入并传给 wrapper（wrapper 不接受该参数 → TypeError）。放进 request.state
    既不在签名里（FastAPI 不会碰它），又能原样带到业务函数。
    """

    @functools.wraps(func)
    async def wrapper(request: Request, body: ChatRequest):
        key = _require_auth(request)
        request.state.user = key  # 提问者身份（用户名/IP），业务函数从这里取
        if not _api_limiter.allow(key):
            raise HTTPException(
                status_code=429,
                detail="提问太频繁了，请稍后再试。",
                headers={"Retry-After": str(GRADIO_RATE_LIMIT_WINDOW)},
            )
        return await func(request, body)

    return wrapper


@app.get("/api/health")
def health():
    """健康检查：永远 200、不做鉴权不耗资源——探活探测要打得又快又频繁。"""
    return {"status": "ok"}


@app.post("/api/chat")
@_rate_limited
async def chat(request: Request, body: ChatRequest):
    """聊天接口（SSE 流式）。提问者身份（用户名/IP）由限流装饰器写入 request.state.user。

    SSE（Server-Sent Events）格式：响应是 text/event-stream，
    每条消息形如 `data: {...}\\n\\n`。逐条推送：
      {"delta": "文字片段"}          —— 增量回答（打字机）
      {"citations": ["xx.md", ...]}  —— 收尾：本次回答引用的来源文件
      data: [DONE]                   —— 结束标记（对齐 OpenAI 惯例）

    为什么用 StreamingResponse 而不是一次性返回：与 Gradio 出口同一理由——
    第一个字 1 秒内可见；调用方（前端/网关）也能尽早开始渲染。
    """
    # 提问者身份落 qa/拦截/配额等入口级 usage 记录，供成本归属统计（与 ui.py 出口同一约定）
    user = request.state.user
    # 归一化历史：只保留 role/content，防调用方塞入 role:tool 等内部消息越权
    history = [
        {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
        for m in body.history
    ]
    # 会话持久化：带了 session_id 但没传 history → 从库里接上该用户该会话的上一轮对话；
    # 传了 history 则以调用方给的为准（显式覆盖，适合前端自己管历史的场景）
    if body.session_id and not body.history:
        history = load_history(user, body.session_id)

    def _pump(q, sentinel):
        """把 answer_stream 的产出搬进线程安全队列。

        answer_stream 是同步生成器（内部有模型网络调用），而 FastAPI 的
        路由跑在事件循环上——直接 for 消费会卡死整个服务的并发。
        所以把同步生成器丢进线程池执行，产出经 queue 转交给事件循环。
        """
        reply = ""  # 顺路累积本轮回答全文，供存档用（不额外消费一次流）
        try:
            for item in answer_stream(body.question, history, user=user):
                reply += item[0]  # item = (delta, hits)
                q.put(item)
        except Exception as e:  # Agent 内部异常也要传出去，转成 SSE 错误事件
            q.put(e)
        finally:
            # 回答完成后存档：之前的历史 + 本轮问答。存档是附加步骤，
            # 失败只记日志不影响本次回答（回答已经推给用户了）
            if body.session_id and reply:
                try:
                    clean = _strip_display_noise(reply)  # 引用来源等展示噪音不进历史（防污染下轮上下文）
                    save_history(
                        user,
                        body.session_id,
                        history
                        + [
                            {"role": "user", "content": body.question},
                            {"role": "assistant", "content": clean},
                        ],
                    )
                except Exception as e:
                    logging.getLogger(__name__).warning(
                        "会话存档失败 session_id=%s: %s", body.session_id, e
                    )
            q.put(sentinel)

    async def sse():
        """把同步生成器的 (delta, hits) 转成 SSE 文本流。"""
        import asyncio
        import queue

        q: queue.Queue = queue.Queue()
        sentinel = object()
        loop = asyncio.get_running_loop()
        loop.run_in_executor(None, _pump, q, sentinel)

        hits = []
        try:
            while True:
                item = await loop.run_in_executor(None, q.get)
                if item is sentinel:
                    break
                if isinstance(item, Exception):
                    raise item
                delta, hits = item
                yield f"data: {json.dumps({'delta': delta}, ensure_ascii=False)}\n\n"
        except Exception as e:  # 外部边界：异常转成一条错误事件，不让连接裸断
            yield f"data: {json.dumps({'error': str(e)}, ensure_ascii=False)}\n\n"
            return
        # 流结束后追加引用事件：hits 是跨轮累积的全局编号片段，收尾统一取来源文件
        files = list(dict.fromkeys(h["filename"] for h in hits))
        yield f"data: {json.dumps({'citations': files}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")
