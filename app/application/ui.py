# 网页聊天界面（Gradio 版本）
#
# Gradio 是一个用 Python 快速搭 LLM 网页界面的库。
# 核心概念：用 with 语法声明界面元素（文本框、按钮、聊天框），
# 再用 .submit / .click 给元素绑定「点了之后执行哪个函数」。
#
# 本界面只有 3 个功能：
#   1. 输入问题 → 流式回答（打字机效果）→ 回答末尾带引用来源
#   2. 点「🔄 同步知识库」→ 扫描 data/docs 做增量入库
#   3. 顶部常显当前知识库片段总数

import functools
import secrets
import threading
import time
from collections import defaultdict, deque

import gradio as gr

from app.application.chain import answer_stream, verify_citations
from app.base.config import (
    GRADIO_PASSWORD,
    GRADIO_PORT,
    GRADIO_RATE_LIMIT_MAX,
    GRADIO_RATE_LIMIT_WINDOW,
    GRADIO_USER,
)


class _RateLimiter:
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
        # Gradio 的事件跑在不同线程，读写共享 dict 必须加锁防竞态
        self._lock = threading.Lock()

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


# 全界面共用一个限流器实例：内部按 key 分桶，不同用户互不干扰
_rate_limiter = _RateLimiter(GRADIO_RATE_LIMIT_MAX, GRADIO_RATE_LIMIT_WINDOW)


def _check_auth(username: str, password: str) -> bool:
    """Gradio 登录校验：用户名密码都正确才放行。

    用 secrets.compare_digest 做常量时间比较：普通 == 在字符串长度/内容不同时
    耗时不同（时序侧信道），理论上可以逐位试探出密码；compare_digest 无论
    输入如何都等时长，是密码比较的标准做法。
    """
    return secrets.compare_digest(username, GRADIO_USER) and secrets.compare_digest(password, GRADIO_PASSWORD)


def _rate_limit(func):
    """函数级限流装饰器：超限时直接返回提示语，不执行真正的业务函数。

    做成装饰器是为了让「限流」和「业务逻辑」解耦，以后想给同步按钮等
    其它事件也加限流，一行 @ 即可。包装函数本身是生成器（含 yield），
    Gradio 会像原来一样按生成器逐段推送，行为保持一致。
    """
    @functools.wraps(func)
    def wrapper(history, request: gr.Request):
        # 登录后按用户名区分；未开登录时退回 IP（客户端 host）
        key = getattr(request, "username", None) or request.client.host
        if not _rate_limiter.allow(key):
            history = [*history, {"role": "assistant", "content": "⏳ 提问太频繁了，请稍后再试。"}]
            yield history
            return
        yield from func(history, request)
    return wrapper


def _count_chunks() -> int:
    """查询向量库里现在有多少个片段（不加载 embedding 模型，很轻量）。"""
    from app.knowledge.store import collection
    return collection.count()


def sync_kb():
    """执行一次增量同步并返回给界面看的说明文字。"""
    from app.base.embeddings import get_embed_fn
    from app.knowledge.ingest import sync_docs
    stat = sync_docs(get_embed_fn())
    return (
        f"✅ 新增 {stat['new_chunks']} 个片段，"
        f"跳过 {stat['skipped_files']} 个未变化文件，"
        f"移除 {stat['removed_sources']} 个已删除文件的数据。"
        f" 当前片段总数：{_count_chunks()}"
    )


def _msg_text(content) -> str:
    """把一条消息的 content 还原成纯文本。

    为什么需要它：Gradio 6 的事件输入会把每条消息的 content 统一归一化成
    「内容分片列表」——纯文本也会变成 [{"type": "text", "text": "..."}]。
    直接把列表当字符串用，下游就会拿到 [[...]] 这种嵌套结构
    （曾导致 embedding 报 "Unsupported input type: list"）。
    所以凡是「从聊天框历史里读消息」都必须先过这里：
      - 字符串 → 原样返回（我们自己写入的就是字符串）；
      - 列表 → 拼接其中所有文本分片（文件/图片分片不含文字，跳过）；
      - 其它 → 空串兜底。
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(p.get("text") or "")
            elif isinstance(p, str):
                parts.append(p)
        return "".join(parts)
    return ""


@_rate_limit
def _stream_reply(history, request: gr.Request):
    """核心聊天回调：拿到用户问题 → 逐字输出回答 → 最后补上引用来源。

    history 的结构（messages 格式）：[{"role": "user"/"assistant", "content": 文字}, ...]
    注意 content 要用 _msg_text 还原——Gradio 6 读出来的 content 是分片列表。
    request 是 Gradio 注入的请求对象，装饰器用它取用户名/IP 做限流判断。

    这里用了「生成器 + yield」：每次 yield 都会把最新的聊天记录
    推送到网页，于是形成打字机效果。Gradio 会自动处理这些推送。
    """
    # 最后一条是刚发出去的用户问题
    question = _msg_text(history[-1]["content"])
    # 本轮之前的对话：传给 chain 用于「追问改写」和「组装带历史的 prompt」。
    # 先把每条消息的 content 统一还原成纯文本，chain 收到的才是干净的
    # messages 格式（Gradio 的归一化细节不出 UI 层）。
    # 注意必须在这里切好——下面追加空占位后，history 的尾部就多了条空消息
    prior = [{"role": m.get("role", "user"), "content": _msg_text(m.get("content"))} for m in history[:-1]]
    # 先追加一条空的助手消息占位，之后往里面填字
    history = [*history, {"role": "assistant", "content": ""}]
    reply = ""
    hits = []
    try:
        # 逐块接收 LLM 流式输出（把历史一起传下去，实现多轮对话）
        for delta, hits in answer_stream(question, prior):
            reply += delta
            history[-1]["content"] = reply
            yield history  # 推送到网页 → 打字机效果
    except Exception as e:
        # 出错（比如没用 API Key）时直接把错误显示在聊天框里，方便发现；
        # 同时把完整堆栈打到终端，格式化摘要只有一句话不够定位问题
        import traceback
        traceback.print_exc()
        history[-1]["content"] = reply + f"\n\n[出错了] {e}"
        yield history
        return

    # 流式输出完成后：先做引用验证，再依据验证结果生成引用来源行。
    # 模型在正文里标的 [片段i] 只是「建议」——编号可能是编造的；
    # verify_citations 会剔除幻觉编号，并返回真正被合法引用的片段序号，
    # 引用行只列这些片段。这行必须放在 _strip_display_noise 认得的噪音行之外，
    # 但整个回答（含这行）在下一轮回喂历史时同样会被 chain 清洗掉。
    if hits:
        reply, cited_idx = verify_citations(reply, hits)
        history[-1]["content"] = reply
        yield history
        if cited_idx:
            sources = "、".join(f"[{hits[i - 1]['filename']}]（片段{i}）" for i in cited_idx)
            history[-1]["content"] = reply + f"\n\n📚 引用来源：{sources}"
            yield history
        # cited_idx 为空：模型一条都没引用（可能整段是通用知识），
        # 此时不再强行列检索结果，避免「过度引用」误导用户。


def _add_user_msg(history, question):
    """把输入框里的文字追加成一条用户消息，并清空输入框。"""
    if question.strip():  # 忽略纯空白的输入
        history = [*history, {"role": "user", "content": question}]
    return history, ""


def create_ui():
    """声明整个页面布局并绑定事件。返回一个 Gradio Blocks 对象。"""
    with gr.Blocks(title="个人知识库问答") as demo:
        # 页面标题
        gr.Markdown("## 📚 个人知识库 RAG 问答")

        # 顶栏：片段总数 + 同步按钮
        with gr.Row():
            # 状态栏：启动时显示当前片段数；点同步按钮后由 sync_kb 更新内容
            stats = gr.Textbox(label="知识库状态", value=f"已入库片段数：{_count_chunks()}", interactive=False, scale=6)
            sync_btn = gr.Button("🔄 同步知识库", scale=2)

        # 聊天框 + 输入框
        chatbot = gr.Chatbot(height=450)
        q = gr.Textbox(placeholder="输入问题，Enter 发送…", show_label=False, autofocus=True)

        # 绑定「按 Enter 发送」：先加一条用户消息 → 再流式生成回答
        # queue=False 表示加用户消息这步不需要进任务队列，立刻执行
        q.submit(_add_user_msg, [chatbot, q], [chatbot, q], queue=False).then(
            _stream_reply, [chatbot], [chatbot]
        )

        # 绑定「同步知识库」按钮：执行 sync_kb，结果更新到顶部状态栏
        sync_btn.click(sync_kb, outputs=[stats])

        # 底部使用说明
        gr.Markdown("把 Markdown / TXT 文档放进项目下的 `data/docs/` 目录，点「同步知识库」即可新增/更新。")
    return demo


def launch():
    """组装界面（queue 使流式推送生效）并在本地端口启动服务。

    登录：config 里 GRADIO_USER / GRADIO_PASSWORD 都填了才启用 auth，
    否则保持本地开发模式（直接访问）。部署到公网前务必填上。
    """
    demo = create_ui()
    demo.queue()  # 开启事件队列，流式输出必需
    auth = None
    if GRADIO_USER and GRADIO_PASSWORD:
        auth = _check_auth  # 传校验函数而不是明文账号密码，登录由 Gradio 弹窗处理
    demo.launch(server_port=GRADIO_PORT, auth=auth)
