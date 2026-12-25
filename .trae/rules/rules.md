# AI 约束规范（rules）

> 本文件是 AI 大模型助手在本项目中产出任何代码/文档时**必须遵守的硬约束**。
> 每次任务开始前先读一遍；任务结束前按第 10 节自检清单逐条核对。
> 冲突时的优先级：安全规则 > 架构规则 > 文档同步 > 代码风格。

## 0. 项目画像（改代码前必读）

- 项目：个人知识库 RAG 问答系统（Python 3.12 + Gradio + ChromaDB + 本地 Embedding + OpenAI 兼容 LLM）
- 入口：`main.py`（先增量同步知识库，再启动 Gradio 网页）
- 技术栈固定：不引入新框架/新数据库/新 UI 库；如确有必要，先向用户说明理由并征得同意
- 目标读者是初学者：代码要「能看懂」优先于「写得炫」

## 1. 三层架构规则（最高优先级）

依赖方向**只能是** `application → knowledge → base`，**严禁反向依赖、严禁跨层跳跃**：

```
app/
├── base/          # 基础层：config、embeddings、reranker —— 无业务逻辑
├── knowledge/     # 知识层：ingest、retriever、store —— 入库与检索
└── application/   # 应用层：chain、ui —— LLM 编排与界面
```

- 新文件必须放进对应层的目录，并同步更新本文档的文件职责表和 `流程图.md`
- 跨层导入一律走完整路径：`from app.base.config import ...`，禁止相对导入（`from ..base import ...`）
- `base/` 层不得 import 上层任何模块；`knowledge/` 不得 import `application/`
- 延迟导入（函数内 import）只允许用于两处：① 避免循环依赖（如 `chain.py` 中导入 retriever）② 避免启动即加载大模型；不得作为组织代码的常规手段
- `main.py` 只做「编排启动」，不写业务逻辑

## 2. 配置与安全规则

- API Key 等敏感信息**只**写在根目录 `config` 文件中（已被 gitignore），**严禁**写入代码、注释、日志、文档，也**严禁**建议用户把 key 提交到 git
- 所有可调参数（chunk 大小、Top K、阈值、模型名、端口等）必须经 `app/base/config.py` 的 `_get()` 读取，提供合理默认值；**任何地方禁止硬编码魔法数字**
- 新增配置项必须：在 `config.py` 加一行带中文注释的常量 → 在「功能图.md」明细表补一行
- Embedding 必须本地运行（SentenceTransformer），**严禁**把文档内容上传到任何云端 embedding 服务
- LLM 调用只允许 OpenAI 兼容格式（`client.chat.completions.create`）
- `temperature` 等生成参数改动需说明理由；RAG 问答默认低温（0.3 左右）

## 3. RAG 领域红线（违反即错误实现）

- **同源约束**：入库和检索必须使用同一个 embedding 函数（都来自 `app/base/embeddings.py` 的 `get_embed_fn()`），严禁混用不同模型
- **带引用**：回答末尾必须列出引用来源（文件名，[1] [2] 格式）；来源标注逻辑只允许在 `ui.py` 展示层做，不写入对话内容
- **不编造**：知识库无相关内容（检索返回空）时，必须走「知识库中没有相关内容」的如实说明分支；`SYSTEM_PROMPT` 中这条规则不得删除或弱化
- **历史清洗**：任何把界面文本回喂给 LLM 的路径，必须先经 `_strip_display_noise()` 清洗，防止「📚 引用来源：」「[出错了]」等展示行污染模型输入
- **向量库写并发**：对 ChromaDB 的一切写操作（add/delete）必须持 `app/knowledge/store.py` 提供的 `write_lock`
- 入库返回值约定不得改：`ingest_file` 返回 chunk 数、-1 表示未变化跳过、0 表示空文件

## 4. 代码风格规则

- **注释**：初学者友好的中文注释是本项目特色，必须保持——
  - 每个模块开头用 `#` 块注释说明「这个文件是干嘛的、在整条链路中的位置」
  - 每个函数必须有中文 docstring，说明「做什么 + 为什么这样设计」（不只是翻译代码）
  - 关键/反直觉的逻辑要写「为什么」，例如为什么延迟导入、为什么加锁
- **命名**：函数/变量 snake_case，常量 UPPER_SNAKE_CASE，私有函数加 `_` 前缀；名字用完整英文单词，不用无意义缩写
- **类型**：公开函数写类型标注（如 `def retrieve(query: str, embed_fn, top_k: int) -> list[dict]`）
- **Python 版本特性**：用 3.12 语法（`list[dict]`、`str | None`、海象运算符），不写兼容旧版的写法
- **函数长度**：单个函数尽量不超过 50 行，超过就拆分；一个函数只做一件事
- **错误处理**：只在「外部边界」处理异常（网络调用、文件读取、用户输入）；内部逻辑让错误自然抛出，禁止吞异常不报告；附加性步骤失败要回退主流程（参考 `_condense_question` 的 try/except 模式）
- **抽象时机（需求驱动，不搞教条）**：允许提前抽象，前提是符合工程规范（单一职责、依赖单向、接口稳定、有清晰接缝）。但必须由需求信号驱动——出现第 2 个实现、第 2 个调用方、多工具分发、测试需要替换实现等信号时及时抽象；判断「该不该抽象」看需求信号，判断「抽象得好不好」看工程规范。仍然禁止的是：没有需求信号就为假设性未来预支架构（只有一个实现就上接口类、只有一个调用方就包一层、加永远用不到的参数/配置/兜底分支）

## 5. 修改策略规则（AI 行为约束）

- **先读后改**：修改任何文件前必须先读完整上下文，禁止凭猜测改代码；改 `chain.py` 前必须确认 `retriever.py`、`embeddings.py` 的接口没有变化
- **最小改动**：只改与任务直接相关的代码；顺手重构、顺手优化、顺手改格式都是禁止的
- **不顺手升级**：不主动升级依赖版本，除非任务明确要求；依赖分两层文件——`requirements.in` 是意图层（人改），`requirements.txt` 是 uv 生成的锁定层（**禁止手改**），改依赖流程：改 `.in` → `uv pip compile requirements.in -o requirements.txt --python .venv/bin/python` → 两文件一起提交
- **不删注释**：修改函数时保留原有的中文注释结构，新增逻辑补对应注释；注释与代码不一致时以更新后的代码为准同步修改注释
- **保持接口稳定**：`answer_stream(question, history)` 产出 `(delta, hits)` 的生成器协议、`retrieve()` 的返回字段（text/filename/source/chunk_index/distance）是上下游依赖的契约，改动前必须同步检查所有调用方
- 用户没要求的东西不写：不主动加测试框架、CI、Docker、type stubs 等

## 6. 文档同步规则（提交完整性）

凡代码有**新增、删除、修改**（含新文件、模块行为变化、接口变化、配置项变化），必须同步更新根目录两份图文档，否则视为**不完整交付**：

- `流程图.md`：架构图 / 入库流程 / 问答流程 / 各文件职责一览表
  - 流程有变 → 改对应 Mermaid 流程图
  - 文件职责有变 → 改「各文件职责一览」表
- `功能图.md`：功能总览脑图 / 功能明细表
  - 功能增删改 → 改脑图和明细表
- 纯注释、纯格式化改动可不更新图文档，但需在回复中说明

## 7. 验证规则（改完必须验证）

- 语法验证：改动后运行 `python -c "import app.application.chain"` 等对应模块的导入检查，或用 IDE 诊断确认无错误
- 行为验证：涉及检索/入库的改动，启动 `python main.py` 观察「[知识库同步]」日志是否正常；涉及问答的改动需实际问一个问题确认回答带引用
- 评估回归：改动了切块（`_chunk_text`）、阈值、rerank 相关逻辑时，跑 `scripts/eval_retrieval.py` 对比指标不回退
- 无法验证的部分（如需要 API Key、需要下载大模型）必须明确告知用户「未验证及原因」

## 8. Git 规则

- 只在用户明确要求时才 commit；不主动 push
- commit 前检查：`config` 文件、`data/` 目录（文档与向量库）、`.venv/` 绝不能进入暂存区
- commit 信息格式：新增特性用 `feat:xxx`，修复 bug 用 `bugfix:xxx`；正文用中文一句话说清「为什么改」

## 9. 回复与沟通规则

- 回复使用中文，简洁直接，先结论后细节
- 解释代码时贴出文件引用链接，方便用户跳转
- 遇到多种实现方案且取舍影响用户时，先问再写；无实质分歧时自己选简单方案
- 用户需求模糊时，结合本文件第 0 节项目画像做最合理假设，并在回复开头说明假设

## 10. 交付前自检清单

每次写完代码，逐条核对：

- [ ] 依赖方向符合三层架构，无反向/跨层依赖
- [ ] 无硬编码参数，新配置进了 `config.py` 且带中文注释
- [ ] 无敏感信息泄漏（key、路径中的用户名等）
- [ ] 新函数有中文 docstring，关键逻辑有「为什么」注释
- [ ] RAG 红线未破坏（同源 embedding、带引用、不编造、历史清洗、写加锁）
- [ ] 只改了任务相关代码，接口变更已同步所有调用方
- [ ] `流程图.md` / `功能图.md` 已同步更新
- [ ] 做了第 7 节的验证，或说明了未验证原因

---

## 附：各文件职责一览（改文件职责时同步更新本表）

| 文件 | 层 | 职责 |
|---|---|---|
| `main.py` | 入口 | 启动编排：增量同步知识库 → 构建 BM25 关键词索引 → 启动 Gradio |
| `app/base/config.py` | base | 读取根目录 `config` 文件 + 环境变量，暴露全部可调参数 |
| `app/base/embeddings.py` | base | 加载本地 SentenceTransformer，提供统一的 `embed_fn` |
| `app/base/reranker.py` | base | 可选交叉编码器精排模型的加载与缓存 |
| `app/base/ratelimit.py` | base | Redis 滑动窗口限流器（base 层基础设施，ui.py 与 api.py 两个出口共用）：ZSET + Lua 原子脚本（清窗→计数→记录→EXPIRE 一次往返，Redis TIME 服务端时钟），key=rate:{namespace}:{key}（gradio/api namespace 隔离），多实例共享同一窗口；Redis 不可用纯 fail-open 放行 + 告警（无内存回退，故障期失去限流保护） |
| `app/base/sessions.py` | base | 会话持久化（SQLite 按 session_id 存取聊天历史，base 层基础设施；api.py 存档/接续，清洗在 api.py 做） |
| `app/base/quota.py` | base | 每用户每日 token 配额器（成本「跳闸开关」，按用户名/IP 分桶，与限流器同粒度）：quota_allow(user) 超限 fail-closed 拒答（chain 入口在护栏之后查，DAILY_TOKEN_QUOTA=0 不限）、quota_add(user, tokens) 查后结算；事实源=当日 usage 文件按记录的 user 字段过滤（llm 记录带 user，无 user 归 anonymous 桶），内存计数器派生；自身故障 fail-open 放行+告警 |
| `app/knowledge/store.py` | knowledge | ChromaDB 客户端单例 + 共享写锁 `write_lock` |
| `app/knowledge/ingest.py` | knowledge | 句子级切块、文件指纹（MD5）增量入库、删除清理（写路径持锁，同步维护 BM25 索引） |
| `app/knowledge/bm25_index.py` | knowledge | BM25 关键词召回索引（内存倒排索引，jieba 分词；启动从 ChromaDB 全量构建、入库/删除时增量维护，ChromaDB 仍是唯一事实源） |
| `app/knowledge/retriever.py` | knowledge | 混合检索：向量路 ∥ BM25 路 → RRF 按排名融合 → 距离阈值过滤 + 可选 rerank 精排 |
| `app/application/chain.py` | application | Agent 大脑与出口：入口统一校验与配额（_validate_input 长度+注入黑名单秒拒写 guardrail_blocked 留痕 → quota_allow(user) 每用户每日 token 配额超限 fail-closed 拒答写 quota_blocked 留痕，trace_id 入口生成贯穿全链路、qa 与 llm 记录都带 user）、LLM 调用（超时+指数退避重试；重试耗尽按 LLM_FALLBACK_MODELS 降级换模型，只降 429/超时/断连/5xx，llm_fallback 留痕+冷却熔断；用量记录带 cost_usd（三段计价：缓存命中/未命中/输出，MODEL_PRICES 空闲基准价）、run_agent 循环编排（可选 allowed_tools 工具白名单透传工具层）、流式输出管道、引用验证、密钥脱敏、历史清洗 |
| `app/application/tools.py` | application | 工具层：TOOLS 注册表（query_knowledge/list_documents/calculate）、execute_tool_calls 查表分发（allowed_tools 白名单先查权限再执行，越权回灌 tool_not_allowed 并留痕；fail-closed）、片段归一化 _normalize_fragment（转义冒充系统标记的写法）、各工具执行体（AST 白名单安全计算器等）。新增工具 = TOOLS 加说明 + 写执行体 + 注册一行 |
| `app/application/ui.py` | application | Gradio 界面（人的演示出口）、引用来源标注、会话历史管理 |
| `app/application/api.py` | application | FastAPI 服务出口（程序的调用出口）：GET /api/health 探活、POST /api/chat SSE 流式问答（Basic 认证 + 独立限流 + Pydantic 请求校验），与 ui.py 共用 chain 的 Agent 核心，双出口零改动 |
| `tests/eval_set.jsonl` | 测试 | 检索评估用例（库内命中/库外问题） |
| `tests/guardrail_cases.jsonl` | 测试 | 输入护栏攻击样本集（注入话术应拦/相似正常话术不应拦，配 scripts/eval_guardrail.py 回归） |
| `config` | 配置 | 敏感配置（gitignore，严禁提交） |
| `requirements.in` | 配置 | 依赖「意图层」（人改）：直接依赖 + 版本范围 + 用途注释 |
| `requirements.txt` | 配置 | 依赖「锁定层」（uv 生成，勿手改）：直接+传递依赖全量 `==` 精确版本；当前锁定 macOS arm64 + Python 3.12 |
