# 项目根目录下的配置文件解析模块
# 说明：项目根目录（最外层）有个叫 `config` 的文件，
# 里面用「键=值」的格式写着各种设置（比如 LLM 的 API Key、切块大小等）。
# 这个模块负责把它读出来，转换成 Python 变量，供其他文件使用。

import os  # os.environ 用来读环境变量
from pathlib import Path  # Path 用来处理文件路径

# 找到本项目根目录：__file__ 是当前文件（app/base/config.py），
# 往上三级 = base 的上一级 app/，再上一级 = 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_config():
    """把项目根目录下 config 文件里的每一行「键=值」读进一个字典里。

    示例 config 文件内容：
        LLM_API_KEY=sk-xxx
        CHUNK_SIZE=500
    读完后得到：{"LLM_API_KEY": "sk-xxx", "CHUNK_SIZE": "500"}
    """
    cfg = {}
    config_path = PROJECT_ROOT / "config"  # config 文件的完整路径
    if config_path.exists():
        # 逐行读取文件，跳过空行、# 开头的注释行、以及没有 = 的行
        for line in config_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()  # 去掉行首尾的空格
            if not line or line.startswith("#") or "=" not in line:
                continue
            # 按 = 切成两半：左边是键，右边是值；split 的 1 表示最多切 1 次
            # （这样值里面即使有 = 号也不会被切坏，比如 LLM_API_KEY=sk-abc=def）
            k, v = line.split("=", 1)
            cfg[k.strip()] = v.strip()
    return cfg


_CFG = _load_config()  # 模块加载时读一次配置


def _get(key, default=None):
    """按优先级取配置：环境变量 > config 文件 > 默认值。

    用环境变量优先是因为有些工具（比如部署平台）习惯把
    API Key 放在环境变量里，这样优先读它们更安全。
    """
    return os.environ.get(key) or _CFG.get(key, default)


# ---------- 云端 LLM（问答回答用的大语言模型） ----------
LLM_BASE_URL = _get("LLM_BASE_URL", "https://api.deepseek.com")  # API 服务地址
LLM_API_KEY = _get("LLM_API_KEY", "")  # 你的 API 密钥，需要在 config 里填
LLM_MODEL = _get("LLM_MODEL", "deepseek-chat")  # 用哪个模型

# LLM 调用的可靠性参数：
# LLM_TIMEOUT_SECONDS —— 单次请求超时（秒）。LLM 是外部网络服务，不给超时的话
#   网络抖动时请求会无限挂起，界面表现为「卡死不动」。
# LLM_MAX_RETRIES —— 最多额外重试几次（首次调用不算）。
# LLM_RETRY_BACKOFF —— 指数退避的起始等待秒数，第 n 次重试前等
#   backoff * 2**n 秒（默认 2s、4s），避免集中重试打爆本就过载的服务。
LLM_TIMEOUT_SECONDS = int(_get("LLM_TIMEOUT_SECONDS", "60"))
LLM_MAX_RETRIES = int(_get("LLM_MAX_RETRIES", "2"))
LLM_RETRY_BACKOFF = float(_get("LLM_RETRY_BACKOFF", "2"))

# LLM_TEMPERATURE：回答的随机性（0~1）。RAG 问答用低温度（默认 0.3）让回答更稳定；
# 调高更有创造性但也更容易跑题。原来写死在 chain.py 里，现收进配置，遵守
# 「可调参数一律走 config」的项目规则。
LLM_TEMPERATURE = float(_get("LLM_TEMPERATURE", "0.3"))

# ---------- 本地 Embedding（把文字变成向量的模型） ----------
# DEFAULT_EMBEDDING_MODEL：项目历史版本一直用的默认模型。旧版入库数据没有记录
# 模型名，一致性校验靠「当前配置是否还是默认模型」来推断旧数据是否兼容。
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
EMBEDDING_MODEL = _get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

# ---------- HuggingFace 联网设置（仅影响本地 Embedding 模型的加载） ----------
# 本项目 Embedding 必须本地运行，模型应提前下载到 ~/.cache/huggingface。
# HF_OFFLINE=1（默认）强制离线模式：只用本地缓存，绝不联网检查更新——
# 联网检查 huggingface.co 在国内经常连接重置，会让启动卡在重试上。
# 若换新模型需要下载：临时设 HF_OFFLINE=0，并可用
# HF_ENDPOINT=https://hf-mirror.com 走国内镜像加速。
HF_OFFLINE = _get("HF_OFFLINE", "1") == "1"
HF_ENDPOINT = _get("HF_ENDPOINT", "")

# 把上面的配置写进环境变量，huggingface_hub 库会自动读取生效
# （config 模块被 import 时执行，早于任何模型加载，顺序安全）
if HF_OFFLINE:
    os.environ["HF_HUB_OFFLINE"] = "1"
else:
    os.environ.pop("HF_HUB_OFFLINE", None)
if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT

# ---------- RAG 参数 ----------
# CHUNK_SIZE：把文档切成多小块，每块最长多少个字符
# CHUNK_OVERLAP：相邻两块之间重叠多少字符，避免句子被切断导致漏检
RETRIEVE_TOP_K = int(_get("RETRIEVE_TOP_K", "5"))  # 每次提问检索回多少个最相关的片段
CHUNK_SIZE = int(_get("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(_get("CHUNK_OVERLAP", "50"))

# ---------- 检索质量（用 scripts/eval_retrieval.py 标定） ----------
# 余弦距离 = 1 - 相似度，越小越相关。
# 片段与问题的距离超过这个阈值就视为「无关」，直接丢弃；
# 全部被丢弃时检索返回空列表，问答会走「知识库没有相关内容」的分支。
# 标定方法：跑 scripts/eval_retrieval.py，看「库内正确片段」和「库外问题」
# 两个距离分布之间有没有分界，取分界中点（脚本会直接给出推荐值）。
# 实测（bge-small-zh-v1.5 + 当前金标集）：库内命中距离 [0.36, 0.58]，
# 库外问题距离 [0.43, 0.72]，两组重叠——取 0.6 是权衡点：库内全部保留，
# 库外能拦下大部分；若要更准的拒答，启用 RERANK_MODEL 用语义分数判断。
RETRIEVE_DISTANCE_THRESHOLD = float(_get("RETRIEVE_DISTANCE_THRESHOLD", "0.6"))

# ---------- 混合检索（BM25 关键词 + 向量 RRF 融合） ----------
# BM25_ENABLED：是否启用 BM25 关键词召回路。两路每次都并行跑、RRF 融合（不存在"选哪条路"）；
#   向量路擅长语义（同义改写、概念），BM25 路擅长精确词（产品型号、订单号、专有名词）。
#   关闭则回到纯向量检索（对照实验 / 回归排查用）。
BM25_ENABLED = _get("BM25_ENABLED", "1") == "1"
# BM25_TOP_K：BM25 关键词路每次召回多少个候选，参与 RRF 融合
BM25_TOP_K = int(_get("BM25_TOP_K", "20"))
# RRF_K：RRF（倒数排名融合）的平滑常数，公式 score(d) = Σ 1/(RRF_K + rank)。
#   作用是压平头部名次差距——有了它，第 1 名(1/61)和第 2 名(1/62)差距很小，
#   真正的区分度来自「出现在几路里」（两路都命中 ≈ 单路两倍分），防止单路霸权。
#   60 是原论文实验的经验值，无需调。
RRF_K = int(_get("RRF_K", "60"))

# ---------- Agent（Function Calling） ----------
# AGENT_MAX_TOOL_ROUNDS：Agent 循环里模型最多发起几轮工具调用（检索）。
# 防止模型失控反复调工具烧 token；到上限后强制让模型基于已检索到的片段作答。
AGENT_MAX_TOOL_ROUNDS = int(_get("AGENT_MAX_TOOL_ROUNDS", "3"))

# INPUT_MAX_CHARS：输入侧护栏的提问长度上限（字符数）。超长输入直接秒拒、不调 LLM——
# 护栏的性价比逻辑就是「越早拦截越便宜」。与 api.py Pydantic 的 max_length 对齐
# （那边管接口格式语义 422，这边管所有出口统一的安全防线），ui.py 出口由此自动获得保护。
INPUT_MAX_CHARS = int(_get("INPUT_MAX_CHARS", "2000"))

# 可选：交叉编码器精排（rerank）。留空 = 关闭（默认）；
# 填模型名（如 BAAI/bge-reranker-base）启用。启用后链路变成：
# 向量粗召回 RERANK_CANDIDATES 个候选 → reranker 对「问题,片段」逐对打分 → 重排取 Top-K。
# 代价：启用时首次要下载模型（bge-reranker-base 约 1GB），且每次提问多一次推理。
RERANK_MODEL = _get("RERANK_MODEL", "")
RERANK_CANDIDATES = int(_get("RERANK_CANDIDATES", "20"))  # rerank 前先粗召回多少个候选

# HISTORY_TURNS：多轮对话时发给 LLM 的「最近 N 条历史消息」数量。
# 指代消解（"那第二个方案呢？"）几乎总指向最近几轮，太久远的历史对当前问题没帮助，
# 反而白白消耗 token。问题改写和组装 prompt 共用这一个窗口大小。
HISTORY_TURNS = int(_get("HISTORY_TURNS", "6"))

# ---------- 成本配额与模型降级（商用化清单 1.3） ----------
# DAILY_TOKEN_QUOTA：每个用户每日 token 配额，按该用户 LLM 实际消耗的
#   total_tokens 累计（用户 = 用户名/IP，双出口传入；脚本直调不带 user 的
#   调用统一计入 anonymous 桶）。0 = 不限（默认，向后兼容；只记账不拦人）。
# 超限时入口直接拒答（fail-closed）+ 固定提示语 + kind=quota_blocked 留痕。
# 为什么按用户而不是全局：配额的语义是「每个用户的用量上限」——一个用户
# 用超不该把别人的额度吃光（全局配额下先到先得，等于鼓励抢跑）；限流已经
# 是按用户分桶的，配额保持同一粒度才对得上「谁能用多少」的直觉。
DAILY_TOKEN_QUOTA = int(_get("DAILY_TOKEN_QUOTA", "0"))

# LLM_FALLBACK_MODELS：备用模型降级链（逗号分隔，按顺序依次尝试）。
# 空 = 关闭降级（默认，行为与原来完全一致）。主模型重试耗尽仍失败时，
# 才按这条链换模型重试；只在「值得重试」的故障上降级（429/超时/断连/5xx），
# 4xx（密钥错、参数错）换模型也没用，直接抛错。
# 注意：备用模型必须也走 OpenAI 兼容协议、且支持 Function Calling
# （Agent 靠工具调用工作，不支持工具调用的模型会答非所问）。
# 同一服务商的备用模型可直接填模型名（复用 LLM_BASE_URL/API_KEY）；
# 暂不支持给每个备用模型单独配 base_url（出现需求再加）。
LLM_FALLBACK_MODELS = [
    m.strip() for m in _get("LLM_FALLBACK_MODELS", "").split(",") if m.strip()
]

# FALLBACK_COOLDOWN_FAILS / FALLBACK_COOLDOWN_SECONDS：备用模型熔断冷却。
# 连续失败 FALLBACK_COOLDOWN_FAILS 次的模型，摘出 FALLBACK_COOLDOWN_SECONDS
# 秒不再尝试（防止每次问答都在一个挂掉的模型上白白等完整轮重试超时）。
# 冷却期过后自动恢复尝试（半开状态）。内存版，多实例部署时各自独立计数。
FALLBACK_COOLDOWN_FAILS = int(_get("FALLBACK_COOLDOWN_FAILS", "3"))
FALLBACK_COOLDOWN_SECONDS = int(_get("FALLBACK_COOLDOWN_SECONDS", "300"))

# MODEL_PRICES：模型单价表，用于把 token 用量折算成成本（cost_usd）。
# 格式：模型名=缓存命中价,缓存未命中价,输出价（均为每百万 token 的空闲时段
#   基准价，货币单位自定、报表会原样汇总），多模型用 ; 分隔。
# 为什么要按缓存拆分计价：DeepSeek 等服务商对「输入命中缓存」的部分按约
#   1/50 的价格计费（usage 里带命中拆分，见 _cache_hit_tokens），Agent 多轮
#   调用的固定前缀（SYSTEM_PROMPT + 工具表）命中率很高——用单一输入价会把
#   成本算得严重虚高。
# 时段定价说明：高峰时段约为空闲的 2 倍，当前版本不做时段折算——cost_usd
#   按空闲基准价记，高峰期实际成本上界为记录值 ×2（将来要做只需加
#   PEAK_PRICE_FACTOR + 时段窗口；配额判断只认 token 不认金额，此误差只影响报表）。
# 缺价的模型 cost_usd 记 null——只记 null 不记 0，避免报表把「没配置单价」
#   误读成「没花钱」。
# 默认内置 deepseek-flash 的空闲基准价（数值来自官网价目表，价格会变动）；
#   覆盖/追加其它模型：在根目录 config 文件加一行 MODEL_PRICES=...（优先级更高），
#   注意用的是哪个 LLM_MODEL 就要配哪个模型名，否则 cost_usd 仍是 null。
MODEL_PRICES: dict[str, tuple[float, float, float]] = {}
for _item in _get("MODEL_PRICES", "deepseek-flash=0.02,1,4").split(";"):
    if "=" in _item:
        _name, _prices = _item.split("=", 1)
        _parts = [p.strip() for p in _prices.split(",")]
        if len(_parts) == 3:
            try:
                MODEL_PRICES[_name.strip()] = tuple(float(p) for p in _parts)
            except ValueError:
                pass  # 格式错的条目跳过：单价表错不该让服务起不来

# ---------- 服务 ----------
GRADIO_PORT = int(_get("GRADIO_PORT", "7860"))  # 网页界面的端口号

# ---------- 界面安全（登录 + 限流） ----------
# GRADIO_USER / GRADIO_PASSWORD：网页登录账号密码。两个都留空 = 本地开发模式，
# 不启用登录；部署到公网前必须都填上，否则任何人都能白嫖你的 LLM API 额度。
# 密码只写在根目录 config 文件（已 gitignore），严禁写进代码或文档。
GRADIO_USER = _get("GRADIO_USER", "")
GRADIO_PASSWORD = _get("GRADIO_PASSWORD", "")

# GRADIO_RATE_LIMIT_MAX / GRADIO_RATE_LIMIT_WINDOW：滑动窗口限流——
# 每个用户在每个窗口（秒）内最多发起 GRADIO_RATE_LIMIT_MAX 次提问。
# 防的是脚本/机器短时间内打爆 API 额度；正常对话频率远低于这个上限。
GRADIO_RATE_LIMIT_MAX = int(_get("GRADIO_RATE_LIMIT_MAX", "6"))
GRADIO_RATE_LIMIT_WINDOW = int(_get("GRADIO_RATE_LIMIT_WINDOW", "60"))

# ---------- Redis（限流外置，商用化清单 1.2） ----------
# REDIS_URL：滑动窗口限流的共享存储。多实例/多 worker 部署时，进程内存限流
#   各管各的（总限流 = 单实例上限 × 实例数，形同虚设），计数必须外置到 Redis，
#   任意实例的判定结果才一致。默认指向本机 Redis（brew services start redis
#   或 docker run -d -p 6379:6379 redis）。
#   注意：限流器对 Redis 不可用是「纯 fail-open」（放行 + 告警日志，见
#   ratelimit.py）——Redis 挂了服务不会 500，但限流保护同时失效，告警是
#   唯一发现手段，生产环境必须把 app.log 里的 ratelimit 告警接进监控。
REDIS_URL = _get("REDIS_URL", "redis://localhost:6379/0")

# REDIS_TIMEOUT_SECONDS：单次 Redis 命令的连接/读写超时（秒）。限流在每个
#   请求的必经路径上，Redis 卡住不能拖垮主请求——超时后走 fail-open 放行。
REDIS_TIMEOUT_SECONDS = int(_get("REDIS_TIMEOUT_SECONDS", "1"))

# ---------- LLM 响应缓存（商用化清单 1.2 收尾） ----------
# 与限流共用上面这套 Redis（REDIS_URL / REDIS_TIMEOUT_SECONDS），实现见
# app/base/answer_cache.py。缓存是「附加步骤」：Redis 不可用时 fail-open
# （按未命中继续正常问答 + 告警日志），不影响主流程。
# ANSWER_CACHE_ENABLED：缓存总开关（1=开，0=关）。关闭后不查不写、也不做
#   下面的「独立问题改写」——完全不产生额外 LLM 调用。
ANSWER_CACHE_ENABLED = _get("ANSWER_CACHE_ENABLED", "1") == "1"

# SEMANTIC_CACHE_ENABLED：L2 语义层开关（1=开）。L1 精确层始终生效（规范化后
#   文本哈希一致即命中）；L2 在 L1 未命中时再按向量相似度找最相近的已缓存问题。
#   关掉后只剩精确匹配：只省「一字不差再问一遍」的钱，同义改写问法不再命中。
SEMANTIC_CACHE_ENABLED = _get("SEMANTIC_CACHE_ENABLED", "1") == "1"

# SEMANTIC_CACHE_THRESHOLD：L2 语义层命中阈值（余弦相似度，越大越严格）。
#   低于阈值宁可当未命中走正常问答（答错/答非所问的代价 > 省一次 LLM 调用）。
#   标定方法：scripts/eval_cache_threshold.py 在 tests/cache_paraphrase_cases.jsonl
#   （同义改写应命中 / 近似但不同的问题不应命中）上算相似度分布，选「命中同义数
#   - 误命中不同数」最优且偏保守的阈值。当前保持 0.86（不按业界常见 0.8 降）：
#   bge-small-zh-v1.5 实测扩到 18 同义 / 24 不同后，同义命中 6/18、不同误命中 3/24，
#   且不同意图最高分可达 0.9467（「每天最多能问多少次」vs「每分钟最多能问多少次」）
#   ——固定阈值无法把模板化近似句完全分开，抬到 0.9 仍误命中且命中降到 3/18；
#   换 embedding 模型 / 增删用例要重标。
#   注意：现在命中前还有「规则守卫 + LLM 等价判定」二次校验
#   （SEMANTIC_CACHE_VERIFY_ENABLED），阈值可保持不动。
SEMANTIC_CACHE_THRESHOLD = float(_get("SEMANTIC_CACHE_THRESHOLD", "0.86"))

# SEMANTIC_CACHE_VERIFY_ENABLED：L2 语义候选「命中前二次校验」开关（1=开，默认）。
#   为什么需要：固定阈值 0.86 仍会把「每天 vs 每分钟」「启用 vs 关闭」「embedding
#   vs LLM」这类模板近似句判成候选（实测相似度最高 0.9467），单靠调阈值分不开。
#   开启后候选必须依次过两关：
#     ① 规则守卫（base/answer_cache.py，确定性代码）：比对数字/时间粒度/单位/
#        否定/动作方向/英文专有名词/数量限定词等约束槽位，出现冲突直接拒绝；
#     ② LLM 等价判定（chain.py 注入回调）：temperature=0 的小调用只输出 YES/NO，
#        判断意图与约束是否一致，仅明确 YES 才回放。
#   未通过 / 超时 / 解析失败一律 fail-closed 按未命中走正常问答（宁可漏命中不答错）；
#   判定调用照常记 llm_sync 并 quota_add 计入用户每日配额。
#   关闭 = 回到「过阈值即回放」的单阈值行为（对照实验用）。
SEMANTIC_CACHE_VERIFY_ENABLED = _get("SEMANTIC_CACHE_VERIFY_ENABLED", "1") == "1"

# CACHE_VERIFY_TEMPERATURE：LLM 等价判定的采样温度（默认 0，判定要稳定可复现）。
CACHE_VERIFY_TEMPERATURE = float(_get("CACHE_VERIFY_TEMPERATURE", "0"))

# CACHE_VERIFY_MAX_TOKENS：LLM 等价判定的输出 token 上限（默认 256）。
#   解析严格要求整个输出（去空白/标点后）就是 YES 或 NO；拿不到明确结论时
#   按未命中（fail-closed）。
#   为什么不是 8/32：带推理的模型会先把预算花在隐藏思考上，实测 deepseek-flash
#   给 8/32 时常返回空 content（判不了 → 永远未命中），给 256 才稳定只输出 YES/NO。
CACHE_VERIFY_MAX_TOKENS = int(_get("CACHE_VERIFY_MAX_TOKENS", "256"))

# ANSWER_CACHE_TTL_SECONDS：缓存条目过期时间（秒，默认 1 天）。
#   为什么有主动失效（知识库写入/删除时清旧命名空间）还要 TTL：TTL 是兜底——
#   万一失效路径没覆盖到（如 Redis 短暂故障丢了 INCR），旧答案最迟也会自己过期。
ANSWER_CACHE_TTL_SECONDS = int(_get("ANSWER_CACHE_TTL_SECONDS", "86400"))

# ANSWER_CACHE_MAX_ENTRIES：单个缓存命名空间最多保留多少条（LRU 淘汰上限）。
#   超限时按「最近访问时间」最久没被命中的条目先删（命中会刷新访问时间），
#   防止 Redis 内存被缓存无限撑大；容量上限与成本的平衡点按访问量调。
ANSWER_CACHE_MAX_ENTRIES = int(_get("ANSWER_CACHE_MAX_ENTRIES", "500"))

# CACHE_REWRITE_TEMPERATURE：独立问题改写（生成缓存查询 key）的采样温度。
#   改写要的是「稳定可复现」：同一问题每次改写出同一个 key 才可能命中缓存，
#   所以用 0（问答本身仍用 LLM_TEMPERATURE=0.3）。
CACHE_REWRITE_TEMPERATURE = float(_get("CACHE_REWRITE_TEMPERATURE", "0"))

# CACHE_REWRITE_MAX_CHARS：独立问题改写输出的长度上限（字符）。改写模型偶尔
#   不守指令直接「回答问题」（多行长段），这种输出绝不能当缓存 key——超过
#   上限或含换行就按改写失败回退（无历史用原问题 / 有历史本轮跳过缓存）。
CACHE_REWRITE_MAX_CHARS = int(_get("CACHE_REWRITE_MAX_CHARS", "120"))

# ---------- 数据目录 ----------
DOCS_DIR = PROJECT_ROOT / "data" / "docs"  # 放你自己的知识文档（md/txt）
CHROMA_DIR = PROJECT_ROOT / "data" / "chroma"  # ChromaDB 向量数据库的存储位置
LOG_DIR = PROJECT_ROOT / "data" / "logs"  # 日志目录：运行日志 + 问答使用记录
APP_LOG_FILE = LOG_DIR / "app.log"  # 运行日志（logging 输出，按大小自动滚动）
# USAGE_LOG_DIR：问答使用记录（usage）按天分文件所在目录。
# 文件名格式 usage_YYYY-MM-DD.jsonl，每天一个文件——单文件无限增长会撑爆
# 磁盘且按天统计成本要全文件扫描；按天切分后「查昨天花了多少钱」直接读
# 昨天的文件即可。旧版单文件 data/logs/usage.jsonl 保留为历史数据，不再写入。
USAGE_LOG_DIR = LOG_DIR

# SESSIONS_DB_PATH：会话持久化的 SQLite 文件路径。
# 聊天历史按 session_id 存在这里，刷新页面/重连后对话不丢（清单 1.1）。
# 现阶段单进程单机用文件级 SQLite（标准库自带、零运维）；将来多实例部署时
# 换 Redis/Postgres，读写函数签名不变（接口稳定，调用方无感）。
SESSIONS_DB_PATH = _get("SESSIONS_DB_PATH", str(PROJECT_ROOT / "data" / "sessions.db"))
