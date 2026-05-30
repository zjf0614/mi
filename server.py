"""
╔══════════════════════════════════════════════════════════════╗
║          豆包风格智能助手 — 后端服务                          ║
║                                                              ║
║  技术栈：FastAPI + SQLite + DeepSeek API (OpenAI 兼容)       ║
║                                                              ║
║  六大核心能力：                                               ║
║    1. 多轮对话管理 — 新建 / 切换 / 重命名 / 删除             ║
║    2. 流式 SSE 输出 — 打字机效果，逐字推送给前端              ║
║    3. 对话历史持久化 — SQLite 存储，重启服务不丢失           ║
║    4. 自动标题生成 — 第一条消息触发 AI 自动起标题            ║
║    5. 可自定义系统提示 — 每个对话独立设置，点击标题可修改    ║
║    6. 多模型切换 — DeepSeek-V3 / DeepSeek-R1 前端下拉切换    ║
║                                                              ║
║  API 一览（共 7 个接口）：                                    ║
║    GET    /api/conversations        列出所有对话              ║
║    POST   /api/conversations        创建新对话                ║
║    GET    /api/conversations/{id}   获取对话详情 + 消息记录   ║
║    PUT    /api/conversations/{id}   更新标题 / 系统提示词     ║
║    DELETE /api/conversations/{id}   删除对话（级联删消息）    ║
║    POST   /api/chat                 发送消息（SSE 流式响应）  ║
║    GET    /                         返回前端页面              ║
╚══════════════════════════════════════════════════════════════╝
"""
import os
import json
import sqlite3
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from contextlib import contextmanager

# ============================================================
# 第一部分：环境初始化
# ============================================================
# 这一步在服务启动时最先执行，负责：
#   1. 从 .env 文件读取敏感配置（密钥不会硬编码在代码里）
#   2. 创建 FastAPI 应用实例
#   3. 创建 OpenAI 兼容客户端（指向 DeepSeek 服务器）
#   4. 设置数据库路径

# dotenv 的作用：自动读取项目根目录的 .env 文件，
# 把里面的 KEY=VALUE 注入到系统环境变量。
# 这样 API 密钥就不会被提交到 git 仓库。
load_dotenv()

# ⚠️ [选改] 网页标题 — 会出现在浏览器标签页和 /docs API 文档标题栏
app = FastAPI(title="智能助手")

# 创建 API 客户端
# ⚠️ [必改] .env 里变量名如果改了，这里要同步
# 设计说明：DeepSeek 的 API 格式与 OpenAI 完全兼容，
# 所以直接用 openai 官方 SDK，只需把 base_url 指向 DeepSeek。
# 同理，换成通义千问、智谱 GLM、Kimi 等兼容厂商只需改 base_url。
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
)

# ⚠️ [选改] SQLite 数据库文件路径
# 默认放在当前目录，可改为绝对路径如 C:/data/chat.db
# SQLite 的优势：
#   - 零配置，不需要安装数据库服务
#   - 单文件存储，备份就是复制这个文件
#   - 支持标准 SQL，并发读没问题
DB_PATH = "conversations.db"


# ============================================================
# 第二部分：数据库层（SQLite 持久化存储）
# ============================================================
#
# 数据库设计 — 两张表：
#
#   conversations（对话表）
#   ├─ id           自增主键，对话的唯一标识
#   ├─ title        对话标题（用户可重命名，首条消息 AI 自动生成）
#   ├─ system_prompt 系统提示词（定义 AI 的行为和风格）
#   ├─ created_at   创建时间
#   └─ updated_at   最后活跃时间（有新消息时更新，用于排序）
#
#   messages（消息表）
#   ├─ id              自增主键
#   ├─ conversation_id 外键 → conversations.id
#   ├─ role            角色：user（用户）或 assistant（AI）
#   ├─ content         消息正文
#   └─ created_at      发送时间
#
#   关系：conversations 1 ──── N messages（一对多）
#   约束：ON DELETE CASCADE — 删对话自动删所有消息

def init_db():
    """
    初始化数据库表结构
    服务启动时自动调用，CREATE TABLE IF NOT EXISTS 保证幂等性
    （第二次启动不会重复创建，已有数据不受影响）
    """
    with get_db() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                -- ⚠️ [选改] 新对话默认标题（用户可重命名）
                title TEXT DEFAULT '新对话',
                -- ⚠️ [选改] 默认系统提示词 — 定义 AI 的行为和语气
                --   系统提示词的作用举例：
                --     "你是 Python 专家" → AI 会以专家口吻回答编程问题
                --     "用小学生能听懂的话回答" → AI 会简化语言
                --     "你叫小助手，活泼可爱" → AI 会以人设对话
                system_prompt TEXT DEFAULT '你是友好的智能助手，请用中文回答问题。回答清晰、有条理，适当使用 Markdown 格式。',
                created_at TEXT DEFAULT (datetime('now', 'localtime')),
                updated_at TEXT DEFAULT (datetime('now', 'localtime'))
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,        -- 只有两个值：'user' 或 'assistant'
                content TEXT NOT NULL,     -- 完整消息文本，不做截断
                created_at TEXT DEFAULT (datetime('now', 'localtime')),
                -- 外键约束：message 必须属于一个存在的 conversation
                -- ON DELETE CASCADE：删除对话时自动删除其所有消息
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );
        """)


@contextmanager
def get_db():
    """
    数据库连接上下文管理器

    为什么这样设计？
      每次 API 请求都走「获取连接 → 执行 SQL → 提交/回滚 → 关闭」
      避免长连接占用、避免忘记关闭导致连接泄漏。

    row_factory = sqlite3.Row 的作用：
      查询结果默认是 tuple → row[0], row[1] 只能用下标访问
      设为 Row 后 → row['title'], row['content'] 可以用字段名访问
      最关键的是：dict(row) 可以直接转为 Python 字典返回给前端

    PRAGMA foreign_keys = ON 的作用：
      SQLite 默认不检查外键约束！这是一个著名坑。
      必须每次连接都手动开启，否则 ON DELETE CASCADE 不生效。
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()       # 正常结束 → 提交事务
    except Exception:
        conn.rollback()     # 出错了 → 回滚，数据库保持干净
        raise
    finally:
        conn.close()        # 无论如何都要关闭连接


# 启动时立即执行表创建
init_db()


# ============================================================
# 第三部分：Pydantic 数据模型（请求体自动校验）
# ============================================================
# FastAPI + Pydantic 的配合原理：
#   前端发来 JSON → FastAPI 用 Pydantic 模型解析
#   → 类型不对自动返回 422 错误（带详细说明哪个字段有问题）
#   → 校验通过则转为 Python 对象，在函数里直接用 data.xxx 访问
# 不需要手写 if/else 校验逻辑。

class ChatRequest(BaseModel):
    """
    发送消息的请求体结构
    前端 POST /api/chat 时携带的 JSON 格式：
      {
        "conversation_id": 1,     // 可选：继续已有对话
        "message": "你好世界",     // 必填：用户输入
        "model": "deepseek-chat"  // 可选：模型名
      }
    """
    conversation_id: int | None = None
    message: str
    # ⚠️ [选改] 默认模型 — 前端未选模型时自动用这个
    model: str = "deepseek-chat"


class ConversationCreate(BaseModel):
    """
    创建新对话的请求体结构
    前端 POST /api/conversations 时携带：
      {
        "title": "新对话",
        "system_prompt": "你是友好的助手..."
      }
    """
    # ⚠️ [选改] API 创建对话时的默认标题
    title: str = "新对话"
    # ⚠️ [选改] API 创建对话时的默认系统提示词
    system_prompt: str = "你是友好的智能助手，请用中文回答问题。回答清晰、有条理，适当使用 Markdown 格式。"


class ConversationUpdate(BaseModel):
    """
    更新对话的请求体结构
    前端 PUT /api/conversations/{id} 时携带：
      { "title": "新标题" }  或  { "system_prompt": "你是..." }  或两个都传
    所有字段都是可选的，只传要改的那个。
    """
    title: str | None = None
    system_prompt: str | None = None


# ============================================================
# 第四部分：对话管理接口（CRUD 完整）
# ============================================================
# 四个标准 REST 操作：
#   GET    /api/conversations      → 列表（读全部）
#   POST   /api/conversations      → 新建（创建）
#   GET    /api/conversations/{id} → 详情（读单个 + 消息）
#   PUT    /api/conversations/{id} → 更新（改标题/系统提示）
#   DELETE /api/conversations/{id} → 删除（删对话 + 级联删消息）

@app.get("/api/conversations")
def list_conversations():
    """
    [接口 1] 获取所有对话列表

    前端使用场景：
      - 页面加载时调用，渲染左侧边栏对话列表
      - 发送消息后调用，刷新列表（显示新标题）

    排序规则：updated_at DESC — 最近聊过的排最上面

    返回格式：
      [
        {"id": 1, "title": "Python学习", "created_at": "...", "updated_at": "..."},
        {"id": 2, "title": "今天天气", "created_at": "...", "updated_at": "..."}
      ]
    """
    with get_db() as db:
        rows = db.execute(
            "SELECT id, title, created_at, updated_at FROM conversations ORDER BY updated_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/conversations")
def create_conversation(data: ConversationCreate):
    """
    [接口 2] 创建新对话

    前端使用场景：
      - 点击「+ 新对话」按钮
      - 发送第一条消息时（没有 conversation_id，自动创建）

    工作流程：
      1. 在 conversations 表插入一条记录
      2. 返回新生成的 id 给前端
      3. 前端拿到 id 后，后续消息都带上这个 id

    返回格式：{"id": 3, "title": "新对话"}
    """
    with get_db() as db:
        cur = db.execute(
            "INSERT INTO conversations (title, system_prompt) VALUES (?, ?)",
            (data.title, data.system_prompt)
        )
        conv_id = cur.lastrowid   # 获取自增生成的 ID
    return {"id": conv_id, "title": data.title}


@app.get("/api/conversations/{conv_id}")
def get_conversation(conv_id: int):
    """
    [接口 3] 获取某个对话的完整信息

    前端使用场景：
      - 点击左侧某个对话 → 加载它的消息历史
      - 切换对话时调用

    返回两部分数据：
      1. conversation：对话元信息（标题、系统提示词等）
      2. messages：该对话的所有消息（按时间正序）

    404 处理：
      对话不存在时返回 {"detail": "对话不存在"}，
      前端显示 Toast 提示。

    返回格式：
      {
        "conversation": {"id": 1, "title": "...", "system_prompt": "...", ...},
        "messages": [
          {"role": "user", "content": "你好", "created_at": "..."},
          {"role": "assistant", "content": "你好！...", "created_at": "..."}
        ]
      }
    """
    with get_db() as db:
        conv = db.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        if not conv:
            raise HTTPException(status_code=404, detail="对话不存在")
        msgs = db.execute(
            "SELECT role, content, created_at FROM messages WHERE conversation_id = ? ORDER BY id ASC",
            (conv_id,)
        ).fetchall()
    return {
        "conversation": dict(conv),
        "messages": [dict(m) for m in msgs]
    }


@app.put("/api/conversations/{conv_id}")
def update_conversation(conv_id: int, data: ConversationUpdate):
    """
    [接口 4] 更新对话的标题或系统提示词

    前端使用场景：
      - 侧边栏悬停 → 点编辑图标 → 弹出输入框 → 改标题
      - 点击顶部标题 → 弹出编辑弹窗 → 改系统提示词

    巧妙设计：动态 SQL 拼接
      只 UPDATE 前端传了值的字段，没传的保持原样。
      比如只传了 title → SQL = "UPDATE ... SET title = ? WHERE id = ?"
      传了 title + system_prompt → SQL = "UPDATE ... SET title = ?, system_prompt = ? WHERE id = ?"

    安全说明：
      这里的 SQL 拼接是安全的，因为字段名来自 dict keys（代码内部定义），
      不是用户输入。用户输入作为 ? 参数绑定，防止 SQL 注入。
    """
    fields = {}
    if data.title is not None:
        fields["title"] = data.title
    if data.system_prompt is not None:
        fields["system_prompt"] = data.system_prompt
    if not fields:
        return {"ok": True}   # 啥都没传，直接返回

    set_clause = ", ".join(f"{k} = ?" for k in fields)
    values = list(fields.values()) + [conv_id]
    with get_db() as db:
        db.execute(
            f"UPDATE conversations SET {set_clause}, updated_at = datetime('now','localtime') WHERE id = ?",
            values
        )
    return {"ok": True}


@app.delete("/api/conversations/{conv_id}")
def delete_conversation(conv_id: int):
    """
    [接口 5] 删除对话（级联删除所有关联消息）

    前端使用场景：
      - 侧边栏悬停 → 点删除按钮 → confirm 确认 → 调此接口

    级联删除原理：
      建表时定义了 ON DELETE CASCADE，
      SQLite 会自动删除 messages 表中所有 conversation_id = conv_id 的消息，
      不需要手动先删消息再删对话。

    安全机制：
      前端有 confirm() 弹窗二次确认，防止误删。
    """
    with get_db() as db:
        db.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
    return {"ok": True}


# ============================================================
# 第五部分：核心 — 流式聊天（SSE）
# ============================================================
# 这是整个应用的核心接口，完整流程分为 7 步：
#
#   [第1步] 获取或创建对话 — 如果没传 conversation_id 就新建
#   [第2步] 读取历史消息 — 从数据库加载该对话的所有消息
#   [第3步] 保存用户消息 — 先把用户刚发的内容存到数据库
#   [第4步] 构建 API 消息列表 — 系统提示 + 历史 + 新问题
#   [第5步] 自动生成标题 — 如果是第一条消息，让 AI 起名
#   [第6步] 流式调用 + SSE 推送 — 调用 DeepSeek，逐块返回
#   [第7步] 保存 AI 回复 — 流结束后存到数据库
#
# SSE (Server-Sent Events) 原理：
#   HTTP 响应头 Content-Type: text/event-stream
#   服务端一直往连接里写数据，格式为 "data: {json}\n\n"
#   连接保持不断开，直到服务端主动结束。
#   前端用 fetch + ReadableStream 逐行读取。
#   比 WebSocket 简单：单向推送、HTTP 协议、无需握手升级。

@app.post("/api/chat")
async def chat(req: ChatRequest):
    """[接口 6] 流式聊天 — 核心接口"""
    conv_id = req.conversation_id

    # ═══════════════════════════════════════════════════════
    # 第1步：获取或创建对话
    # ═══════════════════════════════════════════════════════
    # 两种情况：
    #   A) 前端传了 conversation_id → 继续已有的对话
    #   B) 前端没传（None）→ 这是新对话的第一条消息，先创建记录
    with get_db() as db:
        if conv_id:
            conv = db.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
            if not conv:
                raise HTTPException(status_code=404, detail="对话不存在")
        else:
            cur = db.execute("INSERT INTO conversations (title) VALUES ('新对话')")
            conv_id = cur.lastrowid
            conv = db.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()

        system_prompt = conv["system_prompt"]
        title = conv["title"]

        # ═══════════════════════════════════════════════════════
        # 第2步：读取该对话的所有历史消息
        # ═══════════════════════════════════════════════════════
        # 按 id ASC 排列，保证对话顺序正确（旧→新）
        history = db.execute(
            "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY id ASC",
            (conv_id,)
        ).fetchall()

        # ═══════════════════════════════════════════════════════
        # 第3步：保存用户消息到数据库
        # ═══════════════════════════════════════════════════════
        # 先存再调 API，保证即使 API 调用失败，用户消息也不会丢失
        db.execute(
            "INSERT INTO messages (conversation_id, role, content) VALUES (?, 'user', ?)",
            (conv_id, req.message)
        )

    # ═══════════════════════════════════════════════════════
    # 第4步：构建 API 请求的完整消息列表
    # ═══════════════════════════════════════════════════════
    # OpenAI 格式要求 messages 是一个数组，
    # system prompt 作为 role="system" 的消息放在第一条。
    # 结构：[system, history_msg1, history_msg2, ..., current_user_msg]
    api_messages = [{"role": "system", "content": system_prompt}]
    for m in history:
        api_messages.append({"role": m["role"], "content": m["content"]})
    api_messages.append({"role": "user", "content": req.message})

    # ═══════════════════════════════════════════════════════
    # 第5步：首条消息 → 自动生成对话标题
    # ═══════════════════════════════════════════════════════
    # 触发条件：history 为空（说明这是该对话的第一条消息）
    # 实现方式：用一个独立的 API 调用，让 AI 根据用户输入生成标题
    # 容错设计：标题生成失败不影响聊天功能（try/except 静默跳过）
    if len(history) == 0:
        try:
            title_resp = client.chat.completions.create(
                model="deepseek-chat",
                max_tokens=30,
                messages=[
                    {"role": "system", "content": "你是标题生成器。"},
                    {"role": "user", "content": f"根据这句话生成一个简短标题（10字以内，只输出标题，不要引号）：{req.message}"}
                ],
                temperature=0.3,
            )
            new_title = title_resp.choices[0].message.content.strip().strip("。，.《》\"\"''")
            if new_title:
                with get_db() as db:
                    db.execute("UPDATE conversations SET title = ? WHERE id = ?", (new_title, conv_id))
                title = new_title
        except Exception:
            pass

    # ═══════════════════════════════════════════════════════
    # 第6步：流式生成 + SSE 推送给前端
    # ═══════════════════════════════════════════════════════
    async def generate():
        """
        Python 异步生成器函数
        FastAPI 的 StreamingResponse 会逐一 yield 出去，
        每个 yield 的内容立即推送给前端，不等全部完成。
        这就是「打字机效果」的实现原理。
        """
        full_response = ""
        try:
            stream = client.chat.completions.create(
                model=req.model,
                # ⚠️ [选改] max_tokens — 控制回复长度上限
                #   4096 ≈ 3000 汉字（1 个汉字 ≈ 1.3 token）
                #   改小：省钱、回复快，但长回答会被截断
                #   改大：回复更完整，但等待时间更长
                max_tokens=4096,
                messages=api_messages,
                stream=True,
                # ⚠️ [选改] temperature — 控制输出随机性/创意度
                #   0.0~0.3：精确、确定（代码、翻译、数学题）
                #   0.7~1.0：平衡（通用闲聊，当前默认值）
                #   1.0~2.0：天马行空（创意写作、头脑风暴）
                temperature=0.7,
            )

            # 遍历流式响应 — 每个 chunk 包含一小段新生成的文字
            for chunk in stream:
                # delta.content 是本 chunk 新增的文字
                # 可能为 None（如首尾控制帧），需要判断
                delta = chunk.choices[0].delta if chunk.choices else None
                if delta and delta.content:
                    text = delta.content
                    full_response += text
                    # 包装成 SSE 格式发给前端
                    # ensure_ascii=False 保证中文不变成 \uXXXX 转义序列
                    yield f"data: {json.dumps({'type': 'text', 'content': text}, ensure_ascii=False)}\n\n"

            # ═══════════════════════════════════════════════════════
            # 第7步：保存 AI 回复 + 更新时间戳
            # ═══════════════════════════════════════════════════════
            # 流结束后才存库 — 因为需要完整的回复文本
            with get_db() as db:
                db.execute(
                    "INSERT INTO messages (conversation_id, role, content) VALUES (?, 'assistant', ?)",
                    (conv_id, full_response)
                )
                db.execute(
                    "UPDATE conversations SET updated_at = datetime('now','localtime') WHERE id = ?",
                    (conv_id,)
                )

            # 通知前端：流结束，附带 conversation_id 和最终标题
            yield f"data: {json.dumps({'type': 'done', 'conversation_id': conv_id, 'title': title}, ensure_ascii=False)}\n\n"

        except Exception as e:
            # 出错时通过 SSE 通知前端，而不是直接报 500 让前端感知不到
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)}, ensure_ascii=False)}\n\n"

    # StreamingResponse 是 FastAPI 内置的流式响应类
    # 与普通 Response 的区别：不会等 generate() 执行完才响应，
    # 而是每 yield 一次就 flush 一次数据到 TCP 连接。
    return StreamingResponse(generate(), media_type="text/event-stream")


# ============================================================
# 第六部分：静态文件服务
# ============================================================

# 把 static/ 目录挂载到 /static/ URL 路径
#   浏览器访问 http://localhost:8000/static/style.css
#   → FastAPI 读取 static/style.css 文件并返回
#   → 前端 HTML 里 <link href="/static/style.css"> 就能正确加载
# 没有这一行，CSS 和 JS 文件全部 404，页面是白屏！
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    """
    [接口 7] 首页 — 返回前端单页面 HTML

    所有前端资源引用路径：
      /                     → static/index.html（本接口）
      /static/style.css     → static/style.css（由上面的 mount 处理）
      /static/app.js        → static/app.js（由上面的 mount 处理）
      /api/conversations    → 对话列表 API
      /api/chat             → 聊天 API
    """
    return FileResponse("static/index.html")


# ============================================================
# 第七部分：服务启动
# ============================================================

if __name__ == "__main__":
    """
    启动方式（二选一）：

    方式一：直接运行
      python server.py

    方式二：开发模式（代码改动自动重启）
      uvicorn server:app --reload --host 0.0.0.0 --port 8000

    访问地址：
      本机：http://localhost:8000
      局域网：http://<你的局域网IP>:8000（因为 host="0.0.0.0"）

    FastAPI 自带交互式 API 文档（开发调试用）：
      http://localhost:8000/docs      ← Swagger UI（可直接在网页上测试 API）
      http://localhost:8000/redoc    ← ReDoc（只读文档，更美观）
    """
    import uvicorn

    # ⚠️ [选改] host — 监听地址
    #   "0.0.0.0" = 监听所有网卡（局域网内其他设备可访问）
    #   "127.0.0.1" = 仅本机能访问（更安全，对外不可见）
    # ⚠️ [选改] port — 监听端口
    #   8000 是默认值，冲突时改成 8080 / 3000 等
    uvicorn.run(app, host="0.0.0.0", port=8000)
