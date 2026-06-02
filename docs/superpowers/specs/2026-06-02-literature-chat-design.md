# 文献对话功能设计

> 日期: 2026-06-02
> 状态: 已批准

## 目标

为半导体文献分类系统增加"基于文献对话"功能：用户可以上传多篇 PDF 文献，围绕文献内容进行自由问答，AI 结合文献原文和半导体领域专业知识回答。

## 需求

- 混合模式：可以对单篇 PDF 提问，也可以针对已加载的分类规则体系提问
- 多篇文献共享一个会话
- 纯前端内存会话，关闭页面即丢失，无需登录
- AI 回答结合文献内容 + 半导体领域知识增强，需标明引用来源

## 架构：RAG 检索 + 对话

```
用户上传PDF → PDF提取文本 → 文献切分 → 嵌入文献向量库 → 保存元数据
                                                                    ↓
用户提问 → [1] 文献向量库检索相关段落                               [2] 规则向量库检索相关规则
              ↓                                                     ↓
          合并检索结果 + 对话历史（最近10轮） → LLM 流式回答 → SSE 返回前端
```

选择理由：
- 复用已有 RAG 架构（RuleVectorStore、DashScopeEmbeddings、splitter）
- 支持多篇文献，不受单篇长度限制
- token 消耗可控，只检索相关片段
- 能同时引用文献原文和分类规则

## 后端模块

### 新增模块

| 模块 | 路径 | 职责 |
|------|------|------|
| DocumentVectorStore | `app/rag/doc_vectorstore.py` | 文献向量库：构建、检索、清除 |
| DocumentChat | `app/agent/doc_chat.py` | 文献对话核心：双库检索 + 历史 + LLM 流式调用 |
| Chat Prompts | `app/agent/prompts.py` 追加 | 文献对话 system prompt |
| Chat Schemas | `app/models/schemas.py` 追加 | ChatMessage, ChatRequest, ChatSource, DocMeta |

### DocumentVectorStore

```python
class DocumentVectorStore:
    """文献向量库 — 支持多篇文献的切分、嵌入和检索。"""

    _vectorstore: FAISS | None
    _documents: dict[str, DocMeta]  # doc_id → {filename, chunk_count, added_at}

    def add_document(self, text: str, filename: str) -> str
        # 切分文献 → 嵌入 → 追加到 FAISS（带 metadata doc_id, filename）
        # 返回 doc_id

    def retrieve(self, query: str, top_k: int = 6) -> list[ChatSource]
        # 检索相关片段，返回原文 + 来源文献名 + 片段序号

    def clear(self) -> None
        # 清空所有文献和向量索引

    @property
    def document_list(self) -> list[DocMeta]
        # 返回已加载文献列表
```

FAISS 不原生支持单文档删除，`clear()` 清空全部即可。文献切分复用 `split_rules_text` 的逻辑（同参数的 RecursiveCharacterTextSplitter）。

### DocumentChat

```python
class DocumentChat:
    """基于文献的对话引擎。"""

    _llm: ChatOpenAI
    _doc_store: DocumentVectorStore
    _rule_store: RuleVectorStore  # 已有，只读

    async def chat(self, question: str, history: list[ChatMessage]) -> AsyncGenerator[str, None]
        # 1. 文献库检索 top_k=6 片段
        # 2. 规则库检索 top_k=4 片段（如已加载）
        # 3. 拼装 prompt: system + 检索结果 + 历史 + 问题
        # 4. LLM 流式生成，yield 文本片段
```

### 数据模型

```python
class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class ChatRequest(BaseModel):
    question: str
    history: list[ChatMessage] = Field(default_factory=list)

class ChatSource(BaseModel):
    content: str        # 检索到的原文片段
    filename: str       # 来源文献文件名
    chunk_index: int    # 片段序号

class DocMeta(BaseModel):
    doc_id: str
    filename: str
    chunk_count: int
    added_at: str       # ISO 格式时间戳
```

### API 端点

| Method | Path | 功能 | 响应 |
|--------|------|------|------|
| POST | `/chat/documents` | 上传 PDF 到对话上下文 | `{doc_id, filename, chunk_count}` |
| POST | `/chat` | 发送消息获取 AI 回答 | SSE 流式 `text/event-stream` |
| POST | `/chat/clear` | 清除文献和对话上下文 | `{message}` |
| GET | `/chat/documents` | 查看已加载文献列表 | `{documents: [DocMeta]}` |

### 对话 Prompt

```
你是一位拥有20年从业经验的资深半导体技术情报分析师。用户将就半导体领域文献向你提问。

## 回答原则

1. 优先基于提供的文献内容回答，引用原文时标注来源文献名
2. 可以结合半导体领域专业知识补充，但需明确标明"补充知识"
3. 如果文献中没有相关信息，如实告知并尝试从专业角度给出见解
4. 引用分类规则时，标注"依据分类规则"

## 检索到的文献片段
{doc_sources}

## 检索到的分类规则
{rule_sources}

## 对话历史
{history}
```

## 前端界面

### Tab 切换

页面顶部增加「分类」/「文献对话」两个 Tab，切换时显示对应面板。

### 文献对话页布局

- **左侧 (2/5)**：
  - 已加载文献列表（文件名 + 删除按钮）
  - 添加文献按钮（拖拽/点击上传 PDF）
  - 分类规则状态卡片（复用已有）
  - 底部「清空对话」按钮

- **右侧 (3/5)**：
  - 对话消息区域（聊天气泡样式，AI 回答流式显示，支持 Markdown 渲染）
  - 底部输入框（Enter 发送，Shift+Enter 换行）+ 发送按钮

### 交互

- 上传 PDF 后自动提取文本并嵌入，左侧显示文献条目
- AI 回答使用 SSE 流式显示
- 清空对话：清除文献向量库 + 前端消息历史
- 无文献时提问，AI 基于规则库 + 领域知识回答

## 文件变更清单

| 操作 | 文件 |
|------|------|
| 新增 | `app/rag/doc_vectorstore.py` |
| 新增 | `app/agent/doc_chat.py` |
| 修改 | `app/agent/prompts.py` — 追加 DOC_CHAT_SYSTEM_PROMPT |
| 修改 | `app/models/schemas.py` — 追加 ChatMessage, ChatRequest, ChatSource, DocMeta |
| 修改 | `app/api/routes.py` — 追加 /chat/* 端点 |
| 修改 | `static/index.html` — Tab 切换 + 文献对话面板 |

## 不在范围内

- 用户登录 / 会话持久化
- 文献向量库磁盘持久化（仅在内存中）
- 单篇文献删除（仅支持全部清空）
- 多用户并发会话隔离
