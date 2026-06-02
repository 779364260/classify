# 文献对话功能实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a literature chat feature where users upload PDFs and converse with an AI that answers based on document content + classification rules + semiconductor domain knowledge.

**Architecture:** RAG-based chat with dual vector stores — a new in-memory `DocumentVectorStore` for literature chunks alongside the existing `RuleVectorStore`. User questions trigger retrieval from both stores, then results + chat history are sent to the LLM for streaming response via SSE.

**Tech Stack:** FastAPI, LangChain (ChatOpenAI, FAISS), PyMuPDF, SSE (StreamingResponse), vanilla JS + Tailwind CSS

---

## File Structure

| Operation | File | Responsibility |
|-----------|------|----------------|
| Modify | `app/models/schemas.py` | Add ChatMessage, ChatRequest, ChatSource, DocMeta models |
| Create | `app/rag/doc_vectorstore.py` | Document vector store: add docs, retrieve, clear |
| Modify | `app/agent/prompts.py` | Add DOC_CHAT_SYSTEM_PROMPT |
| Create | `app/agent/doc_chat.py` | Chat engine: dual retrieval + history + streaming LLM |
| Modify | `app/api/routes.py` | Add /chat/documents, /chat, /chat/clear endpoints |
| Modify | `static/index.html` | Tab UI + chat panel + SSE streaming |
| Create | `tests/test_doc_chat.py` | Tests for DocumentVectorStore, DocumentChat, chat API |

---

### Task 1: Data Models

**Files:**
- Modify: `app/models/schemas.py`
- Test: `tests/test_agent.py` (existing — will validate imports)

- [ ] **Step 1: Add chat models to schemas.py**

Append the following to `app/models/schemas.py` (after the existing `BatchClassificationResponse` class):

```python
from typing import Literal


class ChatMessage(BaseModel):
    """对话消息。"""

    role: Literal["user", "assistant"] = Field(description="消息角色")
    content: str = Field(description="消息内容")


class ChatRequest(BaseModel):
    """对话请求。"""

    question: str = Field(description="用户提问")
    history: list[ChatMessage] = Field(
        description="对话历史", default_factory=list
    )


class ChatSource(BaseModel):
    """检索到的文献片段来源。"""

    content: str = Field(description="原文片段")
    filename: str = Field(description="来源文献文件名")
    chunk_index: int = Field(description="片段序号")


class DocMeta(BaseModel):
    """已加载文献的元信息。"""

    doc_id: str = Field(description="文献唯一标识")
    filename: str = Field(description="文件名")
    chunk_count: int = Field(description="切分片段数")
    added_at: str = Field(description="添加时间 ISO 格式")
```

Also add the `Literal` import at the top — replace the existing first line:

```python
from typing import Literal

from pydantic import BaseModel, Field
```

- [ ] **Step 2: Verify imports work**

Run: `python -c "from app.models.schemas import ChatMessage, ChatRequest, ChatSource, DocMeta; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add app/models/schemas.py
git commit -m "feat: add chat data models (ChatMessage, ChatRequest, ChatSource, DocMeta)"
```

---

### Task 2: DocumentVectorStore

**Files:**
- Create: `app/rag/doc_vectorstore.py`
- Test: `tests/test_doc_chat.py`

- [ ] **Step 1: Write failing tests for DocumentVectorStore**

Create `tests/test_doc_chat.py`:

```python
# tests/test_doc_chat.py
import pytest
from unittest.mock import MagicMock
from app.rag.doc_vectorstore import DocumentVectorStore
from app.models.schemas import DocMeta


@pytest.fixture
def mock_embeddings():
    """创建 mock Embedding 对象。"""
    emb = MagicMock()
    emb.embed_query.return_value = [0.1] * 1536
    emb.embed_documents.return_value = [[0.1] * 1536] * 3
    return emb


def test_doc_vectorstore_initial_state(mock_embeddings):
    """初始状态应无文献且 is_loaded 为 False。"""
    store = DocumentVectorStore(mock_embeddings)
    assert store.is_loaded is False
    assert store.document_list == []


def test_doc_vectorstore_add_document(mock_embeddings):
    """添加文献后 is_loaded 应为 True，document_list 非空。"""
    store = DocumentVectorStore(mock_embeddings)
    doc_id = store.add_document("这是第一页内容。\n\n这是第二页内容。", "test.pdf")
    assert store.is_loaded is True
    assert len(store.document_list) == 1
    assert store.document_list[0].doc_id == doc_id
    assert store.document_list[0].filename == "test.pdf"
    assert store.document_list[0].chunk_count > 0


def test_doc_vectorstore_retrieve(mock_embeddings):
    """添加文献后检索应返回 ChatSource 列表。"""
    store = DocumentVectorStore(mock_embeddings)
    store.add_document("Silicon wafer bow measurement technique.", "wafer.pdf")
    results = store.retrieve("wafer bow")
    assert isinstance(results, list)
    # 检索结果应至少包含一条
    assert len(results) >= 1
    assert hasattr(results[0], "content")
    assert hasattr(results[0], "filename")
    assert results[0].filename == "wafer.pdf"


def test_doc_vectorstore_retrieve_without_docs(mock_embeddings):
    """无文献时检索应返回空列表。"""
    store = DocumentVectorStore(mock_embeddings)
    results = store.retrieve("query")
    assert results == []


def test_doc_vectorstore_clear(mock_embeddings):
    """清空后 is_loaded 应为 False，document_list 为空。"""
    store = DocumentVectorStore(mock_embeddings)
    store.add_document("Some content here.", "doc.pdf")
    assert store.is_loaded is True
    store.clear()
    assert store.is_loaded is False
    assert store.document_list == []


def test_doc_vectorstore_multiple_docs(mock_embeddings):
    """多篇文献应累加到同一向量库。"""
    store = DocumentVectorStore(mock_embeddings)
    store.add_document("First document about SOI wafers.", "doc1.pdf")
    store.add_document("Second document about DRAM fabrication.", "doc2.pdf")
    assert len(store.document_list) == 2
    assert store.document_list[0].filename == "doc1.pdf"
    assert store.document_list[1].filename == "doc2.pdf"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_doc_chat.py -v -k "doc_vectorstore" 2>&1 | head -20`
Expected: `ModuleNotFoundError: No module named 'app.rag.doc_vectorstore'`

- [ ] **Step 3: Implement DocumentVectorStore**

Create `app/rag/doc_vectorstore.py`:

```python
# app/rag/doc_vectorstore.py
import uuid
from datetime import datetime, timezone

from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings

from app.config import get_settings
from app.models.schemas import ChatSource, DocMeta


class DocumentVectorStore:
    """文献向量库 — 支持多篇文献的切分、嵌入和检索。

    与 RuleVectorStore 并行，用于存储文献切分片段。
    纯内存，不做磁盘持久化。
    """

    def __init__(self, embeddings: Embeddings):
        self._embeddings = embeddings
        self._vectorstore: FAISS | None = None
        self._documents: dict[str, DocMeta] = {}

    @property
    def is_loaded(self) -> bool:
        return self._vectorstore is not None

    @property
    def document_list(self) -> list[DocMeta]:
        return list(self._documents.values())

    def add_document(self, text: str, filename: str) -> str:
        """将文献文本切分并嵌入向量库。

        Args:
            text: 文献全文
            filename: 文件名（用于检索结果标注来源）

        Returns:
            doc_id: 文献唯一标识
        """
        settings = get_settings()
        doc_id = uuid.uuid4().hex[:12]

        # 切分文献
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", "。", "；", "，", " ", ""],
            length_function=len,
        )
        chunks = [c for c in splitter.split_text(text) if c.strip()]

        if not chunks:
            raise ValueError("文献切分后无有效内容，可能是扫描件或加密文件")

        # 构建 metadata
        metadatas = [
            {"doc_id": doc_id, "filename": filename, "chunk_index": i}
            for i in range(len(chunks))
        ]

        # 追加到已有向量库，或新建
        if self._vectorstore is None:
            self._vectorstore = FAISS.from_texts(
                texts=chunks,
                embedding=self._embeddings,
                metadatas=metadatas,
            )
        else:
            self._vectorstore.add_texts(
                texts=chunks,
                metadatas=metadatas,
            )

        # 记录文献元信息
        self._documents[doc_id] = DocMeta(
            doc_id=doc_id,
            filename=filename,
            chunk_count=len(chunks),
            added_at=datetime.now(timezone.utc).isoformat(),
        )

        return doc_id

    def retrieve(self, query: str, top_k: int = 6) -> list[ChatSource]:
        """检索与查询最相关的文献片段。

        Args:
            query: 用户提问
            top_k: 返回的最大片段数

        Returns:
            ChatSource 列表，包含原文、来源文件名和片段序号
        """
        if self._vectorstore is None:
            return []

        results = self._vectorstore.similarity_search(query, k=top_k)
        sources = []
        for doc in results:
            meta = doc.metadata
            sources.append(
                ChatSource(
                    content=doc.page_content,
                    filename=meta.get("filename", "未知"),
                    chunk_index=meta.get("chunk_index", 0),
                )
            )
        return sources

    def clear(self) -> None:
        """清空所有文献和向量索引。"""
        self._vectorstore = None
        self._documents.clear()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_doc_chat.py -v -k "doc_vectorstore"`
Expected: All 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add app/rag/doc_vectorstore.py tests/test_doc_chat.py
git commit -m "feat: add DocumentVectorStore for literature chat"
```

---

### Task 3: Chat Prompt

**Files:**
- Modify: `app/agent/prompts.py`

- [ ] **Step 1: Add DOC_CHAT_SYSTEM_PROMPT to prompts.py**

Append the following to `app/agent/prompts.py` (after the existing `CLASSIFICATION_PROMPT`):

```python

DOC_CHAT_SYSTEM_PROMPT = """你是一位拥有20年从业经验的资深半导体技术情报分析师。用户将就半导体领域文献向你提问。

## 回答原则

1. 优先基于提供的文献内容回答，引用原文时标注来源文献名（如"根据 doc1.pdf"）
2. 可以结合半导体领域专业知识补充，但需明确标明"[补充知识]"
3. 如果文献中没有相关信息，如实告知并尝试从专业角度给出见解
4. 引用分类规则时，标注"[依据分类规则]"
5. 回答需条理清晰，必要时使用分点列举

## 检索到的文献片段

{doc_sources}

## 检索到的分类规则

{rule_sources}"""
```

- [ ] **Step 2: Verify import works**

Run: `python -c "from app.agent.prompts import DOC_CHAT_SYSTEM_PROMPT; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add app/agent/prompts.py
git commit -m "feat: add DOC_CHAT_SYSTEM_PROMPT for literature chat"
```

---

### Task 4: DocumentChat Engine

**Files:**
- Create: `app/agent/doc_chat.py`
- Test: `tests/test_doc_chat.py` (append tests)

- [ ] **Step 1: Write failing tests for DocumentChat**

Append the following tests to `tests/test_doc_chat.py`:

```python
import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from app.agent.doc_chat import DocumentChat
from app.models.schemas import ChatMessage, ChatSource


@pytest.fixture
def mock_doc_store():
    store = MagicMock()
    store.is_loaded = True
    store.retrieve.return_value = [
        ChatSource(content="SOI wafer bonding process...", filename="soi.pdf", chunk_index=0),
    ]
    return store


@pytest.fixture
def mock_rule_store():
    store = MagicMock()
    store.is_loaded = True
    store.retrieve.return_value = ["SOI键合工艺归入Fab/SOI类"]
    return store


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.astream = AsyncMock()
    return llm


def test_doc_chat_init(mock_llm, mock_doc_store, mock_rule_store):
    """DocumentChat 应成功初始化。"""
    chat = DocumentChat(llm=mock_llm, doc_store=mock_doc_store, rule_store=mock_rule_store)
    assert chat is not None


@pytest.mark.asyncio
async def test_doc_chat_calls_retrieve(mock_llm, mock_doc_store, mock_rule_store):
    """chat() 应调用文献库和规则库的 retrieve。"""
    # 模拟 LLM 流式返回
    async def fake_astream(*args, **kwargs):
        chunk = MagicMock()
        chunk.content = "这是回答"
        yield chunk

    mock_llm.astream = fake_astream

    chat = DocumentChat(llm=mock_llm, doc_store=mock_doc_store, rule_store=mock_rule_store)
    chunks = []
    async for chunk in chat.chat("什么是SOI键合？", []):
        chunks.append(chunk)

    mock_doc_store.retrieve.assert_called_once()
    mock_rule_store.retrieve.assert_called_once()


@pytest.mark.asyncio
async def test_doc_chat_streaming_output(mock_llm, mock_doc_store, mock_rule_store):
    """chat() 应以 AsyncGenerator 流式返回文本。"""
    async def fake_astream(*args, **kwargs):
        for text in ["这是", "流式", "回答"]:
            chunk = MagicMock()
            chunk.content = text
            yield chunk

    mock_llm.astream = fake_astream

    chat = DocumentChat(llm=mock_llm, doc_store=mock_doc_store, rule_store=mock_rule_store)
    result_parts = []
    async for part in chat.chat("你好", []):
        result_parts.append(part)

    assert "".join(result_parts) == "这是流式回答"


@pytest.mark.asyncio
async def test_doc_chat_with_history(mock_llm, mock_doc_store, mock_rule_store):
    """chat() 应将对话历史拼入 prompt。"""
    prompt_captured = {}

    async def fake_astream(messages, **kwargs):
        prompt_captured["messages"] = messages
        chunk = MagicMock()
        chunk.content = "回答"
        yield chunk

    mock_llm.astream = fake_astream

    history = [
        ChatMessage(role="user", content="之前的问题"),
        ChatMessage(role="assistant", content="之前的回答"),
    ]

    chat = DocumentChat(llm=mock_llm, doc_store=mock_doc_store, rule_store=mock_rule_store)
    async for _ in chat.chat("新问题", history):
        pass

    # messages 应包含历史消息
    msgs = prompt_captured["messages"]
    assert len(msgs) >= 3  # system + history(2) + new question


@pytest.mark.asyncio
async def test_doc_chat_no_rule_store(mock_llm, mock_doc_store):
    """规则库未加载时仍应正常工作（仅用文献库）。"""
    mock_rule_store_no_rules = MagicMock()
    mock_rule_store_no_rules.is_loaded = False

    async def fake_astream(*args, **kwargs):
        chunk = MagicMock()
        chunk.content = "回答"
        yield chunk

    mock_llm.astream = fake_astream

    chat = DocumentChat(llm=mock_llm, doc_store=mock_doc_store, rule_store=mock_rule_store_no_rules)
    result = []
    async for part in chat.chat("问题", []):
        result.append(part)

    assert "".join(result) == "回答"
    mock_rule_store_no_rules.retrieve.assert_not_called()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_doc_chat.py -v -k "doc_chat" 2>&1 | head -20`
Expected: `ModuleNotFoundError: No module named 'app.agent.doc_chat'`

- [ ] **Step 3: Implement DocumentChat**

Create `app/agent/doc_chat.py`:

```python
# app/agent/doc_chat.py
import logging
from typing import AsyncGenerator

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from app.agent.prompts import DOC_CHAT_SYSTEM_PROMPT
from app.config import get_settings
from app.models.schemas import ChatMessage, ChatSource
from app.rag.doc_vectorstore import DocumentVectorStore
from app.rag.vectorstore import RuleVectorStore

logger = logging.getLogger(__name__)


class DocumentChat:
    """基于文献的对话引擎。

    使用双库 RAG 检索 + LLM 流式对话。
    """

    def __init__(
        self,
        llm: ChatOpenAI,
        doc_store: DocumentVectorStore,
        rule_store: RuleVectorStore,
    ):
        self._llm = llm
        self._doc_store = doc_store
        self._rule_store = rule_store

    async def chat(
        self,
        question: str,
        history: list[ChatMessage],
    ) -> AsyncGenerator[str, None]:
        """流式对话。

        Args:
            question: 用户提问
            history: 对话历史（前端维护）

        Yields:
            LLM 生成的文本片段
        """
        settings = get_settings()

        # 1. 文献库检索
        doc_sources: list[ChatSource] = []
        if self._doc_store.is_loaded:
            doc_sources = self._doc_store.retrieve(question, top_k=6)

        # 2. 规则库检索（仅当规则已加载时）
        rule_sources: list[str] = []
        if self._rule_store.is_loaded:
            rule_sources = self._rule_store.retrieve(question, top_k=4)

        # 3. 格式化检索结果
        doc_sources_text = self._format_doc_sources(doc_sources)
        rule_sources_text = self._format_rule_sources(rule_sources)

        # 4. 构造 system prompt
        system_content = DOC_CHAT_SYSTEM_PROMPT.format(
            doc_sources=doc_sources_text,
            rule_sources=rule_sources_text,
        )

        # 5. 构造消息列表
        messages: list = [SystemMessage(content=system_content)]

        # 限制历史轮数
        max_history_pairs = settings.chat_max_history_pairs
        recent_history = history[-(max_history_pairs * 2):]
        for msg in recent_history:
            if msg.role == "user":
                messages.append(HumanMessage(content=msg.content))
            else:
                messages.append(AIMessage(content=msg.content))

        # 追加当前问题
        messages.append(HumanMessage(content=question))

        # 6. 流式调用 LLM
        async for chunk in self._llm.astream(messages):
            if chunk.content:
                yield chunk.content

    @staticmethod
    def _format_doc_sources(sources: list[ChatSource]) -> str:
        """格式化文献检索结果。"""
        if not sources:
            return "（未检索到相关文献片段）"
        parts = []
        for s in sources:
            parts.append(f"[{s.filename} 片段{s.chunk_index}]\n{s.content}")
        return "\n\n".join(parts)

    @staticmethod
    def _format_rule_sources(sources: list[str]) -> str:
        """格式化规则检索结果。"""
        if not sources:
            return "（未检索到相关分类规则）"
        parts = []
        for i, s in enumerate(sources, 1):
            parts.append(f"[规则片段 {i}]\n{s}")
        return "\n\n".join(parts)
```

- [ ] **Step 4: Add chat_max_history_pairs to Settings**

In `app/config.py`, add the field after `low_confidence_threshold`:

```python
    # 对话历史最大轮数（1轮 = 1问1答）
    chat_max_history_pairs: int = 10
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_doc_chat.py -v`
Expected: All 11 tests PASS (6 vectorstore + 5 chat)

- [ ] **Step 6: Commit**

```bash
git add app/agent/doc_chat.py app/config.py tests/test_doc_chat.py
git commit -m "feat: add DocumentChat engine with dual-RAG and streaming"
```

---

### Task 5: Chat API Routes

**Files:**
- Modify: `app/api/routes.py`
- Test: `tests/test_doc_chat.py` (append tests)

- [ ] **Step 1: Write failing tests for chat API**

Append to `tests/test_doc_chat.py`:

```python
from fastapi.testclient import TestClient
from app.main import app
import app.api.routes as routes_module


@pytest.fixture
def chat_client():
    """创建测试客户端，并在测试后清理聊天状态。"""
    routes_module._doc_store = None
    routes_module._doc_chat = None
    yield TestClient(app)
    routes_module._doc_store = None
    routes_module._doc_chat = None


def test_chat_documents_upload(chat_client):
    """上传文献到对话上下文应返回 doc_id。"""
    mock_vs = MagicMock()
    mock_vs.is_loaded = False
    mock_vs.chunk_count = 0
    mock_vs.document_count = 0
    mock_vs.last_updated = None

    mock_doc_store = MagicMock()
    mock_doc_store.add_document.return_value = "abc123"
    mock_doc_store.document_list = []

    with patch("app.api.routes.create_embeddings"), \
         patch("app.api.routes.RuleVectorStore", return_value=mock_vs), \
         patch("app.api.routes.DocumentVectorStore", return_value=mock_doc_store), \
         patch("app.api.routes.extract_text_from_bytes", return_value="fake text"):
        response = chat_client.post(
            "/chat/documents",
            files={"file": ("test.pdf", b"fake pdf", "application/pdf")},
        )
        assert response.status_code == 200
        data = response.json()
        assert "doc_id" in data
        assert data["filename"] == "test.pdf"


def test_chat_documents_list(chat_client):
    """查看已加载文献列表。"""
    mock_doc_store = MagicMock()
    mock_doc_store.document_list = []

    with patch("app.api.routes.DocumentVectorStore", return_value=mock_doc_store):
        routes_module._doc_store = mock_doc_store
        response = chat_client.get("/chat/documents")
        assert response.status_code == 200
        data = response.json()
        assert "documents" in data


def test_chat_clear(chat_client):
    """清空对话上下文。"""
    mock_doc_store = MagicMock()

    with patch("app.api.routes.DocumentVectorStore", return_value=mock_doc_store):
        routes_module._doc_store = mock_doc_store
        response = chat_client.post("/chat/clear")
        assert response.status_code == 200
        mock_doc_store.clear.assert_called_once()


def test_chat_documents_non_pdf(chat_client):
    """上传非 PDF 文件应返回 422。"""
    response = chat_client.post(
        "/chat/documents",
        files={"file": ("test.txt", b"text", "text/plain")},
    )
    assert response.status_code == 422
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_doc_chat.py -v -k "chat_documents or chat_clear" 2>&1 | head -20`
Expected: 404 or AttributeError (routes not defined yet)

- [ ] **Step 3: Add chat routes to routes.py**

Add the following imports at the top of `app/api/routes.py` (merge with existing imports):

```python
from app.agent.doc_chat import DocumentChat
from app.models.schemas import ChatMessage, ChatRequest
from app.rag.doc_vectorstore import DocumentVectorStore
from fastapi.responses import StreamingResponse
```

Add global state variables after the existing `_classifier` line:

```python
# 全局文献对话状态
_doc_store: DocumentVectorStore | None = None
_doc_chat: DocumentChat | None = None
```

Add helper functions after `_get_classifier`:

```python
def _get_doc_store() -> DocumentVectorStore:
    """获取全局文献向量库实例。"""
    global _doc_store
    if _doc_store is None:
        embeddings = create_embeddings()
        _doc_store = DocumentVectorStore(embeddings)
    return _doc_store


def _get_doc_chat() -> DocumentChat:
    """获取文献对话引擎实例。"""
    global _doc_chat
    vs = _get_vectorstore()
    doc_store = _get_doc_store()

    settings = get_settings()
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0.3,
        streaming=True,
    )
    _doc_chat = DocumentChat(llm=llm, doc_store=doc_store, rule_store=vs)
    return _doc_chat
```

Add chat endpoints before the `/rules/status` endpoint:

```python
@router.post("/chat/documents")
async def upload_chat_document(file: UploadFile = File(...)):
    """上传 PDF 到文献对话上下文。"""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="仅支持 PDF 文件")

    pdf_bytes = await file.read()
    if len(pdf_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"文件大小超过限制（最大 {MAX_UPLOAD_SIZE // (1024*1024)} MB）",
        )

    try:
        text = extract_text_from_bytes(pdf_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    doc_store = _get_doc_store()

    try:
        loop = asyncio.get_running_loop()
        doc_id = await loop.run_in_executor(
            None, doc_store.add_document, text, _safe_filename(file.filename)
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception:
        logger.exception("添加文献到对话上下文失败")
        raise HTTPException(status_code=500, detail="添加文献失败，请查看服务器日志")

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "chunk_count": doc_store.document_list[-1].chunk_count if doc_store.document_list else 0,
    }


@router.get("/chat/documents")
async def list_chat_documents():
    """查看已加载的文献列表。"""
    doc_store = _get_doc_store()
    return {"documents": [d.model_dump() for d in doc_store.document_list]}


@router.post("/chat")
async def chat_with_documents(request: ChatRequest):
    """与文献对话（SSE 流式响应）。"""
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="问题不能为空")

    doc_chat = _get_doc_chat()

    async def event_stream():
        async for chunk in doc_chat.chat(request.question, request.history):
            # SSE 格式: data: ...\n\n
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/clear")
async def clear_chat():
    """清空文献对话上下文。"""
    global _doc_chat
    doc_store = _get_doc_store()
    doc_store.clear()
    _doc_chat = None
    return {"message": "对话上下文已清空"}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_doc_chat.py -v`
Expected: All tests PASS

- [ ] **Step 5: Run full test suite to verify no regressions**

Run: `python -m pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 6: Commit**

```bash
git add app/api/routes.py tests/test_doc_chat.py
git commit -m "feat: add chat API endpoints (upload, list, chat SSE, clear)"
```

---

### Task 6: Frontend — Tab UI + Chat Panel

**Files:**
- Modify: `static/index.html`

This is a large change. The strategy:

1. Add Tab switching UI to the header
2. Wrap the existing classification panel in a `<div id="tab-classify">`
3. Add a new `<div id="tab-chat">` panel
4. Add CSS for chat bubbles and streaming
5. Add JS for SSE chat, document management, tab switching

- [ ] **Step 1: Add Tab switching and wrap existing content**

In the `<header>`, replace the inner content of the `<div class="max-w-7xl...">` with:

```html
            <div class="flex items-center gap-3">
                <div class="w-9 h-9 bg-primary-600 rounded-lg flex items-center justify-center">
                    <svg class="w-5 h-5 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2m-6 9l2 2 4-4"/></svg>
                </div>
                <div>
                    <h1 class="text-lg font-semibold text-gray-900">半导体文献分类智能体</h1>
                    <p class="text-xs text-gray-500">基于 RAG + LLM 的智能文献分类系统</p>
                </div>
            </div>
            <div class="flex items-center gap-4">
                <nav class="flex bg-gray-100 rounded-lg p-1">
                    <button onclick="switchTab('classify')" id="tab-btn-classify" class="px-3 py-1.5 text-sm font-medium rounded-md bg-white text-primary-700 shadow-sm">分类</button>
                    <button onclick="switchTab('chat')" id="tab-btn-chat" class="px-3 py-1.5 text-sm font-medium rounded-md text-gray-500 hover:text-gray-700">文献对话</button>
                </nav>
                <div id="status-badge" class="flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-medium bg-gray-100 text-gray-600">
                    <span class="w-2 h-2 rounded-full bg-gray-400"></span>
                    <span id="status-text">检测中...</span>
                </div>
            </div>
```

- [ ] **Step 2: Wrap existing main content in tab-classify div**

Two changes to `static/index.html`:

**Change A:** Open the `<main>` tag, insert `<div id="tab-classify">` before the existing `<div class="grid grid-cols-1 lg:grid-cols-5 gap-6">`, and close it with `</div>` after the closing `</div>` of that grid.

In other words, find:
```html
    <main class="max-w-7xl mx-auto px-4 sm:px-6 py-6">
        <div class="grid grid-cols-1 lg:grid-cols-5 gap-6">
```
Replace with:
```html
    <main class="max-w-7xl mx-auto px-4 sm:px-6 py-6">
        <!-- Tab: Classify -->
        <div id="tab-classify">
        <div class="grid grid-cols-1 lg:grid-cols-5 gap-6">
```

And find the closing tags of the grid (before `</main>`):
```html
        </div>
    </main>
```
Replace with:
```html
        </div>
        </div>

        <!-- Tab: Chat -->
        <div id="tab-chat" class="hidden">
        <div class="grid grid-cols-1 lg:grid-cols-5 gap-6">

            <!-- Left: Document Management -->
            <div class="lg:col-span-2 space-y-5">
                <!-- Upload Document Card -->
                <div class="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden">
                    <div class="px-5 py-4 border-b border-gray-100">
                        <h2 class="text-sm font-semibold text-gray-900 flex items-center gap-2">
                            <svg class="w-4 h-4 text-primary-500" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 6.253v13m0-13C10.832 5.477 9.246 5 7.5 5S4.168 5.477 3 6.253v13C4.168 18.477 5.754 18 7.5 18s3.332.477 4.5 1.253m0-13C13.168 5.477 14.754 5 16.5 5c1.747 0 3.332.477 4.5 1.253v13C19.832 18.477 18.247 18 16.5 18c-1.746 0-3.332.477-4.5 1.253"/></svg>
                            文献管理
                        </h2>
                    </div>
                    <div class="p-5">
                        <div id="chat-doc-drop-zone" class="border-2 border-dashed border-gray-300 rounded-lg p-6 text-center cursor-pointer hover:border-primary-400 hover:bg-primary-50/30 transition-all"
                             onclick="document.getElementById('chat-doc-input').click()">
                            <svg class="w-8 h-8 mx-auto text-gray-400 mb-2" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"/></svg>
                            <p class="text-sm text-gray-600">点击或拖拽上传 PDF 文献</p>
                            <p class="text-xs text-gray-400 mt-1">支持多篇文献，上传后即可提问</p>
                        </div>
                        <input type="file" id="chat-doc-input" accept=".pdf" class="hidden" onchange="handleChatDocUpload(this)">
                        <div id="chat-doc-progress" class="hidden mt-3">
                            <div class="flex items-center gap-2 text-sm text-primary-600">
                                <div class="spinner"></div>
                                <span>正在提取文本并构建索引...</span>
                            </div>
                        </div>
                    </div>
                </div>

                <!-- Document List Card -->
                <div class="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden">
                    <div class="px-5 py-4 border-b border-gray-100">
                        <h2 class="text-sm font-semibold text-gray-900 flex items-center gap-2">
                            <svg class="w-4 h-4 text-primary-500" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"/></svg>
                            已加载文献
                            <span id="chat-doc-count" class="text-gray-400 font-normal text-xs"></span>
                        </h2>
                    </div>
                    <div class="p-5" id="chat-doc-list">
                        <div class="text-center py-4 text-gray-400 text-sm">暂无文献，请先上传 PDF</div>
                    </div>
                </div>

                <!-- Rules Status Card (reuse) -->
                <div class="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden">
                    <div class="px-5 py-4 border-b border-gray-100">
                        <h2 class="text-sm font-semibold text-gray-900 flex items-center gap-2">
                            <svg class="w-4 h-4 text-primary-500" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"/></svg>
                            分类规则状态
                        </h2>
                    </div>
                    <div class="p-5 space-y-3" id="chat-rules-status-content">
                        <div class="text-center py-4 text-gray-400 text-sm">加载中...</div>
                    </div>
                </div>

                <!-- Clear Chat Button -->
                <button onclick="clearChat()" class="w-full py-2.5 text-sm text-danger-600 hover:bg-danger-50 rounded-lg border border-danger-200 transition-colors">
                    清空对话与文献
                </button>
            </div>

            <!-- Right: Chat Area -->
            <div class="lg:col-span-3 flex flex-col bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden" style="min-height: 600px">
                <!-- Messages -->
                <div id="chat-messages" class="flex-1 overflow-y-auto p-5 space-y-4" style="max-height: 520px">
                    <div class="flex items-center gap-2 justify-center text-gray-400 text-sm py-8">
                        <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8 10h.01M12 10h.01M16 10h.01M9 16H5a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v8a2 2 0 01-2 2h-5l-5 5v-5z"/></svg>
                        上传文献后开始对话
                    </div>
                </div>

                <!-- Input -->
                <div class="border-t border-gray-200 p-4">
                    <div class="flex gap-3">
                        <textarea
                            id="chat-input"
                            rows="1"
                            placeholder="输入问题... (Enter 发送, Shift+Enter 换行)"
                            class="flex-1 resize-none border border-gray-300 rounded-lg px-4 py-2.5 text-sm focus:ring-2 focus:ring-primary-500 focus:border-primary-500 outline-none"
                            onkeydown="handleChatKeydown(event)"
                        ></textarea>
                        <button onclick="sendChatMessage()" id="chat-send-btn" class="px-4 py-2.5 bg-primary-600 text-white rounded-lg text-sm font-medium hover:bg-primary-700 transition-colors flex-shrink-0 disabled:opacity-50 disabled:cursor-not-allowed">
                            发送
                        </button>
                    </div>
                </div>
            </div>

        </div>
        </div>
    </main>
```

- [ ] **Step 3: Add chat CSS styles**

Append to the `<style>` block:

```css
        .chat-bubble-user { background: #eff6ff; border-radius: 12px 12px 4px 12px; }
        .chat-bubble-ai { background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 12px 12px 12px 4px; }
        .chat-bubble-user p, .chat-bubble-ai p { margin: 0.4em 0; }
        .chat-bubble-user p:first-child, .chat-bubble-ai p:first-child { margin-top: 0; }
        .chat-bubble-user p:last-child, .chat-bubble-ai p:last-child { margin-bottom: 0; }
        .typing-cursor::after { content: '▊'; animation: blink 1s step-end infinite; }
        @keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0; } }
```

- [ ] **Step 4: Add chat JavaScript**

Append to the `<script>` block, before the closing `</script>`:

```javascript
        // ── Tab Switching ──
        function switchTab(tab) {
            const classifyPanel = document.getElementById('tab-classify');
            const chatPanel = document.getElementById('tab-chat');
            const btnClassify = document.getElementById('tab-btn-classify');
            const btnChat = document.getElementById('tab-btn-chat');

            if (tab === 'classify') {
                classifyPanel.classList.remove('hidden');
                chatPanel.classList.add('hidden');
                btnClassify.className = 'px-3 py-1.5 text-sm font-medium rounded-md bg-white text-primary-700 shadow-sm';
                btnChat.className = 'px-3 py-1.5 text-sm font-medium rounded-md text-gray-500 hover:text-gray-700';
            } else {
                classifyPanel.classList.add('hidden');
                chatPanel.classList.remove('hidden');
                btnChat.className = 'px-3 py-1.5 text-sm font-medium rounded-md bg-white text-primary-700 shadow-sm';
                btnClassify.className = 'px-3 py-1.5 text-sm font-medium rounded-md text-gray-500 hover:text-gray-700';
                fetchChatDocList();
                fetchChatRulesStatus();
                setupDragDrop('chat-doc-drop-zone', 'chat-doc-input', handleChatDocFile);
            }
        }

        // ── Chat Document Management ──
        let chatDocList = [];

        async function handleChatDocUpload(input) {
            if (input.files[0]) handleChatDocFile(input.files[0]);
        }

        async function handleChatDocFile(file) {
            if (!file.name.toLowerCase().endsWith('.pdf')) {
                showChatDocError('仅支持 PDF 文件');
                return;
            }

            const progress = document.getElementById('chat-doc-progress');
            progress.classList.remove('hidden');

            const formData = new FormData();
            formData.append('file', file);

            try {
                const res = await fetch(`${API_BASE}/chat/documents`, { method: 'POST', body: formData });
                const data = await res.json();
                if (!res.ok) throw new Error(data.detail || '上传失败');
                await fetchChatDocList();
            } catch (e) {
                showChatDocError(`上传失败: ${e.message}`);
            } finally {
                progress.classList.add('hidden');
                document.getElementById('chat-doc-input').value = '';
            }
        }

        function showChatDocError(msg) {
            const list = document.getElementById('chat-doc-list');
            const errEl = document.createElement('div');
            errEl.className = 'text-xs text-danger-600 bg-danger-50 rounded-md px-3 py-2 fade-in';
            errEl.textContent = msg;
            list.prepend(errEl);
            setTimeout(() => errEl.remove(), 4000);
        }

        async function fetchChatDocList() {
            try {
                const res = await fetch(`${API_BASE}/chat/documents`);
                const data = await res.json();
                chatDocList = data.documents || [];
                renderChatDocList();
            } catch {}
        }

        function renderChatDocList() {
            const el = document.getElementById('chat-doc-list');
            const countEl = document.getElementById('chat-doc-count');
            countEl.textContent = chatDocList.length ? `(${chatDocList.length})` : '';

            if (chatDocList.length === 0) {
                el.innerHTML = '<div class="text-center py-4 text-gray-400 text-sm">暂无文献，请先上传 PDF</div>';
                return;
            }

            el.innerHTML = chatDocList.map(doc => `
                <div class="flex items-center gap-3 p-2 rounded-lg hover:bg-gray-50 transition-colors">
                    <svg class="w-4 h-4 text-danger-400 flex-shrink-0" fill="currentColor" viewBox="0 0 20 20"><path fill-rule="evenodd" d="M4 4a2 2 0 012-2h4.586A2 2 0 0112 2.586L15.414 6A2 2 0 0116 7.414V16a2 2 0 01-2 2H6a2 2 0 01-2-2V4z"/></svg>
                    <div class="flex-1 min-w-0">
                        <p class="text-sm text-gray-700 truncate">${escapeHtml(doc.filename)}</p>
                        <p class="text-xs text-gray-400">${doc.chunk_count} 个片段</p>
                    </div>
                </div>
            `).join('');
        }

        async function fetchChatRulesStatus() {
            try {
                const res = await fetch(`${API_BASE}/rules/status`);
                const data = await res.json();
                const el = document.getElementById('chat-rules-status-content');
                if (data.loaded) {
                    el.innerHTML = `
                        <div class="flex items-center gap-3 p-3 bg-accent-50 rounded-lg border border-accent-100">
                            <span class="w-3 h-3 rounded-full bg-accent-500 flex-shrink-0"></span>
                            <div class="flex-1">
                                <p class="text-sm font-medium text-accent-700">规则已加载</p>
                                <p class="text-xs text-accent-600">${data.chunk_count} 个规则片段</p>
                            </div>
                        </div>`;
                } else {
                    el.innerHTML = `
                        <div class="flex items-center gap-3 p-3 bg-gray-50 rounded-lg">
                            <span class="w-3 h-3 rounded-full bg-gray-300 flex-shrink-0"></span>
                            <div>
                                <p class="text-sm font-medium text-gray-600">未加载规则</p>
                                <p class="text-xs text-gray-400">切换到分类页上传规则</p>
                            </div>
                        </div>`;
                }
            } catch {}
        }

        async function clearChat() {
            try {
                await fetch(`${API_BASE}/chat/clear`, { method: 'POST' });
                chatMessages = [];
                chatDocList = [];
                renderChatDocList();
                renderChatMessages();
            } catch {}
        }

        // ── Chat SSE Streaming ──
        let chatMessages = [];

        function handleChatKeydown(e) {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendChatMessage();
            }
        }

        async function sendChatMessage() {
            const input = document.getElementById('chat-input');
            const question = input.value.trim();
            if (!question) return;
            input.value = '';

            // Add user message
            chatMessages.push({ role: 'user', content: question });
            renderChatMessages();

            // Add placeholder for AI response
            chatMessages.push({ role: 'assistant', content: '' });
            const aiIdx = chatMessages.length - 1;
            renderChatMessages();

            // Build request
            const history = chatMessages.slice(0, -2).map(m => ({ role: m.role, content: m.content }));

            try {
                const res = await fetch(`${API_BASE}/chat`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ question, history }),
                });

                const reader = res.body.getReader();
                const decoder = new TextDecoder();
                let buffer = '';

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    buffer += decoder.decode(value, { stream: true });
                    const lines = buffer.split('\n');
                    buffer = lines.pop() || '';

                    for (const line of lines) {
                        if (line.startsWith('data: ')) {
                            const data = line.slice(6);
                            if (data === '[DONE]') continue;
                            chatMessages[aiIdx].content += data;
                            renderChatMessages();
                        }
                    }
                }
            } catch (e) {
                chatMessages[aiIdx].content = `❌ 请求失败: ${e.message}`;
                renderChatMessages();
            }
        }

        function renderChatMessages() {
            const el = document.getElementById('chat-messages');

            if (chatMessages.length === 0) {
                el.innerHTML = `
                    <div class="flex items-center gap-2 justify-center text-gray-400 text-sm py-8">
                        <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8 10h.01M12 10h.01M16 10h.01M9 16H5a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v8a2 2 0 01-2 2h-5l-5 5v-5z"/></svg>
                        上传文献后开始对话
                    </div>`;
                return;
            }

            el.innerHTML = chatMessages.map((msg, i) => {
                const isUser = msg.role === 'user';
                const isStreaming = !isUser && i === chatMessages.length - 1 && msg.content === '';
                const isLastAi = !isUser && i === chatMessages.length - 1;

                return `
                    <div class="flex ${isUser ? 'justify-end' : 'justify-start'}">
                        <div class="max-w-[85%] px-4 py-3 text-sm leading-relaxed ${isUser ? 'chat-bubble-user text-primary-900' : 'chat-bubble-ai text-gray-700'}">
                            <div class="whitespace-pre-wrap">${isStreaming ? '<span class="typing-cursor"></span>' : escapeHtml(msg.content)}</div>
                            ${isLastAi && msg.content && msg.content.endsWith('▊') ? '' : ''}
                        </div>
                    </div>`;
            }).join('');

            // Auto-scroll to bottom
            el.scrollTop = el.scrollHeight;
        }
```

- [ ] **Step 2: Verify frontend loads**

Run: `python -c "from app.main import app; print('OK')"`
Then start the server and visually verify tab switching and chat panel renders:
```bash
python -m uvicorn app.main:app --port 8000 &
```
Open browser to `http://localhost:8000`, verify:
- Two tabs visible: "分类" and "文献对话"
- Clicking "文献对话" shows the chat panel
- Chat panel has: document upload, document list, rules status, clear button, message area, input box
- Clicking "分类" returns to original view

- [ ] **Step 3: Commit**

```bash
git add static/index.html
git commit -m "feat: add chat tab UI with document management and SSE streaming"
```

---

### Task 7: End-to-End Integration Test

**Files:**
- Test: manual verification

- [ ] **Step 1: Start the server**

```bash
python -m uvicorn app.main:app --port 8000 --reload
```

- [ ] **Step 2: Verify the complete flow**

1. Open `http://localhost:8000`
2. On "分类" tab: upload `classification_rules.txt`, verify rules status updates
3. Switch to "文献对话" tab
4. Upload a PDF (e.g., `test_papers.pdf`), verify it appears in document list
5. Type a question and press Enter
6. Verify AI response streams in the chat area
7. Ask a follow-up question, verify context is maintained
8. Click "清空对话与文献", verify everything resets
9. Switch back to "分类" tab, verify classification still works

- [ ] **Step 3: Run full test suite**

```bash
python -m pytest tests/ -v
```
Expected: All tests PASS

- [ ] **Step 4: Final commit if any fixes needed**

```bash
git add -A
git commit -m "fix: integration adjustments for chat feature"
```

---

## Spec Coverage Check

| Spec Requirement | Covered By |
|---|---|
| RAG 检索 + 对话架构 | Task 2 (DocumentVectorStore), Task 4 (DocumentChat) |
| 双库检索（文献 + 规则） | Task 4 (chat method) |
| 流式 SSE 响应 | Task 5 (StreamingResponse), Task 6 (SSE JS) |
| 纯前端内存会话 | Task 6 (chatMessages JS array) |
| 多篇文献共享会话 | Task 2 (add_document), Task 5 (upload) |
| 文献切分嵌入 | Task 2 (add_document with splitter) |
| 领域知识增强 prompt | Task 3 (DOC_CHAT_SYSTEM_PROMPT) |
| ChatMessage/ChatRequest/ChatSource/DocMeta | Task 1 |
| API: POST /chat/documents | Task 5 |
| API: POST /chat | Task 5 |
| API: POST /chat/clear | Task 5 |
| API: GET /chat/documents | Task 5 |
| Tab 切换 UI | Task 6 |
| 文献列表 + 上传 | Task 6 |
| 对话消息区域 + 流式 | Task 6 |
| 输入框 Enter 发送 | Task 6 |
| 清空对话按钮 | Task 6 |
