# tests/test_doc_chat.py
import pytest
from unittest.mock import MagicMock
from app.rag.doc_vectorstore import DocumentVectorStore
from app.models.schemas import DocMeta


@pytest.fixture
def mock_embeddings():
    """创建 mock Embedding 对象。

    FAISS._embed_query 会检查 isinstance(embedding_function, Embeddings)，
    若不是 Embeddings 实例则直接调用 embedding_function(query)。
    因此需要同时设置 emb(query) 和 emb.embed_query(query) 的返回值。
    """
    emb = MagicMock()
    # 当 FAISS 调用 emb(query) 时返回嵌入向量
    emb.return_value = [0.1] * 1536
    # 当通过 Embeddings 接口调用时
    emb.embed_query.return_value = [0.1] * 1536
    emb.embed_documents.side_effect = lambda texts: [[0.1] * 1536] * len(texts)
    return emb


def test_doc_vectorstore_initial_state(mock_embeddings):
    store = DocumentVectorStore(mock_embeddings)
    assert store.is_loaded is False
    assert store.document_list == []


def test_doc_vectorstore_add_document(mock_embeddings):
    store = DocumentVectorStore(mock_embeddings)
    doc_id = store.add_document("这是第一页内容。\n\n这是第二页内容。", "test.pdf")
    assert store.is_loaded is True
    assert len(store.document_list) == 1
    assert store.document_list[0].doc_id == doc_id
    assert store.document_list[0].filename == "test.pdf"
    assert store.document_list[0].chunk_count > 0


def test_doc_vectorstore_retrieve(mock_embeddings):
    store = DocumentVectorStore(mock_embeddings)
    store.add_document("Silicon wafer bow measurement technique.", "wafer.pdf")
    results = store.retrieve("wafer bow")
    assert isinstance(results, list)
    assert len(results) >= 1
    assert hasattr(results[0], "content")
    assert hasattr(results[0], "filename")
    assert results[0].filename == "wafer.pdf"


def test_doc_vectorstore_retrieve_without_docs(mock_embeddings):
    store = DocumentVectorStore(mock_embeddings)
    results = store.retrieve("query")
    assert results == []


def test_doc_vectorstore_clear(mock_embeddings):
    store = DocumentVectorStore(mock_embeddings)
    store.add_document("Some content here.", "doc.pdf")
    assert store.is_loaded is True
    store.clear()
    assert store.is_loaded is False
    assert store.document_list == []


def test_doc_vectorstore_multiple_docs(mock_embeddings):
    store = DocumentVectorStore(mock_embeddings)
    store.add_document("First document about SOI wafers.", "doc1.pdf")
    store.add_document("Second document about DRAM fabrication.", "doc2.pdf")
    assert len(store.document_list) == 2
    assert store.document_list[0].filename == "doc1.pdf"
    assert store.document_list[1].filename == "doc2.pdf"


# ---------- DocumentChat tests ----------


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

    msgs = prompt_captured["messages"]
    assert len(msgs) >= 3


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


# ---------- Chat API endpoint tests ----------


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
