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
