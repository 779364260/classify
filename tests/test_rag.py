import pytest
from app.rag.splitter import split_rules_text


def test_split_rules_text_basic():
    """基本切分应返回非空 chunk 列表。"""
    text = "第一条 本规则适用于医学文献分类。\n\n第二条 计算机科学文献按以下标准分类。"
    chunks = split_rules_text(text)
    assert len(chunks) > 0
    assert all(isinstance(c, str) for c in chunks)
    assert all(len(c.strip()) > 0 for c in chunks)


def test_split_rules_text_empty():
    """空文本应返回空列表。"""
    assert split_rules_text("") == []
    assert split_rules_text("   \n\n  ") == []


def test_split_rules_text_preserves_content():
    """切分后的 chunk 拼接应包含原文关键内容。"""
    text = "第一条 医学影像分类标准。影像诊断类文献归入R445。第二条 人工智能在医学中的应用归入R319。"
    chunks = split_rules_text(text)
    rejoined = " ".join(chunks)
    assert "R445" in rejoined
    assert "R319" in rejoined


import pytest
from unittest.mock import MagicMock, patch
from app.rag.vectorstore import RuleVectorStore


@pytest.fixture
def mock_embeddings():
    """创建 mock Embedding 对象。"""
    emb = MagicMock()
    emb.embed_query.return_value = [0.1] * 1536
    emb.embed_documents.return_value = [[0.1] * 1536] * 3
    return emb


def test_vectorstore_not_initialized(mock_embeddings):
    """未初始化的向量库 is_loaded 应为 False。"""
    store = RuleVectorStore(mock_embeddings)
    assert store.is_loaded is False


def test_vectorstore_build_from_texts(mock_embeddings):
    """从文本构建索引后 is_loaded 应为 True。"""
    store = RuleVectorStore(mock_embeddings)
    texts = ["规则一", "规则二", "规则三"]
    store.build_from_texts(texts)
    assert store.is_loaded is True
    assert store.chunk_count == 3


def test_vectorstore_retrieve_without_init(mock_embeddings):
    """未初始化时检索应抛出 ValueError。"""
    store = RuleVectorStore(mock_embeddings)
    with pytest.raises(ValueError, match="向量库未初始化"):
        store.retrieve("查询")
