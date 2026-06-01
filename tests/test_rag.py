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
