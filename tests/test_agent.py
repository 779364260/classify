# tests/test_agent.py
import pytest
from unittest.mock import MagicMock, patch, AsyncMock
from app.agent.classifier import DocumentClassifier
from app.models.schemas import ClassificationResult


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.ainvoke = AsyncMock()
    return llm


@pytest.fixture
def mock_vectorstore():
    vs = MagicMock()
    vs.is_loaded = True
    vs.retrieve.return_value = ["规则一: 医学文献归入R类"]
    return vs


def test_classifier_init(mock_llm, mock_vectorstore):
    """分类器应成功初始化。"""
    classifier = DocumentClassifier(
        llm=mock_llm, vectorstore=mock_vectorstore
    )
    assert classifier is not None


def test_classifier_no_rules(mock_llm):
    """向量库未初始化时应抛出 ValueError。"""
    vs = MagicMock()
    vs.is_loaded = False
    with pytest.raises(ValueError, match="分类规则未加载"):
        DocumentClassifier(llm=mock_llm, vectorstore=vs)


def test_parse_result_valid_json():
    """应正确解析 JSON 格式的 Agent 输出。"""
    mock_llm = MagicMock()
    mock_vs = MagicMock()
    mock_vs.is_loaded = True

    classifier = DocumentClassifier.__new__(DocumentClassifier)
    classifier._llm = mock_llm
    classifier._vectorstore = mock_vs

    result = classifier._parse_result(
        '{"category_code": "R319", "category_name": "医学信息技术", '
        '"confidence": 0.85, "reasoning": "该文献研究AI在医学中的应用", '
        '"rule_references": ["规则12"]}'
    )
    assert result.category_code == "R319"
    assert result.confidence == 0.85
    assert result.low_confidence is False


def test_parse_result_low_confidence():
    """低置信度结果应被标记。"""
    mock_llm = MagicMock()
    mock_vs = MagicMock()
    mock_vs.is_loaded = True

    classifier = DocumentClassifier.__new__(DocumentClassifier)
    classifier._llm = mock_llm
    classifier._vectorstore = mock_vs

    result = classifier._parse_result(
        '{"category_code": "R319", "category_name": "医学信息技术", '
        '"confidence": 0.2, "reasoning": "不确定", '
        '"rule_references": []}'
    )
    assert result.low_confidence is True


def test_parse_result_free_text():
    """非 JSON 输出应返回低置信度结果。"""
    mock_llm = MagicMock()
    mock_vs = MagicMock()
    mock_vs.is_loaded = True

    classifier = DocumentClassifier.__new__(DocumentClassifier)
    classifier._llm = mock_llm
    classifier._vectorstore = mock_vs

    result = classifier._parse_result("这应该是医学类文献")
    assert result.category_code == "UNKNOWN"
    assert result.low_confidence is True
