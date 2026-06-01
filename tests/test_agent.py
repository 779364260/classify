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


# ──────────────────────────────────────────────
# 集成测试（需真实 API Key，标记为 skipif）
# ──────────────────────────────────────────────
import os

requires_api_key = pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY") == "sk-placeholder",
    reason="需要设置 OPENAI_API_KEY 环境变量"
)


@requires_api_key
@pytest.mark.asyncio
async def test_classify_integration():
    """集成测试：完整的 Agent 分类流程（需要真实 API Key）。"""
    from langchain_openai import ChatOpenAI
    from app.config import get_settings
    from app.rag.embeddings import create_embeddings
    from app.rag.vectorstore import RuleVectorStore

    settings = get_settings()

    # 构建向量库
    embeddings = create_embeddings()
    vs = RuleVectorStore(embeddings)
    vs.build_from_texts([
        "医学影像类文献：涉及X光、CT、MRI等医学影像技术的文献归入R445类。",
        "人工智能在医学中的应用：使用深度学习等AI技术辅助医学诊断的文献归入R319类。",
        "计算机辅助诊断：利用计算机技术辅助疾病诊断的文献归入R445类。",
        "深度学习算法研究：研究深度学习算法本身的文献归入TP183类。",
    ])

    # 创建分类器
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0,
    )
    classifier = DocumentClassifier(llm=llm, vectorstore=vs)

    # 分类
    result = await classifier.classify(
        "基于深度学习的肺部CT影像辅助诊断系统研究。"
        "本文提出了一种基于卷积神经网络的肺部CT影像分析系统，"
        "能够自动识别肺结节并辅助医生进行诊断。"
    )

    assert isinstance(result, ClassificationResult)
    assert result.category_code != "UNKNOWN"
    assert len(result.reasoning) > 0
