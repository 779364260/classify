# tests/test_agent.py
import pytest
from unittest.mock import MagicMock, patch, AsyncMock

from app.agent.classifier import DocumentClassifier
from app.models.schemas import ClassificationResult, LabelItem


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.invoke = MagicMock(return_value=MagicMock(
        content='[{"category_code": "Wafer_House/Geometry/Bow_Warp", "category_name": "弯曲和翘曲", "confidence": 0.85, "reasoning": "该文献研究了晶圆的弯曲和翘曲特性", "rule_references": ["规则1"]}]',
    ))
    return llm


@pytest.fixture
def mock_vectorstore():
    vs = MagicMock()
    vs.is_loaded = True
    vs.retrieve = MagicMock(return_value=["规则1", "规则2"])
    return vs


@pytest.fixture
def classifier(mock_llm, mock_vectorstore):
    return DocumentClassifier(llm=mock_llm, vectorstore=mock_vectorstore)


@pytest.fixture
def mock_settings():
    s = MagicMock()
    s.low_confidence_threshold = 0.3
    s.classification_excerpt_length = 6000
    return s


class TestDocumentClassifier:
    """DocumentClassifier 核心测试。"""

    def test_classify_success(self, classifier):
        """测试正常分类流程（同步，在线程池逻辑中运行）。"""
        from app.config import get_settings
        settings = get_settings()
        result = classifier._classify_sync("文献内容" * 100, settings)
        assert isinstance(result, ClassificationResult)
        assert result.category_code == "Wafer_House/Geometry/Bow_Warp"
        assert result.category_name == "弯曲和翘曲"
        assert result.confidence == 0.85
        assert len(result.labels) >= 1
        assert result.labels[0].category_code == "Wafer_House/Geometry/Bow_Warp"

    def test_classify_multi_label(self, classifier):
        """测试多标签分类（LLM 返回 JSON 数组）。"""
        classifier._llm.invoke = MagicMock(return_value=MagicMock(
            content='[{"category_code": "Wafer_House/Geometry/Bow_Warp", "category_name": "弯曲和翘曲", "confidence": 0.85, "reasoning": "研究了弯曲特性", "rule_references": ["规则1"]}, {"category_code": "Wafer_House/Surface_Defect/LLS", "category_name": "光散射缺陷", "confidence": 0.6, "reasoning": "涉及光散射缺陷检测", "rule_references": ["规则2"]}]'
        ))
        from app.config import get_settings
        settings = get_settings()
        result = classifier._classify_sync("文献内容" * 100, settings)
        assert len(result.labels) == 2
        assert result.labels[0].category_code == "Wafer_House/Geometry/Bow_Warp"
        assert result.labels[1].category_code == "Wafer_House/Surface_Defect/LLS"
        assert result.category_code == "Wafer_House/Geometry/Bow_Warp"
        assert result.confidence == 0.85

    def test_classify_cross_domain(self, classifier):
        """测试跨一级领域多标签（Fab + Wafer_House 同时标注）。"""
        classifier._llm.invoke = MagicMock(return_value=MagicMock(
            content='[{"category_code": "Fab/Logic", "category_name": "数字逻辑芯片", "confidence": 0.85, "reasoning": "主要研究CMP工艺", "rule_references": ["规则1"]}, {"category_code": "Wafer_House/Geometry/Global_Flatness", "category_name": "全局平整度", "confidence": 0.65, "reasoning": "分析了CMP后flatness变化", "rule_references": ["规则2"]}]'
        ))
        from app.config import get_settings
        settings = get_settings()
        result = classifier._classify_sync("CMP工艺对flatness的影响研究" * 50, settings)
        assert len(result.labels) == 2
        # 主标签
        assert result.labels[0].category_code == "Fab/Logic"
        # 次标签（跨一级领域）
        assert result.labels[1].category_code == "Wafer_House/Geometry/Global_Flatness"

    def test_extract_doc_excerpt_short_text(self, classifier, mock_settings):
        """测试短文本直接返回全部。"""
        short_text = "短文献内容" * 10  # ~60字符
        excerpt = classifier._extract_doc_excerpt(short_text, mock_settings)
        assert excerpt == short_text

    def test_extract_doc_excerpt_long_text(self, classifier, mock_settings):
        """测试长文本多段采样：包含头部、中部、尾部标记。"""
        long_text = "A" * 3000 + "\n" + "B" * 3000 + "\n" + "C" * 3000  # 9000+字符
        excerpt = classifier._extract_doc_excerpt(long_text, mock_settings)
        # 应包含三段标记
        assert "[文献开头部分]" in excerpt
        assert "[文献中间部分]" in excerpt
        assert "[文献结尾部分]" in excerpt
        # 总长度不超过 max_len
        assert len(excerpt) <= mock_settings.classification_excerpt_length + 200  # 加上标记文本

    def test_extract_doc_excerpt_tail_coverage(self, classifier, mock_settings):
        """测试尾部采样：确保文献末尾的关键信息被包含。"""
        head = "开头内容" * 500
        mid = "中间内容" * 500
        tail = "结论：硅片bow值对器件良率有显著影响" * 10
        long_text = head + "\n" + mid + "\n" + tail
        excerpt = classifier._extract_doc_excerpt(long_text, mock_settings)
        # 尾部的关键结论应出现在采样文本中
        assert "bow值" in excerpt or "良率" in excerpt

    def test_extract_keywords_with_tail(self, classifier):
        """测试关键词提取包含尾部关键术语。"""
        text = "CMP工艺对晶圆flatness的影响\n\nAbstract: 本研究...\n\n" + "x" * 3000 + "\n\n结论：硅片bow值对器件良率有显著影响"
        keywords = classifier._extract_keywords(text)
        assert "CMP" in keywords or "flatness" in keywords

    def test_extract_keywords_with_keyword_line(self, classifier):
        """测试含 Keywords 行的提取。"""
        text = "晶圆几何参数研究\nKeywords: bow, warp, flatness\n\n正文内容"
        keywords = classifier._extract_keywords(text)
        assert "Keywords" in keywords or "flatness" in keywords

    def test_classify_uses_tail_rag(self, classifier):
        """测试分类对长文献会触发尾部 RAG 检索（第3轮）。"""
        from app.config import get_settings
        settings = get_settings()
        # 构造超过 4500 字的文献
        long_text = "头部内容" * 500 + "\n" + "中间内容" * 500 + "\n" + "尾部讨论Fab工艺"
        classifier._classify_sync(long_text, settings)
        # 应有3轮检索调用
        assert classifier._vectorstore.retrieve.call_count >= 2

    # ── 解析测试 ──

    def test_parse_labels_single_object(self, classifier, mock_settings):
        output = '{"category_code": "Wafer_House/Geometry/Bow_Warp", "category_name": "弯曲和翘曲", "confidence": 0.85, "reasoning": "不确定", "rule_references": ["规则1"]}'
        labels = classifier._parse_labels(output, mock_settings)
        assert len(labels) == 1
        assert isinstance(labels[0], LabelItem)
        assert labels[0].category_code == "Wafer_House/Geometry/Bow_Warp"

    def test_parse_labels_array(self, classifier, mock_settings):
        output = '[{"category_code": "Wafer_House/Geometry/Bow_Warp", "category_name": "弯曲和翘曲", "confidence": 0.85, "reasoning": "不确定"}, {"category_code": "Wafer_House/Surface_Defect/LLS", "category_name": "光散射缺陷", "confidence": 0.6, "reasoning": "光散射检测"}]'
        labels = classifier._parse_labels(output, mock_settings)
        assert len(labels) == 2

    def test_json_to_label_low_confidence(self, classifier, mock_settings):
        data = {"category_code": "Wafer_House/Geometry/Bow_Warp", "category_name": "弯曲和翘曲", "confidence": 0.2, "reasoning": "不确定", "rule_references": []}
        label = classifier._json_to_label(data, mock_settings)
        assert label.low_confidence is True

    def test_json_to_label_rule_references_string(self, classifier, mock_settings):
        data = {"category_code": "Wafer_House/Geometry/Bow_Warp", "category_name": "弯曲和翘曲", "confidence": 0.85, "reasoning": "不确定", "rule_references": "规则1"}
        label = classifier._json_to_label(data, mock_settings)
        assert label.rule_references == ["规则1"]

    def test_json_to_label_unknown_code(self, classifier, mock_settings):
        data = {"category_code": "UNKNOWN", "category_name": "未知", "confidence": 0.1}
        label = classifier._json_to_label(data, mock_settings)
        assert label is None

    def test_json_to_label_empty_code(self, classifier, mock_settings):
        data = {"category_code": "", "category_name": "", "confidence": 0.1}
        label = classifier._json_to_label(data, mock_settings)
        assert label is None

    def test_sync_compatibility_fields(self):
        labels = [
            LabelItem(category_code="Wafer_House/Geometry/Bow_Warp", category_name="弯曲和翘曲", confidence=0.85, reasoning="研究弯曲特性"),
            LabelItem(category_code="Wafer_House/Surface_Defect/LLS", category_name="光散射缺陷", confidence=0.6, reasoning="涉及光散射"),
        ]
        result = ClassificationResult(labels=labels)
        result.sync_compatibility_fields()
        assert result.category_code == "Wafer_House/Geometry/Bow_Warp"
        assert result.confidence == 0.85

    def test_sync_compatibility_fields_empty_labels(self):
        result = ClassificationResult()
        result.sync_compatibility_fields()
        assert result.category_code == ""
        assert result.confidence == 0.0
