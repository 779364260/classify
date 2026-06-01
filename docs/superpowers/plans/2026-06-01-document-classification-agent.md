# 文献分类智能体实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 基于 LangChain + FastAPI 构建文献分类智能体 Web API 服务，使用 RAG + ReAct Agent 根据分类规则文件对学术论文 PDF 进行自动分类。

**Architecture:** FastAPI 服务层接收 PDF 上传和规则文件上传，PDF 经 PyMuPDF 提取文本后交由 LangChain ReAct Agent 处理。Agent 拥有两个 Tool：文本分析 Tool 和 RAG 规则检索 Tool。规则文件上传后经切分、Embedding 后存入 FAISS 向量库。Agent 推理输出结构化分类结果（标签 + 理由 + 规则引用）。LLM 和 Embedding 均使用 OpenAI 兼容接口。

**Tech Stack:** Python 3.11+, FastAPI, LangChain (langchain + langchain-openai + langchain-community), FAISS, PyMuPDF, Pydantic v2

---

## File Structure

| 文件 | 职责 |
|------|------|
| `app/config.py` | 环境变量加载、配置常量 |
| `app/models/schemas.py` | Pydantic 数据模型（ClassificationResult、RulesStatus） |
| `app/pdf/extractor.py` | PDF 文本提取（PyMuPDF） |
| `app/rag/splitter.py` | 规则文件切分逻辑 |
| `app/rag/embeddings.py` | Embedding 实例创建 |
| `app/rag/vectorstore.py` | FAISS 向量库管理（创建、检索、持久化） |
| `app/agent/prompts.py` | Agent System Prompt 模板 |
| `app/agent/tools.py` | Agent Tools 定义（analyze_document, retrieve_classification_rules） |
| `app/agent/classifier.py` | ReAct Agent 核心逻辑 |
| `app/api/routes.py` | FastAPI 路由定义 |
| `app/main.py` | FastAPI 应用入口 |
| `tests/test_pdf.py` | PDF 提取单元测试 |
| `tests/test_rag.py` | RAG 管道单元测试 |
| `tests/test_agent.py` | Agent 集成测试 |
| `tests/test_api.py` | API 端点测试 |

---

### Task 1: 项目初始化与配置

**Files:**
- Create: `requirements.txt`
- Create: `app/__init__.py`
- Create: `app/config.py`
- Create: `.env.example`
- Create: `app/models/__init__.py`
- Create: `app/models/schemas.py`
- Create: `data/rules/.gitkeep`
- Create: `data/vectorstore/.gitkeep`

- [ ] **Step 1: 创建 requirements.txt**

```txt
fastapi==0.115.6
uvicorn[standard]==0.34.0
python-multipart==0.0.18
langchain==0.3.21
langchain-openai==0.3.9
langchain-community==0.3.20
langchainhub==0.1.21
faiss-cpu==1.9.0.post1
PyMuPDF==1.25.3
pydantic==2.10.4
pydantic-settings==2.7.1
python-dotenv==1.0.1
httpx==0.28.1
pytest==8.3.4
pytest-asyncio==0.24.0
```

- [ ] **Step 2: 安装依赖**

Run: `pip install -r requirements.txt`
Expected: 所有依赖安装成功

- [ ] **Step 3: 创建 app/__init__.py**

```python
```

(空文件)

- [ ] **Step 4: 创建 app/config.py**

```python
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """应用配置，从 .env 文件和环境变量加载。"""

    # LLM 配置
    openai_api_key: str = "sk-placeholder"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o"

    # Embedding 配置
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_base_url: str | None = None

    # RAG 配置
    chunk_size: int = 600
    chunk_overlap: int = 150
    retrieval_top_k: int = 6

    # 向量库路径
    vectorstore_path: str = "data/vectorstore"
    rules_path: str = "data/rules"

    # 批量分类并发限制
    batch_max_concurrency: int = 5

    # 置信度阈值
    low_confidence_threshold: float = 0.3

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

- [ ] **Step 5: 创建 .env.example**

```env
# LLM 配置
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o

# Embedding 配置
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
# OPENAI_EMBEDDING_BASE_URL=https://api.openai.com/v1

# RAG 配置
CHUNK_SIZE=600
CHUNK_OVERLAP=150
RETRIEVAL_TOP_K=6
```

- [ ] **Step 6: 创建 app/models/__init__.py**

```python
```

(空文件)

- [ ] **Step 7: 创建 app/models/schemas.py**

```python
from pydantic import BaseModel, Field


class ClassificationResult(BaseModel):
    """单篇文献分类结果。"""

    category_code: str = Field(description="分类号，如 R319")
    category_name: str = Field(description="分类名，如 医学信息技术")
    confidence: float = Field(
        description="置信度 0-1", ge=0.0, le=1.0
    )
    reasoning: str = Field(description="分类理由")
    rule_references: list[str] = Field(
        description="引用的规则原文", default_factory=list
    )
    low_confidence: bool = Field(
        description="置信度低于阈值标记", default=False
    )


class RulesStatus(BaseModel):
    """规则索引状态。"""

    loaded: bool = Field(description="是否已加载规则")
    document_count: int = Field(description="原始文档数", default=0)
    chunk_count: int = Field(description="切分后的 chunk 数", default=0)
    last_updated: str | None = Field(
        description="最后更新时间 ISO 格式", default=None
    )


class BatchClassificationResponse(BaseModel):
    """批量分类结果。"""

    results: list[ClassificationResult] = Field(
        description="各文献分类结果", default_factory=list
    )
```

- [ ] **Step 8: 创建数据目录**

Run: `mkdir -p data/rules data/vectorstore && touch data/rules/.gitkeep data/vectorstore/.gitkeep`

- [ ] **Step 9: 验证配置加载**

Run: `python -c "from app.config import get_settings; s = get_settings(); print(s.openai_model)"`
Expected: 输出 `gpt-4o`

- [ ] **Step 10: 提交**

```bash
git add requirements.txt app/__init__.py app/config.py .env.example app/models/__init__.py app/models/schemas.py data/
git commit -m "feat: project init with config and schemas"
```

---

### Task 2: PDF 文本提取模块

**Files:**
- Create: `app/pdf/__init__.py`
- Create: `app/pdf/extractor.py`
- Create: `tests/test_pdf.py`

- [ ] **Step 1: 编写 PDF 提取的失败测试**

```python
# tests/test_pdf.py
import pytest
from app.pdf.extractor import extract_text_from_pdf


def test_extract_text_from_nonexistent_file():
    """不存在的文件应抛出 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        extract_text_from_pdf("nonexistent.pdf")


def test_extract_text_from_invalid_pdf(tmp_path):
    """非 PDF 文件应抛出 ValueError。"""
    bad_file = tmp_path / "fake.pdf"
    bad_file.write_text("this is not a pdf")
    with pytest.raises(ValueError, match="无法提取文本"):
        extract_text_from_pdf(str(bad_file))
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/test_pdf.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'app.pdf.extractor'`

- [ ] **Step 3: 创建 app/pdf/__init__.py**

```python
```

(空文件)

- [ ] **Step 4: 实现 extract_text_from_pdf**

```python
# app/pdf/extractor.py
import fitz  # PyMuPDF


def extract_text_from_pdf(file_path: str) -> str:
    """从 PDF 文件提取全部文本内容。

    Args:
        file_path: PDF 文件路径

    Returns:
        提取的文本内容

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: PDF 无法提取文本（加密/扫描件等）
    """
    try:
        doc = fitz.open(file_path)
    except Exception as e:
        raise FileNotFoundError(f"文件不存在或无法打开: {file_path}") from e

    text_parts = []
    for page in doc:
        text = page.get_text()
        if text.strip():
            text_parts.append(text)

    doc.close()

    full_text = "\n".join(text_parts).strip()
    if not full_text:
        raise ValueError("无法提取文本：PDF 可能是扫描件或加密文件")

    return full_text


def extract_text_from_bytes(pdf_bytes: bytes) -> str:
    """从 PDF 字节流提取全部文本内容。

    Args:
        pdf_bytes: PDF 文件的字节内容

    Returns:
        提取的文本内容

    Raises:
        ValueError: PDF 无法提取文本
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    text_parts = []
    for page in doc:
        text = page.get_text()
        if text.strip():
            text_parts.append(text)

    doc.close()

    full_text = "\n".join(text_parts).strip()
    if not full_text:
        raise ValueError("无法提取文本：PDF 可能是扫描件或加密文件")

    return full_text
```

- [ ] **Step 5: 补充 bytes 提取测试**

```python
# 追加到 tests/test_pdf.py

def test_extract_text_from_bytes_invalid():
    """无效字节流应抛出 ValueError。"""
    from app.pdf.extractor import extract_text_from_bytes

    with pytest.raises(ValueError):
        extract_text_from_bytes(b"not a pdf")
```

- [ ] **Step 6: 运行测试确认通过**

Run: `pytest tests/test_pdf.py -v`
Expected: 3 个测试通过（test_extract_text_from_nonexistent_file, test_extract_text_from_invalid_pdf, test_extract_text_from_bytes_invalid）

- [ ] **Step 7: 提交**

```bash
git add app/pdf/ tests/test_pdf.py
git commit -m "feat: PDF text extraction module"
```

---

### Task 3: RAG 管道 — 规则文件切分

**Files:**
- Create: `app/rag/__init__.py`
- Create: `app/rag/splitter.py`
- Create: `tests/test_rag.py`（切分部分）

- [ ] **Step 1: 编写规则切分的失败测试**

```python
# tests/test_rag.py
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/test_rag.py::test_split_rules_text_basic -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: 创建 app/rag/__init__.py**

```python
```

(空文件)

- [ ] **Step 4: 实现 split_rules_text**

```python
# app/rag/splitter.py
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings


def split_rules_text(text: str) -> list[str]:
    """将分类规则文本切分为适合向量化的 chunk。

    使用 RecursiveCharacterTextSplitter，优先按段落分隔，
    保证每个 chunk 包含完整的规则描述。

    Args:
        text: 规则文件的原始文本

    Returns:
        切分后的文本 chunk 列表
    """
    if not text.strip():
        return []

    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_text(text)
    return [c for c in chunks if c.strip()]
```

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest tests/test_rag.py -v`
Expected: 3 个切分测试通过

- [ ] **Step 6: 提交**

```bash
git add app/rag/__init__.py app/rag/splitter.py tests/test_rag.py
git commit -m "feat: rule text splitter"
```

---

### Task 4: RAG 管道 — Embedding 与向量库管理

**Files:**
- Create: `app/rag/embeddings.py`
- Create: `app/rag/vectorstore.py`
- Modify: `tests/test_rag.py`（追加向量库测试）

- [ ] **Step 1: 编写 Embedding 创建函数**

```python
# app/rag/embeddings.py
from langchain_openai import OpenAIEmbeddings

from app.config import get_settings


def create_embeddings() -> OpenAIEmbeddings:
    """创建 OpenAI Embedding 实例。

    支持通过 base_url 配置任意 OpenAI 兼容 API。
    """
    settings = get_settings()
    kwargs = {
        "model": settings.openai_embedding_model,
        "api_key": settings.openai_api_key,
    }
    if settings.openai_embedding_base_url:
        kwargs["base_url"] = settings.openai_embedding_base_url
    return OpenAIEmbeddings(**kwargs)
```

- [ ] **Step 2: 编写向量库管理的失败测试**

```python
# 追加到 tests/test_rag.py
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
```

- [ ] **Step 3: 运行测试确认失败**

Run: `pytest tests/test_rag.py::test_vectorstore_not_initialized -v`
Expected: FAIL — `ImportError`

- [ ] **Step 4: 实现 RuleVectorStore**

```python
# app/rag/vectorstore.py
import json
import os
from datetime import datetime, timezone

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from app.config import get_settings


class RuleVectorStore:
    """管理分类规则的 FAISS 向量库。

    职责：构建索引、持久化、检索、状态查询。
    """

    def __init__(self, embeddings: OpenAIEmbeddings):
        self._embeddings = embeddings
        self._vectorstore: FAISS | None = None
        self._chunk_count: int = 0
        self._document_count: int = 0
        self._last_updated: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._vectorstore is not None

    @property
    def chunk_count(self) -> int:
        return self._chunk_count

    @property
    def document_count(self) -> int:
        return self._document_count

    @property
    def last_updated(self) -> str | None:
        return self._last_updated

    def build_from_texts(
        self, texts: list[str], document_count: int = 1
    ) -> None:
        """从文本列表构建 FAISS 索引。

        Args:
            texts: 切分后的规则文本 chunk 列表
            document_count: 原始规则文档数量
        """
        if not texts:
            raise ValueError("规则文本不能为空")

        self._vectorstore = FAISS.from_texts(
            texts=texts,
            embedding=self._embeddings,
        )
        self._chunk_count = len(texts)
        self._document_count = document_count
        self._last_updated = datetime.now(timezone.utc).isoformat()

    def retrieve(self, query: str, top_k: int | None = None) -> list[str]:
        """检索与查询最相关的规则片段。

        Args:
            query: 查询文本
            top_k: 返回结果数量，默认使用配置值

        Returns:
            相关规则文本列表

        Raises:
            ValueError: 向量库未初始化
        """
        if self._vectorstore is None:
            raise ValueError("向量库未初始化，请先上传分类规则文件")

        settings = get_settings()
        k = top_k or settings.retrieval_top_k

        results = self._vectorstore.similarity_search(query, k=k)
        # 去重
        seen = set()
        unique = []
        for doc in results:
            content = doc.page_content
            if content not in seen:
                seen.add(content)
                unique.append(content)
        return unique

    def save(self) -> None:
        """将向量库持久化到磁盘。"""
        if self._vectorstore is None:
            return

        settings = get_settings()
        path = settings.vectorstore_path
        os.makedirs(path, exist_ok=True)
        self._vectorstore.save_local(path)

        # 保存元数据
        meta = {
            "chunk_count": self._chunk_count,
            "document_count": self._document_count,
            "last_updated": self._last_updated,
        }
        with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)

    def load(self) -> bool:
        """从磁盘加载向量库。

        Returns:
            是否成功加载
        """
        settings = get_settings()
        path = settings.vectorstore_path
        meta_path = os.path.join(path, "meta.json")

        if not os.path.exists(os.path.join(path, "index.faiss")):
            return False

        self._vectorstore = FAISS.load_local(
            path,
            embeddings=self._embeddings,
            allow_dangerous_deserialization=True,
        )

        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self._chunk_count = meta.get("chunk_count", 0)
            self._document_count = meta.get("document_count", 0)
            self._last_updated = meta.get("last_updated")

        return True
```

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest tests/test_rag.py -v`
Expected: 所有 6 个测试通过（3 切分 + 3 向量库）

- [ ] **Step 6: 提交**

```bash
git add app/rag/ tests/test_rag.py
git commit -m "feat: RAG pipeline with embeddings and FAISS vectorstore"
```

---

### Task 5: Agent — Prompt 模板与 Tools

**Files:**
- Create: `app/agent/__init__.py`
- Create: `app/agent/prompts.py`
- Create: `app/agent/tools.py`

- [ ] **Step 1: 创建 app/agent/__init__.py**

```python
```

(空文件)

- [ ] **Step 2: 创建 prompts.py**

```python
# app/agent/prompts.py

SYSTEM_PROMPT = """你是一位专业的文献分类专家。你的任务是根据分类规则对学术论文进行分类。

## 工作流程

1. 使用 analyze_document 工具提取文献的关键信息（标题、摘要、关键词、研究方法等）
2. 根据提取的信息，使用 retrieve_classification_rules 工具检索相关的分类规则
3. 综合文献内容和检索到的规则，判断最匹配的分类
4. 如果初次检索的规则不够明确，可以用不同的关键词再次检索

## 输出要求

你必须输出结构化的分类结果：
- category_code: 分类号
- category_name: 分类名称
- confidence: 置信度（0到1之间的数字）
- reasoning: 详细的分类理由，说明为什么将文献归入该类别
- rule_references: 你依据的分类规则原文列表

## 注意事项

- 如果置信度低于0.3，仍需输出结果，系统会自动标记
- 分类理由必须引用具体的规则内容
- 如果多个规则相关，选择最具体、最匹配的规则"""


CLASSIFICATION_PARSER_PROMPT = """请根据以下信息对文献进行分类：

文献分析结果：
{analysis}

相关分类规则：
{rules}

请给出最终的分类结果，包括分类号、分类名、置信度、分类理由和引用的规则原文。"""
```

- [ ] **Step 3: 创建 tools.py**

```python
# app/agent/tools.py
from langchain_core.tools import tool

from app.rag.vectorstore import RuleVectorStore


def create_analyze_document_tool():
    """创建文献分析工具。

    该工具让 Agent 能提取文献的关键信息。
    注意：实际文本分析由 LLM 在 Agent 循环中直接完成，
    此工具主要用于结构化提取标题、摘要、关键词等。
    """

    @tool
    def analyze_document(document_text: str) -> str:
        """提取学术论文的关键信息，包括标题、摘要、关键词、研究领域和研究方法。

        Args:
            document_text: 文献的完整文本内容

        Returns:
            包含标题、摘要、关键词等关键信息的结构化文本
        """
        # 截取前3000字符避免 token 过长
        truncated = document_text[:3000]
        return (
            f"以下是文献的关键内容片段，请据此分析文献主题和研究方向：\n\n{truncated}"
        )

    return analyze_document


def create_retrieve_rules_tool(vectorstore: RuleVectorStore):
    """创建规则检索工具。

    Args:
        vectorstore: 已初始化的规则向量库实例
    """

    @tool
    def retrieve_classification_rules(query: str) -> str:
        """检索与文献主题相关的分类规则。

        输入文献的主题关键词、研究方向或分类相关的描述，
        返回最相关的分类规则片段。

        Args:
            query: 检索关键词，如"医学影像 深度学习"

        Returns:
            相关分类规则的文本内容
        """
        results = vectorstore.retrieve(query)
        if not results:
            return "未找到相关分类规则。请尝试使用不同的关键词检索。"

        formatted = "\n\n".join(
            f"[规则片段 {i+1}]\n{rule}"
            for i, rule in enumerate(results)
        )
        return formatted

    return retrieve_classification_rules
```

- [ ] **Step 4: 验证模块可导入**

Run: `python -c "from app.agent.prompts import SYSTEM_PROMPT; from app.agent.tools import create_analyze_document_tool, create_retrieve_rules_tool; print('OK')"`
Expected: 输出 `OK`

- [ ] **Step 5: 提交**

```bash
git add app/agent/ 
git commit -m "feat: agent prompts and tool definitions"
```

---

### Task 6: Agent — 分类器核心逻辑

**Files:**
- Create: `app/agent/classifier.py`
- Create: `tests/test_agent.py`

- [ ] **Step 1: 编写分类器的失败测试**

```python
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
```

- [ ] **Step 2: 运行测试确认失败**

Run: `pytest tests/test_agent.py -v`
Expected: FAIL — `ImportError`

- [ ] **Step 3: 实现 DocumentClassifier**

```python
# app/agent/classifier.py
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate

from app.agent.prompts import SYSTEM_PROMPT
from app.agent.tools import create_analyze_document_tool, create_retrieve_rules_tool
from app.config import get_settings
from app.models.schemas import ClassificationResult
from app.rag.vectorstore import RuleVectorStore


class DocumentClassifier:
    """文献分类智能体。

    使用 ReAct Agent 结合 RAG 检索分类规则，对文献进行分类。
    """

    def __init__(self, llm: ChatOpenAI, vectorstore: RuleVectorStore):
        if not vectorstore.is_loaded:
            raise ValueError("分类规则未加载，请先上传分类规则文件")

        self._llm = llm
        self._vectorstore = vectorstore

        # 创建 Tools
        analyze_tool = create_analyze_document_tool()
        retrieve_tool = create_retrieve_rules_tool(vectorstore)
        self._tools = [analyze_tool, retrieve_tool]

        # 构建 Agent
        self._agent = self._build_agent()
        self._executor = AgentExecutor(
            agent=self._agent,
            tools=self._tools,
            verbose=True,
            max_iterations=6,
            handle_parsing_errors=True,
        )

    def _build_agent(self):
        """构建 ReAct Agent。"""
        tool_names = ", ".join(t.name for t in self._tools)
        tool_descriptions = "\n".join(
            f"- {t.name}: {t.description}" for t in self._tools
        )

        prompt_template = PromptTemplate.from_template(
            SYSTEM_PROMPT
            + "\n\n## 可用工具\n\n"
            + tool_descriptions
            + "\n\n"
            + "你可以使用以下工具: {tool_names}\n\n"
            + "使用格式：\n"
            + "思考: 我需要做什么\n"
            + "行动: 工具名称\n"
            + "行动输入: 工具输入参数\n"
            + "观察: 工具返回结果\n"
            + "... (可以多次 思考/行动/观察)\n"
            + "最终答案: 分类结果的 JSON 格式\n\n"
            + "开始！\n\n"
            + "文献内容：\n{input}\n\n"
            + "思考: {agent_scratchpad}"
        )

        return create_react_agent(
            llm=self._llm,
            tools=self._tools,
            prompt=prompt_template.partial(tool_names=tool_names),
        )

    async def classify(self, document_text: str) -> ClassificationResult:
        """对单篇文献进行分类。

        Args:
            document_text: 文献的完整文本

        Returns:
            分类结果
        """
        settings = get_settings()

        try:
            result = await self._executor.ainvoke(
                {"input": document_text}
            )
            output = result.get("output", "")
        except Exception as e:
            # Agent 执行失败时返回低置信度结果
            return ClassificationResult(
                category_code="UNKNOWN",
                category_name="分类失败",
                confidence=0.0,
                reasoning=f"分类过程出错: {str(e)}",
                rule_references=[],
                low_confidence=True,
            )

        return self._parse_result(output)

    def _parse_result(self, output: str) -> ClassificationResult:
        """解析 Agent 输出为结构化结果。

        Agent 输出可能是 JSON 或自由文本，此处做容错解析。
        """
        import json
        import re

        settings = get_settings()

        # 尝试从输出中提取 JSON
        json_match = re.search(r"\{[\s\S]*\}", output)
        if json_match:
            try:
                data = json.loads(json_match.group())
                confidence = float(data.get("confidence", 0.5))
                return ClassificationResult(
                    category_code=data.get("category_code", "UNKNOWN"),
                    category_name=data.get("category_name", "未知"),
                    confidence=confidence,
                    reasoning=data.get("reasoning", ""),
                    rule_references=data.get("rule_references", []),
                    low_confidence=confidence < settings.low_confidence_threshold,
                )
            except (json.JSONDecodeError, ValueError):
                pass

        # JSON 解析失败，作为自由文本处理
        return ClassificationResult(
            category_code="UNKNOWN",
            category_name="需人工审核",
            confidence=0.1,
            reasoning=output,
            rule_references=[],
            low_confidence=True,
        )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `pytest tests/test_agent.py -v`
Expected: 2 个测试通过

- [ ] **Step 5: 补充 _parse_result 测试**

```python
# 追加到 tests/test_agent.py

def test_parse_result_valid_json():
    """应正确解析 JSON 格式的 Agent 输出。"""
    from app.agent.classifier import DocumentClassifier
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
    from app.agent.classifier import DocumentClassifier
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
    from app.agent.classifier import DocumentClassifier
    mock_llm = MagicMock()
    mock_vs = MagicMock()
    mock_vs.is_loaded = True

    classifier = DocumentClassifier.__new__(DocumentClassifier)
    classifier._llm = mock_llm
    classifier._vectorstore = mock_vs

    result = classifier._parse_result("这应该是医学类文献")
    assert result.category_code == "UNKNOWN"
    assert result.low_confidence is True
```

- [ ] **Step 6: 运行全部 Agent 测试**

Run: `pytest tests/test_agent.py -v`
Expected: 5 个测试通过

- [ ] **Step 7: 提交**

```bash
git add app/agent/classifier.py tests/test_agent.py
git commit -m "feat: document classifier with ReAct agent"
```

---

### Task 7: FastAPI 路由与应用入口

**Files:**
- Create: `app/api/__init__.py`
- Create: `app/api/routes.py`
- Create: `app/main.py`
- Create: `tests/test_api.py`

- [ ] **Step 1: 创建 app/api/__init__.py**

```python
```

(空文件)

- [ ] **Step 2: 创建 routes.py**

```python
# app/api/routes.py
import asyncio
import os
import shutil
from datetime import datetime, timezone

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.agent.classifier import DocumentClassifier
from app.config import get_settings
from app.models.schemas import (
    BatchClassificationResponse,
    ClassificationResult,
    RulesStatus,
)
from app.pdf.extractor import extract_text_from_bytes
from app.rag.embeddings import create_embeddings
from app.rag.splitter import split_rules_text
from app.rag.vectorstore import RuleVectorStore

router = APIRouter()

# 全局向量库实例（服务启动后由 lifespan 或首次上传初始化）
_vectorstore: RuleVectorStore | None = None
_classifier: DocumentClassifier | None = None


def _get_vectorstore() -> RuleVectorStore:
    """获取全局向量库实例。"""
    global _vectorstore
    if _vectorstore is None:
        embeddings = create_embeddings()
        _vectorstore = RuleVectorStore(embeddings)
        # 尝试从磁盘加载已有索引
        _vectorstore.load()
    return _vectorstore


def _get_classifier() -> DocumentClassifier:
    """获取分类器实例，若规则未加载则抛出 400。"""
    global _classifier
    vs = _get_vectorstore()
    if not vs.is_loaded:
        raise HTTPException(
            status_code=400,
            detail="分类规则未加载，请先通过 POST /rules/upload 上传分类规则文件",
        )
    # 每次重新创建 classifier（确保与最新 vectorstore 绑定）
    from langchain_openai import ChatOpenAI

    settings = get_settings()
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0,
    )
    _classifier = DocumentClassifier(llm=llm, vectorstore=vs)
    return _classifier


@router.post("/classify", response_model=ClassificationResult)
async def classify_document(file: UploadFile = File(...)):
    """分类单篇文献。"""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="仅支持 PDF 文件")

    # 提取文本
    pdf_bytes = await file.read()
    try:
        text = extract_text_from_bytes(pdf_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    # 分类
    classifier = _get_classifier()
    result = await classifier.classify(text)
    return result


@router.post("/classify/batch", response_model=BatchClassificationResponse)
async def classify_batch(files: list[UploadFile] = File(...)):
    """批量分类文献。"""
    settings = get_settings()
    semaphore = asyncio.Semaphore(settings.batch_max_concurrency)

    async def _classify_one(f: UploadFile) -> ClassificationResult:
        async with semaphore:
            if not f.filename.lower().endswith(".pdf"):
                return ClassificationResult(
                    category_code="ERROR",
                    category_name="非PDF文件",
                    confidence=0.0,
                    reasoning=f"文件 {f.filename} 不是 PDF 格式",
                    rule_references=[],
                    low_confidence=True,
                )
            pdf_bytes = await f.read()
            try:
                text = extract_text_from_bytes(pdf_bytes)
            except ValueError as e:
                return ClassificationResult(
                    category_code="ERROR",
                    category_name="提取失败",
                    confidence=0.0,
                    reasoning=str(e),
                    rule_references=[],
                    low_confidence=True,
                )
            classifier = _get_classifier()
            return await classifier.classify(text)

    results = await asyncio.gather(
        *[_classify_one(f) for f in files],
        return_exceptions=True,
    )

    # 处理异常
    final_results = []
    for r in results:
        if isinstance(r, Exception):
            final_results.append(
                ClassificationResult(
                    category_code="ERROR",
                    category_name="处理异常",
                    confidence=0.0,
                    reasoning=str(r),
                    rule_references=[],
                    low_confidence=True,
                )
            )
        else:
            final_results.append(r)

    return BatchClassificationResponse(results=final_results)


@router.post("/rules/upload")
async def upload_rules(file: UploadFile = File(...)):
    """上传分类规则文件并重建向量索引。"""
    if not file.filename.lower().endswith((".txt", ".md")):
        raise HTTPException(
            status_code=422, detail="规则文件仅支持 .txt 或 .md 格式"
        )

    content = await file.read()
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(
            status_code=422, detail="规则文件编码错误，请使用 UTF-8 编码"
        )

    if not text.strip():
        raise HTTPException(status_code=422, detail="规则文件内容为空")

    # 保存规则文件
    settings = get_settings()
    os.makedirs(settings.rules_path, exist_ok=True)
    save_path = os.path.join(settings.rules_path, file.filename)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(text)

    # 切分并构建索引
    chunks = split_rules_text(text)
    if not chunks:
        raise HTTPException(status_code=422, detail="规则文件切分后无有效内容")

    vs = _get_vectorstore()
    vs.build_from_texts(chunks, document_count=1)
    vs.save()

    # 重置分类器（下次调用时重建）
    global _classifier
    _classifier = None

    return {
        "message": "分类规则已上传并建立索引",
        "chunk_count": len(chunks),
        "filename": file.filename,
    }


@router.get("/rules/status", response_model=RulesStatus)
async def get_rules_status():
    """查看规则索引状态。"""
    vs = _get_vectorstore()
    return RulesStatus(
        loaded=vs.is_loaded,
        document_count=vs.document_count,
        chunk_count=vs.chunk_count,
        last_updated=vs.last_updated,
    )


@router.get("/health")
async def health_check():
    """健康检查。"""
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}
```

- [ ] **Step 3: 创建 main.py**

```python
# app/main.py
from fastapi import FastAPI

from app.api.routes import router

app = FastAPI(
    title="文献分类智能体",
    description="基于 LangChain + RAG 的文献自动分类服务",
    version="0.1.0",
)

app.include_router(router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
```

- [ ] **Step 4: 编写 API 测试**

```python
# tests/test_api.py
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock, AsyncMock

from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_check(client):
    """健康检查应返回 200。"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"


def test_rules_status_no_rules(client):
    """未上传规则时状态应为未加载。"""
    response = client.get("/rules/status")
    assert response.status_code == 200
    data = response.json()
    assert data["loaded"] is False


def test_classify_without_rules(client):
    """未上传规则时分类应返回 400。"""
    response = client.post(
        "/classify",
        files={"file": ("test.pdf", b"fake pdf content", "application/pdf")},
    )
    assert response.status_code == 400


def test_classify_non_pdf(client):
    """非 PDF 文件应返回 422。"""
    response = client.post(
        "/classify",
        files={"file": ("test.txt", b"some text", "text/plain")},
    )
    assert response.status_code == 422


def test_upload_rules_wrong_format(client):
    """上传非 txt/md 规则文件应返回 422。"""
    response = client.post(
        "/rules/upload",
        files={"file": ("rules.pdf", b"content", "application/pdf")},
    )
    assert response.status_code == 422
```

- [ ] **Step 5: 运行 API 测试**

Run: `pytest tests/test_api.py -v`
Expected: 5 个测试通过

- [ ] **Step 6: 提交**

```bash
git add app/api/ app/main.py tests/test_api.py
git commit -m "feat: FastAPI routes and application entry point"
```

---

### Task 8: 集成测试与端到端验证

**Files:**
- Modify: `tests/test_agent.py`（追加集成测试标记）

- [ ] **Step 1: 添加集成测试（需真实 API Key，标记为 skipif）**

```python
# 追加到 tests/test_agent.py
import os
import pytest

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
```

- [ ] **Step 2: 运行单元测试确认无回归**

Run: `pytest tests/ -v -k "not integration"`
Expected: 所有非集成测试通过

- [ ] **Step 3: （可选）运行集成测试**

Run: `OPENAI_API_KEY=sk-xxx pytest tests/test_agent.py::test_classify_integration -v`
Expected: 如果 API Key 有效，测试通过

- [ ] **Step 4: 提交**

```bash
git add tests/test_agent.py
git commit -m "test: add integration test for full classification pipeline"
```

---

### Task 9: README 与收尾

**Files:**
- Create: `README.md`
- Create: `.gitignore`

- [ ] **Step 1: 创建 .gitignore**

```
__pycache__/
*.pyc
.env
data/vectorstore/
*.egg-info/
dist/
.venv/
venv/
.idea/
```

- [ ] **Step 2: 创建 README.md**

```markdown
# 文献分类智能体

基于 LangChain + FastAPI 的文献自动分类服务，使用 RAG + ReAct Agent 根据分类规则文件对学术论文 PDF 进行分类。

## 功能

- 📄 上传 PDF 文献，自动提取文本并分类
- 📋 上传自然语言分类规则，自动构建向量索引
- 🔍 RAG 检索相关规则，Agent 推理分类结果
- 📊 输出分类标签、置信度和分类理由（可解释）
- 🔄 支持批量分类（并发控制）

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 填入你的 API Key
```

### 3. 启动服务

```bash
python -m app.main
# 或
uvicorn app.main:app --reload
```

### 4. 使用 API

```bash
# 上传分类规则
curl -X POST http://localhost:8000/rules/upload \
  -F "file=@classification_rules.txt"

# 查看规则状态
curl http://localhost:8000/rules/status

# 分类单篇文献
curl -X POST http://localhost:8000/classify \
  -F "file=@paper.pdf"

# 批量分类
curl -X POST http://localhost:8000/classify/batch \
  -F "files=@paper1.pdf" \
  -F "files=@paper2.pdf"
```

## 配置说明

| 环境变量 | 说明 | 默认值 |
|----------|------|--------|
| OPENAI_API_KEY | OpenAI API Key | sk-placeholder |
| OPENAI_BASE_URL | OpenAI 兼容 API 地址 | https://api.openai.com/v1 |
| OPENAI_MODEL | 使用的模型名称 | gpt-4o |
| OPENAI_EMBEDDING_MODEL | Embedding 模型名称 | text-embedding-3-small |
| OPENAI_EMBEDDING_BASE_URL | Embedding API 地址（可选） | - |

支持任意 OpenAI 兼容 API，只需修改 `OPENAI_BASE_URL` 即可切换到 DeepSeek、通义千问等。

## 测试

```bash
# 单元测试
pytest tests/ -v -k "not integration"

# 集成测试（需要 API Key）
OPENAI_API_KEY=sk-xxx pytest tests/ -v
```
```

- [ ] **Step 3: 提交**

```bash
git add README.md .gitignore
git commit -m "docs: add README and gitignore"
```

---

### Task 10: 运行全量测试验证

**Files:** 无新文件

- [ ] **Step 1: 运行全量单元测试**

Run: `pytest tests/ -v -k "not integration"`
Expected: 所有测试通过

- [ ] **Step 2: 检查应用可启动**

Run: `python -c "from app.main import app; print('App loaded:', app.title)"`
Expected: 输出 `App loaded: 文献分类智能体`

- [ ] **Step 3: 最终提交**

```bash
git add -A
git commit -m "chore: final verification"
```
