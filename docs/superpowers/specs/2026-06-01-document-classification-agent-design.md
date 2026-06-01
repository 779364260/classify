# 文献分类智能体设计文档

> 日期: 2026-06-01
> 状态: 待实现

## 1. 概述

基于 LangChain 构建文献分类智能体，采用 RAG + Agent 架构，根据自然语言描述的文献分类规则文件，对学术论文 PDF 进行自动分类，输出分类标签和分类理由。

### 核心需求

| 维度 | 规格 |
|------|------|
| 规则文件 | 自然语言描述的文献分类规则文档 |
| 待分类文档 | 学术论文/期刊 PDF 文件 |
| LLM | OpenAI 接口（支持任意 OpenAI 兼容 API） |
| 分类规模 | 大量类别（>50个） |
| 运行方式 | Web API 服务（FastAPI） |
| 输入方式 | 上传 PDF 文件 |
| 输出需求 | 分类标签 + 分类理由（可解释性） |

## 2. 整体架构

```
┌─────────────────────────────────────────────────┐
│                  FastAPI 服务层                    │
│  POST /classify        分类单篇文献               │
│  POST /classify/batch  批量分类                  │
│  POST /rules/upload    上传/更新分类规则           │
│  GET  /rules/status    查看规则索引状态            │

│  GET  /health          健康检查                  │
└─────────────┬───────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────┐
│              LangChain Agent 核心层               │
│                                                  │
│  ┌──────────┐   ┌──────────────────────────┐    │
│  │ PDF 提取  │──▶│  ReAct Agent              │    │
│  │  Tool    │   │  ┌──────────────────────┐ │    │
│  └──────────┘   │  │ 规则检索 Tool (RAG)   │ │    │
│                 │  └──────────────────────┘ │    │
│                 │  ┌──────────────────────┐ │    │
│                 │  │ 文本分析 Tool         │ │    │
│                 │  └──────────────────────┘ │    │
│                 └──────────────────────────┘    │
└─────────────┬───────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────┐
│                  存储层                           │
│  ┌──────────────┐    ┌────────────────────┐      │
│  │ FAISS 向量库   │    │ 规则文件原文缓存    │      │
│  │ (分类规则)     │    │ (用于引用原文)      │      │
│  └──────────────┘    └────────────────────┘      │
└─────────────────────────────────────────────────┘
```

### 核心流程

1. 用户上传 PDF → PyMuPDF 提取文本
2. Agent 启动，先用文本分析 Tool 提取文献关键信息
3. Agent 用 RAG Tool 从向量库检索与文献相关的分类规则片段
4. Agent 结合文献内容和检索到的规则进行推理，输出分类标签和理由
5. 返回结构化结果（分类标签 + 理由 + 引用的规则原文）

### 技术栈

- **Web 框架**: FastAPI
- **LangChain**: `langchain` + `langchain-openai` + `langchain-community`
- **LLM**: OpenAI 接口（`langchain-openai` 的 `ChatOpenAI`，支持 `base_url` 配置兼容 API）
- **向量库**: FAISS（本地运行，零依赖）
- **PDF 提取**: PyMuPDF（`fitz`）
- **Embedding**: OpenAI Embedding 接口（`langchain-openai` 的 `OpenAIEmbeddings`，支持 `base_url` 配置）

## 3. Agent 设计

### Agent 类型

ReAct Agent（Reasoning + Acting），LLM 自主决定何时检索规则、何时分析文献。

### Tools

| Tool 名称 | 功能 | 输入 | 输出 |
|-----------|------|------|------|
| `retrieve_classification_rules` | RAG 检索与文献相关的分类规则片段 | 文献的主题/关键词 | 相关规则片段列表 |
| `analyze_document` | 提取文献关键信息（标题、摘要、关键词、研究方法等） | 文献全文 | 结构化摘要 |

### Agent 推理流程示例

```
1. [Thought] 我需要先了解这篇文献的内容
2. [Action] analyze_document(文献全文)
3. [Observation] 文献是关于"深度学习在医学影像中的应用"...

4. [Thought] 我需要查找与医学影像/深度学习相关的分类规则
5. [Action] retrieve_classification_rules("医学影像 深度学习 计算机辅助诊断")
6. [Observation] 找到3条相关规则...

7. [Thought] 根据文献内容，最匹配的是规则12和规则45...
8. [Final Answer] 分类: R319; 理由: 该文献研究...
```

### Prompt 设计要点

- **System Prompt**: 定义 Agent 角色为"文献分类专家"，说明分类任务目标
- **分类规则注入**: 通过 RAG Tool 动态注入，而非硬编码到 prompt 中
- **输出格式约束**: 使用 Pydantic 定义结构化输出，确保结果可解析

### 结构化输出 Schema

```python
class ClassificationResult(BaseModel):
    category_code: str          # 分类号，如 "R319"
    category_name: str          # 分类名，如 "医学信息技术"
    confidence: float           # 置信度 0-1
    reasoning: str             # 分类理由
    rule_references: list[str] # 引用的规则原文
```

## 4. RAG 管道设计

### 规则文件处理流程

```
规则文件(自然语言)
    → 按段落/条款切分(RecursiveCharacterTextSplitter)
    → Embedding(OpenAI Embedding 接口)
    → 存入 FAISS 向量库
    → 检索时返回 Top-K 相关片段
```

### 切分策略

- **chunk_size**: 500-800 字符（保证一个 chunk 包含完整的一条规则描述）
- **chunk_overlap**: 100-200 字符（避免规则描述被截断）
- **分隔符**: 优先按段落分隔，其次按句号

### 检索策略

- **检索 Top-K**: 5-8 条最相关规则片段
- **检索增强**: 将文献的标题+摘要+关键词作为查询词，多角度检索
- **去重**: 对检索结果按规则编号去重，避免同一规则的不同片段重复出现

### Embedding 选择

OpenAI Embedding 接口（`OpenAIEmbeddings`），通过 `base_url` 支持任意 OpenAI 兼容 API（如 DeepSeek、通义千问、本地 Ollama 等），默认使用 `text-embedding-3-small` 模型。

## 5. API 接口设计

### POST /classify

- **请求**: multipart/form-data，字段 `file` 为 PDF 文件
- **响应**: ClassificationResult JSON
- **错误**: PDF 提取失败返回 422，向量库为空返回 400

### POST /classify/batch

- **请求**: multipart/form-data，字段 `files` 为多个 PDF 文件
- **响应**: ClassificationResult[] JSON
- **并发控制**: 使用 `asyncio.gather` + `Semaphore(max=5)` 并发处理，避免 LLM API 限流

### POST /rules/upload

- **请求**: multipart/form-data，字段 `file` 为规则文件（txt/md）
- **响应**: 确认消息，自动重建 FAISS 索引

### GET /rules/status

- **响应**: 索引信息（文档数、chunk 数、最后更新时间）

### GET /health

- **响应**: 服务状态

## 6. 配置管理

通过 `.env` 文件和环境变量管理配置，支持任意 OpenAI 兼容 API：

```env
# LLM 配置
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=https://api.openai.com/v1    # 可替换为兼容 API 地址
OPENAI_MODEL=gpt-4o                          # 可替换为其他模型名

# Embedding 配置
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
# Embedding 可使用独立的 API 地址（如与 LLM 不同提供商）
# OPENAI_EMBEDDING_BASE_URL=https://api.openai.com/v1
```

`ChatOpenAI` 和 `OpenAIEmbeddings` 均通过 `base_url` 参数支持自定义 API 端点，可对接 DeepSeek、通义千问、智谱、本地 Ollama 等任何 OpenAI 兼容接口。

## 7. 项目目录结构

```
Classify/
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI 应用入口
│   ├── api/
│   │   ├── __init__.py
│   │   └── routes.py            # API 路由定义
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── classifier.py        # Agent 核心逻辑
│   │   ├── tools.py             # Agent Tools 定义
│   │   └── prompts.py           # Prompt 模板
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── splitter.py          # 规则文件切分逻辑
│   │   ├── embeddings.py        # Embedding 配置
│   │   └── vectorstore.py       # FAISS 向量库管理
│   ├── pdf/
│   │   ├── __init__.py
│   │   └── extractor.py         # PDF 文本提取
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py           # Pydantic 数据模型
│   └── config.py                # 配置管理
├── data/
│   ├── rules/                   # 分类规则文件存储
│   └── vectorstore/             # FAISS 索引持久化
├── tests/
│   ├── test_agent.py
│   ├── test_rag.py
│   └── test_api.py
├── requirements.txt
├── .env                         # API Key 等环境变量
└── README.md
```

## 7. 错误处理

| 场景 | 处理方式 |
|------|---------|
| PDF 提取失败（加密/扫描件） | 返回 422 + "无法提取文本" |
| LLM 调用超时/失败 | 重试 1 次（指数退避），仍失败返回 503 |
| 向量库为空（未上传规则） | 返回 400 + "请先上传分类规则文件" |
| 规则文件格式异常 | 返回 422 + 规则文件格式要求 |
| 分类结果置信度过低（<0.3） | 仍返回结果，标注 `low_confidence: true`（阈值为初始值，评估测试后调整） |

## 8. 测试策略

| 测试类型 | 覆盖内容 |
|----------|---------|
| 单元测试 | PDF 提取、规则切分、Embedding 调用、向量库 CRUD |
| 集成测试 | Agent 完整推理流程、RAG 检索+分类链路 |
| API 测试 | FastAPI 各端点的正常/异常请求 |
| 评估测试 | 准备已标注文献集，计算分类准确率、F1 |
