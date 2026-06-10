# 知识库增强设计

## 概述

对文献问答系统进行三项增强：向量库持久化（FAISS save/load）、检索重排序（DashScope Rerank 两阶段）、智能切片（规则识别标题切分）。保持现有 FAISS 架构，增量改进。

## 方案选择

**在现有 FAISS 上增强**（非替换为 ChromaDB/Milvus）：
- 与现有 RuleVectorStore 的 save/load 模式一致
- 改动最小，风险最低
- FAISS 单机性能足够

## 1. 向量库持久化

复用 `RuleVectorStore` 已有的 save/load 模式，在 `DocumentVectorStore` 上实现：

- **`save()`**：将 FAISS 索引序列化到 `data/vectorstore/doc_store/` 目录，同时保存 `_documents` 元数据为 `meta.json`
- **`load()`**：启动时从磁盘加载索引和元数据，没有则空初始化
- **增量保存**：每次 `add_document()` 和 `clear()` 后自动 `save()`
- **启动自动加载**：在 `_get_doc_store()` 单例初始化时调用 `load()`
- **清理**：`clear()` 同时删除磁盘文件

持久化目录结构：
```
data/vectorstore/doc_store/
  ├── index.faiss       # FAISS 索引文件
  ├── index.pkl         # FAISS 元数据 pkl
  └── meta.json         # DocMeta 列表 JSON
```

## 2. 检索重排序（Rerank）

在向量检索和 LLM 生成之间插入 Rerank 层，两阶段检索：

1. **粗召回**：FAISS 向量检索 `top_k=20`（比原来 6 多取，给 rerank 足够候选）
2. **精排序**：DashScope Rerank API（gte-rerank 模型）对 20 个候选重新打分排序，取 `top_k=6`

实现：

- 新建 `app/rag/reranker.py` — 封装 DashScope Rerank API
  - `rerank(query, documents, top_n) -> list[dict]`
  - 返回 `[{index, relevance_score, document}, ...]`
- `DocumentVectorStore.retrieve()` — 增加 `use_rerank` 参数，粗召回后调用 reranker 精排
- `DocumentChat.chat()` — 默认启用 rerank（`use_rerank=True`）
- 降级策略：rerank API 调用失败时，回退到纯向量检索结果，日志记录警告

配置新增：
```python
# app/config.py
rerank_model: str = "gte-rerank"           # DashScope Rerank 模型名
rerank_top_n: int = 6                       # Rerank 后取前 N 个
retrieval_top_k: int = 20                   # 粗召回数量
```

## 3. 智能切片

替换固定字数切分为规则识别标题切分：

识别规则（按优先级）：
1. 编号标题：`1.1`、`1.1.1`、`第三章`、`3.2.1` 等模式
2. 短行（< 30 字）后跟长段落的行

切分逻辑：
1. 先按识别到的标题将文档分成"章节段"
2. 每个章节段：≤ chunk_size 保留为一个 chunk；> chunk_size 用 RecursiveCharacterTextSplitter 二次切分
3. 每个 chunk 元数据增加 `section_title` 字段

降级策略：如果文档中没识别到任何标题模式，回退到固定字数切分。

实现：
- 修改 `app/rag/splitter.py` — 新增 `split_document_by_sections(text, chunk_size, chunk_overlap) -> list[tuple[str, dict]]`
  - 返回 `[(chunk_text, {"section_title": "..."}), ...]`
  - 内部调用现有的 `split_rules_text()` 做二次切分
- `DocumentVectorStore.add_document()` — 优先用智能切片，回退到固定切分
- `RuleVectorStore` 的规则切分不受影响

## 文件变更清单

| 文件 | 变更 |
|------|------|
| `app/rag/doc_vectorstore.py` | 新增 save/load，retrieve 增加 rerank 参数 |
| `app/rag/reranker.py` | 新建，封装 DashScope Rerank API |
| `app/rag/splitter.py` | 新增 `split_document_by_sections()` |
| `app/config.py` | 新增 rerank 相关配置 |
| `app/api/routes.py` | `_get_doc_store()` 启动时调用 load() |

## 测试

- 向量库持久化：add → save → 新实例 load → 检索结果一致
- Rerank：mock DashScope API，验证两阶段流程和降级
- 智能切片：含标题的文档按章节切分，无标题文档回退到固定切分
