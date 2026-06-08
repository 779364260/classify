# 企业级文献管理界面实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将前端重构为企业级文献管理系统风格（深色侧边栏分类树 + 审核归档流程），并扩展后端 API 支撑审核与文件夹功能。

**Architecture:** 后端新增 JSON 文件持久化的 DocumentStore 管理文献记录和文件夹树，复用现有 FAISS 向量库；前端单文件 index.html 完全重写，采用侧边栏导航 + 右侧动态视图切换。

**Tech Stack:** FastAPI + Pydantic + FAISS（后端）；Tailwind CSS CDN + 原生 JS（前端）

---

## 文件结构

| 文件 | 职责 | 操作 |
|---|---|---|
| `app/models/schemas.py` | 数据模型，新增 DocumentRecord、FolderNode 等 | 修改 |
| `app/store/document_store.py` | JSON 文件持久化的文献记录 + 文件夹树管理 | 新建 |
| `app/api/routes.py` | 新增 /documents、/folders/tree、/documents/{id}/move 等端点，修改分类端点 | 修改 |
| `app/config.py` | 新增 documents_path 配置 | 修改 |
| `static/index.html` | 前端完全重写 | 重写 |
| `tests/test_document_store.py` | DocumentStore 单元测试 | 新建 |
| `tests/test_api.py` | 新增 API 端点测试 | 修改 |
| `data/documents/` | 文献记录 JSON 存储目录 | 新建（运行时） |

---

## Task 1: 新增数据模型

**Files:**
- Modify: `app/models/schemas.py`

- [ ] **Step 1: 在 schemas.py 末尾添加 DocumentRecord 和 FolderNode 模型**

```python
class DocumentRecord(BaseModel):
    """文献记录——持久化分类结果与审核状态。"""

    doc_id: str = Field(description="文献唯一标识")
    filename: str = Field(description="文件名")
    category_code: str = Field(description="分类号，如 R319")
    category_name: str = Field(description="分类名")
    confidence: float = Field(description="置信度 0-1", ge=0.0, le=1.0)
    reasoning: str = Field(description="分类理由", default="")
    rule_references: list[str] = Field(description="引用规则", default_factory=list)
    low_confidence: bool = Field(description="低置信度标记", default=False)
    status: Literal["pending", "archived"] = Field(description="审核状态", default="pending")
    folder_path: str = Field(description="归档文件夹路径", default="")
    classified_at: str = Field(description="分类时间 ISO 格式")
    archived_at: str | None = Field(description="归档时间 ISO 格式", default=None)


class FolderNode(BaseModel):
    """文件夹树节点。"""

    name: str = Field(description="文件夹名")
    path: str = Field(description="完整路径，如 半导体/工艺")
    count: int = Field(description="该文件夹下文献数", default=0)
    children: list["FolderNode"] = Field(default_factory=list)
```

- [ ] **Step 2: 运行现有测试确认未破坏**

Run: `cd E:/E6006619/Classify && python -m pytest tests/ -v --tb=short -x`
Expected: 所有现有测试 PASS

- [ ] **Step 3: Commit**

```bash
git add app/models/schemas.py
git commit -m "feat: add DocumentRecord and FolderNode models for review workflow"
```

---

## Task 2: 实现 DocumentStore 持久化

**Files:**
- Create: `app/store/__init__.py`
- Create: `app/store/document_store.py`
- Create: `tests/test_document_store.py`

- [ ] **Step 1: 写 DocumentStore 的失败测试**

```python
# tests/test_document_store.py
import json
import os
import tempfile

import pytest

from app.store.document_store import DocumentStore
from app.models.schemas import DocumentRecord


@pytest.fixture
def store(tmp_path):
    """创建临时目录的 DocumentStore。"""
    return DocumentStore(data_dir=str(tmp_path))


def _make_record(doc_id="abc123", filename="test.pdf", category_code="半导体/工艺",
                  category_name="工艺", confidence=0.85):
    from datetime import datetime, timezone
    return DocumentRecord(
        doc_id=doc_id,
        filename=filename,
        category_code=category_code,
        category_name=category_name,
        confidence=confidence,
        classified_at=datetime.now(timezone.utc).isoformat(),
    )


def test_init_creates_directory(tmp_path):
    """初始化时应创建数据目录。"""
    data_dir = os.path.join(str(tmp_path), "subdir")
    store = DocumentStore(data_dir=data_dir)
    assert os.path.isdir(data_dir)


def test_add_and_get_document(store):
    """添加文献记录后应能按 ID 获取。"""
    rec = _make_record()
    store.add(rec)
    got = store.get(rec.doc_id)
    assert got is not None
    assert got.filename == "test.pdf"
    assert got.status == "pending"


def test_add_persists_to_disk(store):
    """添加记录后应持久化到 JSON 文件。"""
    rec = _make_record()
    store.add(rec)
    filepath = os.path.join(store.data_dir, "documents.json")
    assert os.path.exists(filepath)
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert rec.doc_id in data


def test_load_from_disk(store):
    """从磁盘加载已有记录。"""
    rec = _make_record()
    store.add(rec)
    store2 = DocumentStore(data_dir=store.data_dir)
    store2.load()
    got = store2.get(rec.doc_id)
    assert got is not None
    assert got.filename == "test.pdf"


def test_confirm_document(store):
    """确认归档后状态变为 archived。"""
    rec = _make_record()
    store.add(rec)
    store.confirm(rec.doc_id)
    got = store.get(rec.doc_id)
    assert got.status == "archived"
    assert got.folder_path == rec.category_code
    assert got.archived_at is not None


def test_reclassify_document(store):
    """修改分类后归档到新路径。"""
    rec = _make_record()
    store.add(rec)
    store.reclassify(rec.doc_id, new_category_code="半导体/器件",
                      new_category_name="器件")
    got = store.get(rec.doc_id)
    assert got.status == "archived"
    assert got.folder_path == "半导体/器件"
    assert got.category_code == "半导体/器件"


def test_list_pending(store):
    """列出待审核文献。"""
    store.add(_make_record(doc_id="1", confidence=0.9))
    store.add(_make_record(doc_id="2", confidence=0.4))
    store.confirm("1")
    pending = store.list_pending()
    assert len(pending) == 1
    assert pending[0].doc_id == "2"


def test_list_archived(store):
    """列出已归档文献。"""
    store.add(_make_record(doc_id="1"))
    store.add(_make_record(doc_id="2"))
    store.confirm("1")
    archived = store.list_archived()
    assert len(archived) == 1
    assert archived[0].doc_id == "1"


def test_batch_confirm(store):
    """批量确认归档。"""
    store.add(_make_record(doc_id="1"))
    store.add(_make_record(doc_id="2"))
    store.batch_confirm(["1", "2"])
    assert len(store.list_pending()) == 0
    assert len(store.list_archived()) == 2


def test_folder_tree(store):
    """文件夹树应反映已归档文献的路径。"""
    store.add(_make_record(doc_id="1", category_code="半导体/工艺"))
    store.add(_make_record(doc_id="2", category_code="半导体/器件"))
    store.add(_make_record(doc_id="3", category_code="材料/衬底"))
    store.confirm("1")
    store.confirm("2")
    store.confirm("3")
    tree = store.get_folder_tree()
    # 顶级应有"半导体"和"材料"
    top_names = [node.name for node in tree]
    assert "半导体" in top_names
    assert "材料" in top_names
    # 半导体下应有工艺和器件
    semi = [n for n in tree if n.name == "半导体"][0]
    child_names = [c.name for c in semi.children]
    assert "工艺" in child_names
    assert "器件" in child_names


def test_folder_tree_counts(store):
    """文件夹计数应正确。"""
    store.add(_make_record(doc_id="1", category_code="半导体/工艺"))
    store.add(_make_record(doc_id="2", category_code="半导体/工艺"))
    store.add(_make_record(doc_id="3", category_code="半导体/器件"))
    store.confirm("1")
    store.confirm("2")
    store.confirm("3")
    tree = store.get_folder_tree()
    semi = [n for n in tree if n.name == "半导体"][0]
    gongyi = [c for c in semi.children if c.name == "工艺"][0]
    assert gongyi.count == 2


def test_move_document(store):
    """移动已归档文献到其他文件夹。"""
    store.add(_make_record(doc_id="1", category_code="半导体/工艺"))
    store.confirm("1")
    store.move("1", "半导体/器件")
    got = store.get("1")
    assert got.folder_path == "半导体/器件"


def test_move_pending_raises(store):
    """移动待审核文献应报错。"""
    store.add(_make_record(doc_id="1"))
    with pytest.raises(ValueError, match="仅已归档文献可移动"):
        store.move("1", "半导体/器件")
```

- [ ] **Step 2: 运行测试确认全部失败**

Run: `cd E:/E6006619/Classify && python -m pytest tests/test_document_store.py -v --tb=short`
Expected: FAIL — ModuleNotFoundError: No module named 'app.store'

- [ ] **Step 3: 实现 DocumentStore**

```python
# app/store/__init__.py
# (空文件)
```

```python
# app/store/document_store.py
import json
import os
from collections import defaultdict
from datetime import datetime, timezone

from app.models.schemas import DocumentRecord, FolderNode


class DocumentStore:
    """文献记录持久化存储——JSON 文件后端。

    职责：
    - 管理 DocumentRecord 的 CRUD
    - 审核状态流转（pending → archived）
    - 生成文件夹树
    """

    def __init__(self, data_dir: str = "data/documents"):
        self.data_dir = data_dir
        self._records: dict[str, DocumentRecord] = {}
        os.makedirs(data_dir, exist_ok=True)
        self.load()

    def load(self) -> None:
        """从磁盘加载文献记录。"""
        filepath = os.path.join(self.data_dir, "documents.json")
        if not os.path.exists(filepath):
            return
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._records = {
            k: DocumentRecord(**v) for k, v in data.items()
        }

    def _save(self) -> None:
        """持久化到磁盘。"""
        filepath = os.path.join(self.data_dir, "documents.json")
        data = {k: v.model_dump() for k, v in self._records.items()}
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def add(self, record: DocumentRecord) -> None:
        """添加文献记录。"""
        self._records[record.doc_id] = record
        self._save()

    def get(self, doc_id: str) -> DocumentRecord | None:
        """按 ID 获取文献记录。"""
        return self._records.get(doc_id)

    def confirm(self, doc_id: str) -> None:
        """确认归档——状态变为 archived，文件夹路径设为 category_code。"""
        rec = self._records.get(doc_id)
        if rec is None:
            raise ValueError(f"文献 {doc_id} 不存在")
        rec.status = "archived"
        rec.folder_path = rec.category_code
        rec.archived_at = datetime.now(timezone.utc).isoformat()
        self._save()

    def reclassify(self, doc_id: str, new_category_code: str,
                   new_category_name: str) -> None:
        """修改分类路径后归档。"""
        rec = self._records.get(doc_id)
        if rec is None:
            raise ValueError(f"文献 {doc_id} 不存在")
        rec.category_code = new_category_code
        rec.category_name = new_category_name
        rec.status = "archived"
        rec.folder_path = new_category_code
        rec.archived_at = datetime.now(timezone.utc).isoformat()
        self._save()

    def batch_confirm(self, doc_ids: list[str]) -> None:
        """批量确认归档。"""
        for doc_id in doc_ids:
            self.confirm(doc_id)

    def list_pending(self) -> list[DocumentRecord]:
        """列出所有待审核文献。"""
        return [r for r in self._records.values() if r.status == "pending"]

    def list_archived(self) -> list[DocumentRecord]:
        """列出所有已归档文献。"""
        return [r for r in self._records.values() if r.status == "archived"]

    def list_all(self) -> list[DocumentRecord]:
        """列出所有文献。"""
        return list(self._records.values())

    def move(self, doc_id: str, new_folder_path: str) -> None:
        """移动已归档文献到其他文件夹。"""
        rec = self._records.get(doc_id)
        if rec is None:
            raise ValueError(f"文献 {doc_id} 不存在")
        if rec.status != "archived":
            raise ValueError("仅已归档文献可移动")
        rec.folder_path = new_folder_path
        self._save()

    def list_by_folder(self, folder_path: str) -> list[DocumentRecord]:
        """列出指定文件夹下的已归档文献。"""
        return [
            r for r in self._records.values()
            if r.status == "archived" and r.folder_path == folder_path
        ]

    def get_folder_tree(self) -> list[FolderNode]:
        """根据已归档文献的 folder_path 生成文件夹树。"""
        # 统计每个路径下的文献数
        path_counts: dict[str, int] = defaultdict(int)
        for rec in self._records.values():
            if rec.status == "archived" and rec.folder_path:
                path_counts[rec.folder_path] += 1

        # 构建嵌套树
        root: list[FolderNode] = []
        node_map: dict[str, FolderNode] = {}

        for path, count in sorted(path_counts.items()):
            parts = path.split("/")
            current_path = ""
            for i, part in enumerate(parts):
                current_path = "/".join(parts[: i + 1])
                if current_path not in node_map:
                    node = FolderNode(
                        name=part,
                        path=current_path,
                        count=0,
                        children=[],
                    )
                    node_map[current_path] = node
                    if i == 0:
                        root.append(node)
                    else:
                        parent_path = "/".join(parts[:i])
                        parent = node_map.get(parent_path)
                        if parent:
                            parent.children.append(node)
            # 叶子路径设置计数
            node_map[path].count = count

        # 父节点计数 = 自身 + 所有子节点的文献数之和
        def _propagate_count(node: FolderNode) -> int:
            total = node.count
            for child in node.children:
                total += _propagate_count(child)
            node.count = total
            return total

        for node in root:
            _propagate_count(node)

        return root
```

- [ ] **Step 4: 运行测试确认全部通过**

Run: `cd E:/E6006619/Classify && python -m pytest tests/test_document_store.py -v --tb=short`
Expected: 全部 PASS

- [ ] **Step 5: Commit**

```bash
git add app/store/ tests/test_document_store.py
git commit -m "feat: add DocumentStore with JSON persistence and folder tree"
```

---

## Task 3: 配置与路由注册

**Files:**
- Modify: `app/config.py`
- Modify: `app/api/routes.py`

- [ ] **Step 1: 在 Settings 中添加 documents_path 配置项**

在 `app/config.py` 的 `Settings` 类中，在 `rules_path` 行后添加：

```python
    # 文献记录持久化路径
    documents_path: str = "data/documents"
```

- [ ] **Step 2: 在 routes.py 中导入并初始化 DocumentStore**

在 `routes.py` 顶部的 import 区添加：

```python
from app.store.document_store import DocumentStore
from app.models.schemas import (
    BatchDoneEvent,
    BatchErrorEvent,
    BatchResultEvent,
    ChatRequest,
    ClassificationResult,
    DocumentRecord,
    RulesStatus,
)
```

在全局单例区（`_embeddings_instance = None` 之后）添加：

```python
_doc_store_persist: DocumentStore | None = None


def _get_doc_store_persist() -> DocumentStore:
    """获取全局文献记录持久化存储实例。"""
    global _doc_store_persist
    if _doc_store_persist is None:
        settings = get_settings()
        _doc_store_persist = DocumentStore(data_dir=settings.documents_path)
    return _doc_store_persist
```

- [ ] **Step 3: 运行现有测试确认未破坏**

Run: `cd E:/E6006619/Classify && python -m pytest tests/ -v --tb=short -x`
Expected: 全部 PASS

- [ ] **Step 4: Commit**

```bash
git add app/config.py app/api/routes.py
git commit -m "feat: add documents_path config and DocumentStore singleton in routes"
```

---

## Task 4: 分类端点集成 DocumentStore

**Files:**
- Modify: `app/api/routes.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: 修改 /classify 端点——分类完成后将结果写入 DocumentStore**

在 `routes.py` 的 `classify_document` 函数中，在 `return result` 之前添加：

```python
    # 将分类结果写入持久化存储（状态=pending）
    try:
        import uuid
        from datetime import datetime, timezone
        store = _get_doc_store_persist()
        rec = DocumentRecord(
            doc_id=uuid.uuid4().hex[:12],
            filename=_safe_filename(file.filename),
            category_code=result.category_code,
            category_name=result.category_name,
            confidence=result.confidence,
            reasoning=result.reasoning,
            rule_references=result.rule_references,
            low_confidence=result.low_confidence,
            status="pending",
            classified_at=datetime.now(timezone.utc).isoformat(),
        )
        store.add(rec)
    except Exception:
        logger.warning("分类结果写入持久化存储失败，不影响分类返回")
```

- [ ] **Step 2: 修改 /classify/batch 端点——批量分类结果同样写入 DocumentStore**

在 `_classify_one` 函数中，在 `succeeded += 1` 之后添加：

```python
                # 将分类结果写入持久化存储
                try:
                    import uuid
                    from app.models.schemas import DocumentRecord
                    rec = DocumentRecord(
                        doc_id=uuid.uuid4().hex[:12],
                        filename=filename,
                        category_code=result.category_code,
                        category_name=result.category_name,
                        confidence=result.confidence,
                        reasoning=result.reasoning,
                        rule_references=result.rule_references,
                        low_confidence=result.low_confidence,
                        status="pending",
                        classified_at=datetime.now(timezone.utc).isoformat(),
                    )
                    _get_doc_store_persist().add(rec)
                except Exception:
                    logger.warning("批量分类结果写入持久化存储失败")
```

注意：`uuid` 和 `DocumentRecord` 已在文件顶部导入，此处的 import 只是确保在 `_classify_one` 闭包内可访问。实际实现时应将这些 import 移到文件顶部。

- [ ] **Step 3: 运行现有测试确认未破坏**

Run: `cd E:/E6006619/Classify && python -m pytest tests/test_api.py -v --tb=short -x`
Expected: 全部 PASS（分类结果现在额外写入 DocumentStore，不影响返回值）

- [ ] **Step 4: Commit**

```bash
git add app/api/routes.py
git commit -m "feat: classify endpoints now persist results to DocumentStore as pending"
```

---

## Task 5: 新增文档管理 API 端点

**Files:**
- Modify: `app/api/routes.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: 添加 GET /documents 端点**

在 `routes.py` 末尾（`health_check` 之前）添加：

```python
@router.get("/documents")
async def list_documents(status: str | None = None):
    """获取文献列表，可按状态过滤。"""
    store = _get_doc_store_persist()
    if status == "pending":
        records = store.list_pending()
    elif status == "archived":
        records = store.list_archived()
    else:
        records = store.list_all()
    return {"documents": [r.model_dump() for r in records]}


@router.post("/documents/{doc_id}/confirm")
async def confirm_document(doc_id: str):
    """确认归档单篇文献。"""
    store = _get_doc_store_persist()
    rec = store.get(doc_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"文献 {doc_id} 不存在")
    if rec.status == "archived":
        raise HTTPException(status_code=400, detail="文献已归档")
    store.confirm(doc_id)
    return {"message": "文献已确认归档", "doc_id": doc_id}


class ReclassifyRequest(BaseModel):
    """修改分类请求体。"""
    new_category_code: str = Field(description="新分类路径")
    new_category_name: str = Field(description="新分类名称")


@router.post("/documents/{doc_id}/reclassify")
async def reclassify_document(doc_id: str, request: ReclassifyRequest):
    """修改分类路径后归档。"""
    store = _get_doc_store_persist()
    rec = store.get(doc_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"文献 {doc_id} 不存在")
    if rec.status == "archived":
        raise HTTPException(status_code=400, detail="文献已归档")
    store.reclassify(doc_id, request.new_category_code, request.new_category_name)
    return {"message": "文献已修改分类并归档", "doc_id": doc_id}


@router.post("/documents/batch-confirm")
async def batch_confirm_documents(doc_ids: list[str]):
    """批量确认归档。"""
    store = _get_doc_store_persist()
    for doc_id in doc_ids:
        rec = store.get(doc_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"文献 {doc_id} 不存在")
        if rec.status == "archived":
            raise HTTPException(status_code=400, detail=f"文献 {doc_id} 已归档")
    store.batch_confirm(doc_ids)
    return {"message": f"已确认归档 {len(doc_ids)} 篇文献", "count": len(doc_ids)}


@router.get("/folders/tree")
async def get_folder_tree():
    """获取文件夹树。"""
    store = _get_doc_store_persist()
    tree = store.get_folder_tree()
    return {"tree": [node.model_dump() for node in tree]}


class MoveRequest(BaseModel):
    """移动文献到其他文件夹的请求体。"""
    new_folder_path: str = Field(description="目标文件夹路径")


@router.post("/documents/{doc_id}/move")
async def move_document(doc_id: str, request: MoveRequest):
    """移动已归档文献到其他文件夹（手动调整）。"""
    store = _get_doc_store_persist()
    rec = store.get(doc_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"文献 {doc_id} 不存在")
    if rec.status != "archived":
        raise HTTPException(status_code=400, detail="仅已归档文献可移动")
    store.move(doc_id, request.new_folder_path)
    return {"message": "文献已移动", "doc_id": doc_id, "new_folder": request.new_folder_path}
```

- [ ] **Step 2: 写 API 端点测试**

在 `tests/test_api.py` 中添加：

```python
# 在文件顶部的 import 区添加
from app.store.document_store import DocumentStore
from app.models.schemas import DocumentRecord


# 在 _reset_globals fixture 中添加重置
# 在 fixture 函数体内添加：
    import app.api.routes as r
    r._doc_store_persist = None


def test_list_documents_empty(client):
    """无文献时返回空列表。"""
    res = client.get("/documents")
    assert res.status_code == 200
    assert res.json()["documents"] == []


def test_list_documents_with_pending(client, tmp_path):
    """分类后文献状态为 pending。"""
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    rec = DocumentRecord(
        doc_id="test1",
        filename="test.pdf",
        category_code="半导体/工艺",
        category_name="工艺",
        confidence=0.85,
        classified_at="2026-01-01T00:00:00Z",
    )
    r._doc_store_persist.add(rec)
    res = client.get("/documents?status=pending")
    assert res.status_code == 200
    docs = res.json()["documents"]
    assert len(docs) == 1
    assert docs[0]["status"] == "pending"


def test_confirm_document(client, tmp_path):
    """确认归档后状态变为 archived。"""
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    rec = DocumentRecord(
        doc_id="test2",
        filename="test.pdf",
        category_code="半导体/工艺",
        category_name="工艺",
        confidence=0.85,
        classified_at="2026-01-01T00:00:00Z",
    )
    r._doc_store_persist.add(rec)
    res = client.post("/documents/test2/confirm")
    assert res.status_code == 200
    got = r._doc_store_persist.get("test2")
    assert got.status == "archived"


def test_reclassify_document(client, tmp_path):
    """修改分类后归档。"""
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    rec = DocumentRecord(
        doc_id="test3",
        filename="test.pdf",
        category_code="半导体/工艺",
        category_name="工艺",
        confidence=0.85,
        classified_at="2026-01-01T00:00:00Z",
    )
    r._doc_store_persist.add(rec)
    res = client.post("/documents/test3/reclassify?new_category_code=半导体/器件&new_category_name=器件")
    assert res.status_code == 200
    got = r._doc_store_persist.get("test3")
    assert got.folder_path == "半导体/器件"


def test_batch_confirm(client, tmp_path):
    """批量确认归档。"""
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    for i in range(3):
        rec = DocumentRecord(
            doc_id=f"b{i}",
            filename=f"test{i}.pdf",
            category_code="半导体/工艺",
            category_name="工艺",
            confidence=0.8,
            classified_at="2026-01-01T00:00:00Z",
        )
        r._doc_store_persist.add(rec)
    res = client.post("/documents/batch-confirm", json=["b0", "b1", "b2"])
    assert res.status_code == 200
    assert len(r._doc_store_persist.list_pending()) == 0


def test_folder_tree(client, tmp_path):
    """文件夹树返回正确结构。"""
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    rec = DocumentRecord(
        doc_id="f1",
        filename="test.pdf",
        category_code="半导体/工艺",
        category_name="工艺",
        confidence=0.85,
        classified_at="2026-01-01T00:00:00Z",
    )
    r._doc_store_persist.add(rec)
    r._doc_store_persist.confirm("f1")
    res = client.get("/folders/tree")
    assert res.status_code == 200
    tree = res.json()["tree"]
    assert len(tree) > 0
```

- [ ] **Step 3: 运行新测试**

Run: `cd E:/E6006619/Classify && python -m pytest tests/test_api.py -v --tb=short -k "document or folder or batch_confirm" -x`
Expected: 全部 PASS

- [ ] **Step 4: 运行全部测试**

Run: `cd E:/E6006619/Classify && python -m pytest tests/ -v --tb=short -x`
Expected: 全部 PASS

- [ ] **Step 5: Commit**

```bash
git add app/api/routes.py tests/test_api.py
git commit -m "feat: add document management and folder tree API endpoints"
```

---

## Task 6: 前端重写——HTML 结构与侧边栏

**Files:**
- Rewrite: `static/index.html`

这是最大的任务。前端完全重写为侧边栏布局。由于是单文件，整个 index.html 将被重写。

- [ ] **Step 1: 重写 index.html 的 HTML 结构**

新的 HTML 结构包含：
- Header：系统名称 + 规则状态徽章
- 深色侧边栏（左侧 240px 固定）：功能入口 + 文件夹树
- 主内容区（右侧）：5 个视图 div（classify / review / folder / chat / rules），通过 JS 切换显示

Tailwind 配置扩展颜色：
```javascript
tailwind.config = {
    theme: {
        extend: {
            colors: {
                sidebar: { DEFAULT: '#1e293b', hover: '#334155', active: '#3b82f6' },
                content: { bg: '#f8fafc', card: '#ffffff' },
                primary: { 50: '#eff6ff', 100: '#dbeafe', 200: '#bfdbfe', 300: '#93c5fd', 400: '#60a5fa', 500: '#3b82f6', 600: '#2563eb', 700: '#1d4ed8' },
                accent: { 50: '#f0fdf4', 100: '#dcfce7', 400: '#4ade80', 500: '#22c55e', 600: '#16a34a' },
                danger: { 50: '#fef2f2', 100: '#fee2e2', 400: '#f87171', 500: '#ef4444', 600: '#dc2626' },
                warning: { 50: '#fffbeb', 100: '#fef3c7', 400: '#fbbf24', 500: '#f59e0b', 600: '#d97706' },
            }
        }
    }
}
```

关键 CSS：
```css
[x-cloak] { display: none !important; }
.fade-in { animation: fadeIn 0.3s ease-out; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
.spinner { border: 3px solid #e5e7eb; border-top-color: #3b82f6; border-radius: 50%; width: 20px; height: 20px; animation: spin 0.8s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }
.confidence-bar { transition: width 0.6s ease-out; }
.chat-bubble-user { background: #eff6ff; border-radius: 12px 12px 4px 12px; }
.chat-bubble-ai { background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 12px 12px 12px 4px; }
.typing-cursor::after { content: '▊'; animation: blink 1s step-end infinite; }
@keyframes blink { 0%, 100% { opacity: 1; } 50% { opacity: 0; } }
.drag-active { border-color: #3b82f6 !important; background-color: #eff6ff !important; }
```

Header 部分：
```html
<header class="bg-white border-b border-gray-200 shadow-sm">
    <div class="flex items-center justify-between px-4 py-3">
        <div class="flex items-center gap-3">
            <div class="w-8 h-8 bg-primary-600 rounded-lg flex items-center justify-center">
                <svg class="w-4 h-4 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2m-6 9l2 2 4-4"/></svg>
            </div>
            <div>
                <h1 class="text-base font-semibold text-gray-900">半导体文献分类系统</h1>
            </div>
        </div>
        <div id="status-badge" class="flex items-center gap-2 px-3 py-1 rounded-full text-xs font-medium bg-gray-100 text-gray-600">
            <span class="w-2 h-2 rounded-full bg-gray-400"></span>
            <span id="status-text">检测中...</span>
        </div>
    </div>
</header>
```

主布局：
```html
<div class="flex" style="height: calc(100vh - 52px);">
    <!-- 深色侧边栏 -->
    <aside id="sidebar" class="w-60 bg-sidebar flex flex-col text-gray-300 flex-shrink-0">
        <!-- Logo 区域 -->
        <div class="px-4 py-4 border-b border-gray-700">
            <div class="text-sm font-semibold text-gray-400">📂 文献管理</div>
        </div>
        <!-- 功能入口 -->
        <nav class="px-2 py-3 space-y-1">
            <button onclick="switchView('classify')" id="nav-classify" class="nav-item active w-full text-left px-3 py-2 rounded-lg text-sm font-medium flex items-center gap-2">
                <span>🏷️</span> 文献分类
            </button>
            <button onclick="switchView('review')" id="nav-review" class="nav-item w-full text-left px-3 py-2 rounded-lg text-sm font-medium flex items-center justify-between">
                <span class="flex items-center gap-2"><span>⏳</span> 待审核</span>
                <span id="pending-badge" class="hidden bg-warning-500 text-sidebar text-xs font-bold px-1.5 py-0.5 rounded-full">0</span>
            </button>
            <button onclick="switchView('chat')" id="nav-chat" class="nav-item w-full text-left px-3 py-2 rounded-lg text-sm font-medium flex items-center gap-2">
                <span>💬</span> 文献对话
            </button>
            <button onclick="switchView('rules')" id="nav-rules" class="nav-item w-full text-left px-3 py-2 rounded-lg text-sm font-medium flex items-center gap-2">
                <span>⚙️</span> 规则管理
            </button>
        </nav>
        <!-- 分隔线 -->
        <div class="border-t border-gray-700 mx-3"></div>
        <!-- 文件夹树 -->
        <div class="px-3 py-3 flex-1 overflow-y-auto">
            <div class="text-xs font-semibold text-gray-500 mb-2 px-1">已归档文件夹</div>
            <div id="folder-tree" class="space-y-0.5 text-sm">
                <!-- JS 动态渲染 -->
            </div>
        </div>
    </aside>

    <!-- 主内容区 -->
    <main class="flex-1 bg-content-bg overflow-y-auto">
        <!-- 5 个视图，JS 切换显示 -->
        <div id="view-classify" class="view-panel p-6"><!-- 分类视图 --></div>
        <div id="view-review" class="view-panel p-6 hidden"><!-- 待审核视图 --></div>
        <div id="view-folder" class="view-panel p-6 hidden"><!-- 文件夹视图 --></div>
        <div id="view-chat" class="view-panel hidden"><!-- 对话视图 --></div>
        <div id="view-rules" class="view-panel p-6 hidden"><!-- 规则管理视图 --></div>
    </main>
</div>
```

侧边栏导航项样式（通过 JS 切换 active 类）：
```css
.nav-item { color: #94a3b8; transition: all 0.15s; }
.nav-item:hover { background: #334155; color: #e2e8f0; }
.nav-item.active { background: #3b82f6; color: #ffffff; }
.folder-item { padding: 4px 8px; border-radius: 4px; cursor: pointer; color: #cbd5e1; }
.folder-item:hover { background: #334155; }
.folder-item.active { background: #334155; color: #e2e8f0; }
```

- [ ] **Step 2: 在浏览器中验证布局结构**

启动服务器，打开浏览器，确认：
- 深色侧边栏在左侧
- 侧边栏有 4 个功能入口 + 分隔线 + 文件夹树区域
- Header 有系统名称和状态徽章
- 右侧主内容区可显示

- [ ] **Step 3: Commit**

```bash
git add static/index.html
git commit -m "feat: rewrite frontend HTML structure with dark sidebar layout"
```

---

## Task 7: 前端——分类视图

**Files:**
- Modify: `static/index.html`

- [ ] **Step 1: 实现 view-classify 的 HTML 和 JS**

分类视图内容：

```html
<div id="view-classify" class="view-panel p-6 max-w-4xl">
    <div class="flex items-center justify-between mb-5">
        <h2 class="text-lg font-bold text-gray-900">🏷️ 文献分类</h2>
        <div id="classify-rules-badge" class="text-xs text-gray-400">规则状态加载中...</div>
    </div>

    <!-- 拖拽上传区 -->
    <div id="classify-drop-zone" class="border-2 border-dashed border-primary-300 rounded-xl p-8 text-center cursor-pointer hover:border-primary-500 hover:bg-primary-50/30 transition-all mb-5"
         onclick="document.getElementById('classify-file-input').click()">
        <div class="text-3xl mb-3">📤</div>
        <p class="text-sm text-gray-700 font-medium">拖拽 PDF 文件到这里</p>
        <p class="text-xs text-gray-400 mt-1 mb-4">支持多篇同时上传，最多 20 个文件</p>
        <div class="flex justify-center gap-3" onclick="event.stopPropagation();">
            <button onclick="document.getElementById('classify-file-input').click()" class="px-4 py-2 bg-primary-600 text-white rounded-lg text-sm font-medium hover:bg-primary-700">选择文件</button>
            <button onclick="document.getElementById('classify-folder-input').click()" class="px-4 py-2 bg-primary-50 text-primary-700 rounded-lg text-sm font-medium hover:bg-primary-100">选择文件夹</button>
        </div>
        <input type="file" id="classify-file-input" multiple accept=".pdf" class="hidden" onchange="handleClassifyFileSelect(this)">
        <input type="file" id="classify-folder-input" webkitdirectory class="hidden" onchange="handleClassifyFolderSelect(this)">
    </div>

    <!-- 已选文件预览队列 -->
    <div id="classify-queue" class="hidden mb-5">
        <div class="flex items-center justify-between mb-2">
            <span class="text-sm font-medium text-gray-700">已选择 <span id="classify-queue-count">0</span> 个文件</span>
            <button onclick="clearClassifyQueue()" class="text-xs text-gray-400 hover:text-gray-600">清空</button>
        </div>
        <div id="classify-queue-list" class="flex flex-wrap gap-2 mb-3"></div>
        <button onclick="startClassify()" id="classify-start-btn" class="px-5 py-2.5 bg-primary-600 text-white rounded-lg text-sm font-medium hover:bg-primary-700 disabled:opacity-50">开始分类</button>
    </div>

    <!-- 分类进度 -->
    <div id="classify-progress" class="hidden mb-5">
        <div class="bg-white rounded-xl border border-gray-200 p-4">
            <div class="flex justify-between text-sm mb-2">
                <span class="font-semibold text-gray-900">分类进度</span>
                <span id="classify-progress-text" class="text-gray-500">0 / 0</span>
            </div>
            <div class="w-full bg-gray-200 rounded-full h-2">
                <div id="classify-progress-bar" class="h-2 rounded-full bg-gradient-to-r from-primary-500 to-accent-500 transition-all" style="width:0%"></div>
            </div>
        </div>
    </div>

    <!-- 分类结果列表 -->
    <div id="classify-results" class="space-y-3"></div>
</div>
```

JS 逻辑要点：
- `classifyQueue` 数组管理待分类文件
- `startClassify()` 调用 `/classify/batch`（SSE），完成后刷新 pending badge 和文件夹树
- 拖拽区支持文件和文件夹
- 结果卡片显示分类路径、置信度 badge、状态标签"待审核"

- [ ] **Step 2: 在浏览器中验证分类视图**

上传 PDF 文件，确认：
- 拖拽区正常工作
- 文件预览队列显示
- "开始分类"触发批量分类
- 结果卡片正确显示

- [ ] **Step 3: Commit**

```bash
git add static/index.html
git commit -m "feat: implement classify view with multi-file upload queue"
```

---

## Task 8: 前端——待审核视图

**Files:**
- Modify: `static/index.html`

- [ ] **Step 1: 实现 view-review 的 HTML 和 JS**

```html
<div id="view-review" class="view-panel p-6 max-w-4xl hidden">
    <div class="flex items-center justify-between mb-5">
        <h2 class="text-lg font-bold text-gray-900">⏳ 待审核</h2>
        <div class="flex items-center gap-3">
            <label class="flex items-center gap-2 text-sm text-gray-600">
                <input type="checkbox" id="review-select-all" onchange="toggleSelectAll(this.checked)" class="rounded"> 全选
            </label>
            <button onclick="batchConfirm()" id="batch-confirm-btn" class="px-4 py-2 bg-accent-600 text-white rounded-lg text-sm font-medium hover:bg-accent-700 disabled:opacity-50" disabled>批量确认</button>
        </div>
    </div>
    <div id="review-list" class="space-y-3">
        <div class="text-center py-8 text-gray-400 text-sm">暂无待审核文献</div>
    </div>
</div>
```

JS 逻辑要点：
- `fetchPendingDocuments()` 调用 `GET /documents?status=pending` 获取列表
- 每张审核卡片：
  - 文献名 + 复选框
  - 分类路径（蓝色面包屑）
  - 置信度进度条 + badge
  - 分类理由（可展开）
  - 操作按钮：✓ 确认归档 / ✏️ 修改分类 / 💬 对话
- "确认归档" 调用 `POST /documents/{doc_id}/confirm`，成功后刷新列表
- "修改分类" 弹出模态对话框（文件夹树选择器），调用 `POST /documents/{doc_id}/reclassify`
- "批量确认" 调用 `POST /documents/batch-confirm`
- 切换到审核视图时自动刷新列表

- [ ] **Step 2: 实现修改分类的模态对话框**

```html
<!-- 修改分类模态对话框 -->
<div id="reclassify-modal" class="hidden fixed inset-0 bg-black/50 flex items-center justify-center z-50">
    <div class="bg-white rounded-xl shadow-xl w-96 max-h-[80vh] overflow-hidden">
        <div class="px-5 py-4 border-b border-gray-200">
            <h3 class="text-sm font-semibold text-gray-900">修改分类路径</h3>
        </div>
        <div class="p-5 overflow-y-auto max-h-60" id="reclassify-folder-tree">
            <!-- JS 渲染文件夹树 -->
        </div>
        <div class="px-5 py-3 border-t border-gray-200 flex justify-end gap-3">
            <button onclick="closeReclassifyModal()" class="px-4 py-2 text-sm text-gray-600 hover:bg-gray-100 rounded-lg">取消</button>
            <button onclick="confirmReclassify()" id="reclassify-confirm-btn" class="px-4 py-2 text-sm bg-primary-600 text-white rounded-lg hover:bg-primary-700 disabled:opacity-50" disabled>确认归档</button>
        </div>
    </div>
</div>
```

- [ ] **Step 3: 在浏览器中验证审核流程**

分类几篇文献后，切换到待审核视图，确认：
- 审核卡片正确显示
- 单个确认归档后文献从列表消失
- 修改分类弹窗可选择新路径
- 批量确认正常工作
- 侧边栏 pending badge 数字更新

- [ ] **Step 4: Commit**

```bash
git add static/index.html
git commit -m "feat: implement review view with confirm, reclassify, and batch operations"
```

---

## Task 9: 前端——文件夹视图与侧边栏文件夹树

**Files:**
- Modify: `static/index.html`

- [ ] **Step 1: 实现 view-folder 的 HTML 和 JS**

```html
<div id="view-folder" class="view-panel p-6 max-w-4xl hidden">
    <div class="flex items-center justify-between mb-5">
        <h2 class="text-lg font-bold text-gray-900" id="folder-title">📁 文件夹</h2>
        <span id="folder-count" class="text-sm text-gray-400"></span>
    </div>
    <div id="folder-doc-list" class="space-y-3">
        <div class="text-center py-8 text-gray-400 text-sm">选择左侧文件夹查看文献</div>
    </div>
</div>
```

JS 逻辑要点：
- 侧边栏文件夹树由 `fetchFolderTree()` 调用 `GET /folders/tree` 渲染
- 点击文件夹节点 → 切换到 folder 视图 + 调用 `GET /documents?status=archived` 过滤 folder_path
- 文献详情卡片：分类路径、置信度、理由、引用规则（可展开）
- "💬 对话" 按钮切换到对话视图

- [ ] **Step 2: 实现侧边栏文件夹树渲染**

`renderFolderTree(treeData)` 函数：
- 递归渲染树节点
- 文件夹图标 + 名称 + 文献数 badge
- 点击展开/折叠子节点
- 点击文件夹名 → 加载该文件夹下的文献

- [ ] **Step 3: 在浏览器中验证文件夹功能**

确认几篇文献归档后：
- 侧边栏文件夹树正确显示
- 文件夹计数正确
- 点击文件夹显示该文件夹下的文献

- [ ] **Step 4: Commit**

```bash
git add static/index.html
git commit -m "feat: implement folder view and sidebar folder tree"
```

---

## Task 10: 前端——对话视图与规则管理视图

**Files:**
- Modify: `static/index.html`

- [ ] **Step 1: 实现 view-chat**

```html
<div id="view-chat" class="view-panel hidden flex flex-col" style="height: calc(100vh - 52px);">
    <!-- 顶部文献列表 -->
    <div id="chat-doc-bar" class="bg-white border-b border-gray-200 px-5 py-3 flex items-center gap-4">
        <span class="text-sm font-medium text-gray-700">当前文献：</span>
        <div id="chat-doc-chips" class="flex flex-wrap gap-2"></div>
        <button onclick="document.getElementById('chat-doc-input2').click()" class="ml-auto px-3 py-1 text-xs text-primary-600 bg-primary-50 rounded-lg hover:bg-primary-100">+ 上传</button>
        <input type="file" id="chat-doc-input2" accept=".pdf" class="hidden" onchange="handleChatDocUpload(this)">
    </div>
    <!-- 消息区 -->
    <div id="chat-messages" class="flex-1 overflow-y-auto p-5 space-y-4">
        <div class="text-center py-8 text-gray-400 text-sm">上传文献后开始对话</div>
    </div>
    <!-- 输入区 -->
    <div class="bg-white border-t border-gray-200 p-4">
        <div class="flex gap-3">
            <textarea id="chat-input" rows="1" placeholder="输入问题... (Enter 发送, Shift+Enter 换行)" class="flex-1 resize-none border border-gray-300 rounded-lg px-4 py-2.5 text-sm focus:ring-2 focus:ring-primary-500 focus:border-primary-500 outline-none" onkeydown="handleChatKeydown(event)"></textarea>
            <button onclick="sendChatMessage()" class="px-4 py-2.5 bg-primary-600 text-white rounded-lg text-sm font-medium hover:bg-primary-700">发送</button>
        </div>
    </div>
</div>
```

- [ ] **Step 2: 实现 view-rules**

```html
<div id="view-rules" class="view-panel p-6 max-w-4xl hidden">
    <h2 class="text-lg font-bold text-gray-900 mb-5">⚙️ 规则管理</h2>
    <!-- 上传区 -->
    <div class="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden mb-5">
        <div class="px-5 py-4 border-b border-gray-100">
            <h3 class="text-sm font-semibold text-gray-900">上传规则文件</h3>
        </div>
        <div class="p-5">
            <div id="rules-drop-zone2" class="border-2 border-dashed border-gray-300 rounded-lg p-6 text-center cursor-pointer hover:border-primary-400 hover:bg-primary-50/30 transition-all" onclick="document.getElementById('rules-input2').click()">
                <div class="text-2xl mb-2">📄</div>
                <p class="text-sm text-gray-600">点击或拖拽上传规则文件</p>
                <p class="text-xs text-gray-400 mt-1">支持 .txt / .md 格式</p>
            </div>
            <input type="file" id="rules-input2" accept=".txt,.md" class="hidden" onchange="handleRulesUpload(this)">
            <div id="rules-upload-progress2" class="hidden mt-3"><div class="flex items-center gap-2 text-sm text-primary-600"><div class="spinner"></div><span>正在上传并构建索引...</span></div></div>
            <div id="rules-upload-result2" class="hidden mt-3 fade-in"></div>
        </div>
    </div>
    <!-- 规则状态 -->
    <div class="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden">
        <div class="px-5 py-4 border-b border-gray-100"><h3 class="text-sm font-semibold text-gray-900">规则状态</h3></div>
        <div class="p-5" id="rules-status-content2"><div class="text-center py-4 text-gray-400 text-sm">加载中...</div></div>
    </div>
</div>
```

- [ ] **Step 3: 在浏览器中验证对话和规则管理**

确认：
- 对话功能正常（SSE 流式输出）
- 文献详情的"💬 对话"按钮可跳转到对话视图
- 规则上传和状态显示正常

- [ ] **Step 4: Commit**

```bash
git add static/index.html
git commit -m "feat: implement chat and rules management views in new layout"
```

---

## Task 11: 前端——侧边栏状态同步与全局交互

**Files:**
- Modify: `static/index.html`

- [ ] **Step 1: 实现全局状态同步逻辑**

JS 函数要点：
- `switchView(viewId)` — 隐藏所有视图面板，显示目标面板，更新侧边栏 active 状态
- `fetchPendingCount()` — 定期或事件触发时获取 pending 数量，更新 badge
- `fetchFolderTree()` — 分类确认/归档后刷新侧边栏文件夹树
- `fetchRulesStatus()` — 更新 header 状态徽章 + 规则管理视图状态
- 文献详情"💬 对话"按钮 → `switchView('chat')` 并设置当前文献上下文

- [ ] **Step 2: 添加页面初始化逻辑**

```javascript
document.addEventListener('DOMContentLoaded', () => {
    fetchRulesStatus();
    fetchPendingCount();
    fetchFolderTree();
    setupClassifyDragDrop();
    setupRulesDragDrop();
});
```

- [ ] **Step 3: 端到端验证完整流程**

1. 上传规则文件 → 规则状态更新
2. 上传多篇 PDF → 文件队列 → 开始分类 → 结果显示
3. 切换到待审核 → 确认/修改分类 → 侧边栏文件夹树更新
4. 点击文件夹 → 查看已归档文献
5. 文献详情 → 点击对话按钮 → 跳转对话视图
6. 规则管理 → 上传规则 → 状态刷新

- [ ] **Step 4: Commit**

```bash
git add static/index.html
git commit -m "feat: add global state sync and end-to-end interaction flow"
```

---

## Task 12: 整合测试与最终验证

**Files:**
- Modify: `tests/test_api.py`

- [ ] **Step 1: 运行全部后端测试**

Run: `cd E:/E6006619/Classify && python -m pytest tests/ -v --tb=short`
Expected: 全部 PASS

- [ ] **Step 2: 端到端手动验证**

启动服务器，在浏览器中完成完整流程：
1. 规则上传
2. 单篇分类
3. 多篇批量分类
4. 待审核确认归档
5. 修改分类路径
6. 批量确认
7. 文件夹浏览
8. 文献对话
9. 页面刷新后数据持久化验证

- [ ] **Step 3: 修复发现的问题并 Commit**

```bash
git add -A
git commit -m "fix: address integration issues from end-to-end testing"
```

- [ ] **Step 4: Final commit**

```bash
git add -A
git commit -m "feat: complete literature management UI with sidebar, review workflow, and folder tree"
```
