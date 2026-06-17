# tests/test_document_store.py
import json
import os

import pytest

from app.store.document_store import DocumentStore
from app.models.schemas import DocumentRecord, LabelItem


@pytest.fixture
def store(tmp_path):
    """创建临时目录的 DocumentStore。"""
    return DocumentStore(data_dir=str(tmp_path))


def _make_record(doc_id="abc123", filename="test.pdf", category_code="半导体/工艺",
                  category_name="工艺", confidence=0.85, labels=None):
    from datetime import datetime, timezone
    return DocumentRecord(
        doc_id=doc_id,
        filename=filename,
        category_code=category_code,
        category_name=category_name,
        confidence=confidence,
        classified_at=datetime.now(timezone.utc).isoformat(),
        labels=labels or [],
    )


def test_init_creates_directory(tmp_path):
    data_dir = os.path.join(str(tmp_path), "subdir")
    store = DocumentStore(data_dir=data_dir)
    assert os.path.isdir(data_dir)


def test_add_and_get_document(store):
    rec = _make_record()
    store.add(rec)
    got = store.get(rec.doc_id)
    assert got is not None
    assert got.filename == "test.pdf"
    assert got.status == "pending"


def test_add_persists_to_disk(store):
    rec = _make_record()
    store.add(rec)
    filepath = os.path.join(store.data_dir, "documents.json")
    assert os.path.exists(filepath)
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert rec.doc_id in data


def test_load_from_disk(store):
    rec = _make_record()
    store.add(rec)
    store2 = DocumentStore(data_dir=store.data_dir)
    store2.load()
    got = store2.get(rec.doc_id)
    assert got is not None
    assert got.filename == "test.pdf"


def test_confirm_document(store):
    rec = _make_record()
    store.add(rec)
    store.confirm(rec.doc_id)
    got = store.get(rec.doc_id)
    assert got.status == "archived"
    assert got.folder_path == rec.category_code
    assert got.archived_at is not None


def test_reclassify_document(store):
    rec = _make_record(labels=[
        LabelItem(
            category_code="半导体/工艺",
            category_name="工艺",
            confidence=0.85,
            reasoning="主要内容",
            rule_references=["规则1"],
            low_confidence=False,
        ),
    ])
    store.add(rec)
    store.reclassify(rec.doc_id, new_category_code="半导体/器件",
                      new_category_name="器件")
    got = store.get(rec.doc_id)
    assert got.status == "archived"
    assert got.folder_path == "半导体/器件"
    assert got.category_code == "半导体/器件"
    assert got.labels[0].category_code == "半导体/器件"


def test_list_pending(store):
    store.add(_make_record(doc_id="1", confidence=0.9))
    store.add(_make_record(doc_id="2", confidence=0.4))
    store.confirm("1")
    pending = store.list_pending()
    assert len(pending) == 1
    assert pending[0].doc_id == "2"


def test_list_archived(store):
    store.add(_make_record(doc_id="1"))
    store.add(_make_record(doc_id="2"))
    store.confirm("1")
    archived = store.list_archived()
    assert len(archived) == 1
    assert archived[0].doc_id == "1"


def test_batch_confirm(store):
    store.add(_make_record(doc_id="1"))
    store.add(_make_record(doc_id="2"))
    store.batch_confirm(["1", "2"])
    assert len(store.list_pending()) == 0
    assert len(store.list_archived()) == 2


def test_folder_tree(store):
    store.add(_make_record(doc_id="1", category_code="半导体/工艺"))
    store.add(_make_record(doc_id="2", category_code="半导体/器件"))
    store.add(_make_record(doc_id="3", category_code="材料/衬底"))
    store.confirm("1")
    store.confirm("2")
    store.confirm("3")
    tree = store.get_folder_tree()
    top_names = [node.name for node in tree]
    assert "半导体" in top_names
    assert "材料" in top_names
    semi = [n for n in tree if n.name == "半导体"][0]
    child_names = [c.name for c in semi.children]
    assert "工艺" in child_names
    assert "器件" in child_names


def test_folder_tree_counts(store):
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


def test_folder_tree_multi_label(store):
    """多标签文献应在文件夹树中出现在多个路径下。"""
    store.add(_make_record(
        doc_id="multi1",
        category_code="半导体/工艺",
        labels=[
            LabelItem(
                category_code="半导体/工艺",
                category_name="工艺",
                confidence=0.9,
                reasoning="主要方向",
                rule_references=["规则1"],
                low_confidence=False,
            ),
            LabelItem(
                category_code="半导体/器件",
                category_name="器件",
                confidence=0.6,
                reasoning="次要方向",
                rule_references=["规则2"],
                low_confidence=False,
            ),
        ],
    ))
    store.confirm("multi1")
    tree = store.get_folder_tree()
    semi = [n for n in tree if n.name == "半导体"][0]
    # 文献应同时在工艺和器件路径下
    gongyi = [c for c in semi.children if c.name == "工艺"][0]
    qijian = [c for c in semi.children if c.name == "器件"][0]
    assert gongyi.count >= 1
    assert qijian.count >= 1


def test_list_by_folder_multi_label(store):
    """多标签文献应出现在对应的所有文件夹列表中。"""
    store.add(_make_record(
        doc_id="multi2",
        category_code="Wafer_House/Geometry",
        labels=[
            LabelItem(
                category_code="Wafer_House/Geometry",
                category_name="几何",
                confidence=0.9,
                reasoning="主要方向",
                rule_references=["规则1"],
                low_confidence=False,
            ),
            LabelItem(
                category_code="Wafer_House/Surface_Defect",
                category_name="表面缺陷",
                confidence=0.6,
                reasoning="次要方向",
                rule_references=["规则2"],
                low_confidence=False,
            ),
        ],
    ))
    store.confirm("multi2")
    # 文献应出现在两个文件夹的列表中
    geometry_docs = store.list_by_folder("Wafer_House/Geometry")
    defect_docs = store.list_by_folder("Wafer_House/Surface_Defect")
    assert any(d.doc_id == "multi2" for d in geometry_docs)
    assert any(d.doc_id == "multi2" for d in defect_docs)


def test_move_document(store):
    store.add(_make_record(doc_id="1", category_code="半导体/工艺"))
    store.confirm("1")
    store.move("1", "半导体/器件")
    got = store.get("1")
    assert got.folder_path == "半导体/器件"


def test_move_pending_raises(store):
    store.add(_make_record(doc_id="1"))
    with pytest.raises(ValueError, match="仅已归档文献可移动"):
        store.move("1", "半导体/器件")


def test_delete_document(store):
    rec = _make_record(doc_id="del1")
    store.add(rec)
    assert store.get("del1") is not None
    result = store.delete("del1")
    assert result is True
    assert store.get("del1") is None


def test_delete_nonexistent(store):
    result = store.delete("nonexistent")
    assert result is False


def test_delete_persists_to_disk(store):
    rec = _make_record(doc_id="del2")
    store.add(rec)
    store.delete("del2")
    filepath = os.path.join(store.data_dir, "documents.json")
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert "del2" not in data


def test_delete_removes_from_list(store):
    store.add(_make_record(doc_id="1"))
    store.add(_make_record(doc_id="2"))
    store.delete("1")
    pending = store.list_pending()
    assert len(pending) == 1
    assert pending[0].doc_id == "2"


def test_delete_archived_updates_folder_tree(store):
    store.add(_make_record(doc_id="1", category_code="半导体/工艺"))
    store.confirm("1")
    tree = store.get_folder_tree()
    assert tree[0].count == 1
    store.delete("1")
    tree = store.get_folder_tree()
    assert len(tree) == 0


def test_batch_delete(store):
    store.add(_make_record(doc_id="1"))
    store.add(_make_record(doc_id="2"))
    store.add(_make_record(doc_id="3"))
    result = store.batch_delete(["1", "2", "3"])
    assert result["deleted"] == 3
    assert result["not_found"] == 0
    assert len(store.list_all()) == 0


def test_batch_delete_partial(store):
    store.add(_make_record(doc_id="1"))
    result = store.batch_delete(["1", "nonexistent"])
    assert result["deleted"] == 1
    assert result["not_found"] == 1


def test_batch_delete_empty(store):
    result = store.batch_delete([])
    assert result["deleted"] == 0
    assert result["not_found"] == 0
