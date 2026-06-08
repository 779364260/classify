# tests/test_api.py
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock, AsyncMock

from app.main import app
import app.api.routes as routes_module
from app.models.schemas import ClassificationResult
from app.store.document_store import DocumentStore
from app.models.schemas import DocumentRecord


@pytest.fixture(autouse=True)
def _reset_globals():
    """每个测试前后重置路由模块的全局状态。"""
    routes_module._vectorstore = None
    routes_module._classifier = None
    routes_module._embeddings_instance = None
    routes_module._doc_store = None
    routes_module._doc_chat = None
    routes_module._doc_store_persist = None
    yield
    routes_module._vectorstore = None
    routes_module._classifier = None
    routes_module._embeddings_instance = None
    routes_module._doc_store = None
    routes_module._doc_chat = None
    routes_module._doc_store_persist = None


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
    # Mock create_embeddings 和 FAISS.load_local 避免加载磁盘索引
    mock_vs = MagicMock()
    mock_vs.is_loaded = False
    mock_vs.chunk_count = 0
    mock_vs.document_count = 0
    mock_vs.last_updated = None

    with patch("app.api.routes.create_embeddings") as mock_emb, \
         patch("app.api.routes.RuleVectorStore", return_value=mock_vs):
        routes_module._vectorstore = None
        response = client.get("/rules/status")
        assert response.status_code == 200
        data = response.json()
        assert data["loaded"] is False


def test_classify_without_rules(client):
    """未上传规则时分类应返回 400。"""
    mock_vs = MagicMock()
    mock_vs.is_loaded = False

    with patch("app.api.routes.create_embeddings"), \
         patch("app.api.routes.RuleVectorStore", return_value=mock_vs), \
         patch("app.api.routes.extract_text_from_bytes", return_value="fake text"):
        routes_module._vectorstore = None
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


def test_batch_exceeds_max_files(client):
    """批量上传超过最大文件数应返回 422。"""
    # Create 21 fake files (exceeds default batch_max_files=20)
    files = [
        ("files", (f"doc{i}.pdf", b"fake pdf content", "application/pdf"))
        for i in range(21)
    ]
    with patch("app.api.routes.create_embeddings"), \
         patch("app.api.routes.RuleVectorStore"):
        routes_module._vectorstore = None
        response = client.post("/classify/batch", files=files)
        assert response.status_code == 422
        assert "最多上传" in response.json()["detail"]


def test_batch_sse_streaming(client):
    """批量分类应返回 SSE 流式响应。"""
    mock_result = ClassificationResult(
        category_code="Wafer_House/Geometry/Bow_Warp",
        category_name="Bow Warp",
        confidence=0.9,
        reasoning="Test reasoning",
        rule_references=["Rule 1"],
        low_confidence=False,
    )
    mock_vs = MagicMock()
    mock_vs.is_loaded = True

    with patch("app.api.routes.create_embeddings"), \
         patch("app.api.routes.RuleVectorStore", return_value=mock_vs), \
         patch("app.api.routes._get_classifier") as mock_get_cls, \
         patch("app.api.routes.extract_text_from_bytes", return_value="fake text"), \
         patch("app.api.routes._get_doc_store"), \
         patch("starlette.datastructures.UploadFile.read", return_value=b"fake pdf content"):
        mock_classifier = MagicMock()
        mock_classifier.classify = AsyncMock(return_value=mock_result)
        mock_get_cls.return_value = mock_classifier

        routes_module._vectorstore = None
        response = client.post(
            "/classify/batch",
            files=[
                ("files", ("test1.pdf", b"fake pdf content", "application/pdf")),
                ("files", ("test2.pdf", b"fake pdf content", "application/pdf")),
            ],
        )
        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")

        # Parse SSE events from response text
        text = response.text
        assert "event: result" in text
        assert "event: done" in text
        assert "test1.pdf" in text
        assert "test2.pdf" in text


def test_batch_concurrent_classification(client):
    """批量分类应并发处理多个文件。"""
    import asyncio

    mock_result = ClassificationResult(
        category_code="Wafer_House/Geometry/Bow_Warp",
        category_name="Bow Warp",
        confidence=0.9,
        reasoning="Test reasoning",
        rule_references=["Rule 1"],
        low_confidence=False,
    )

    async def slow_classify(text):
        await asyncio.sleep(0.3)
        return mock_result

    mock_vs = MagicMock()
    mock_vs.is_loaded = True

    with patch("app.api.routes.create_embeddings"), \
         patch("app.api.routes.RuleVectorStore", return_value=mock_vs), \
         patch("app.api.routes._get_classifier") as mock_get_cls, \
         patch("app.api.routes.extract_text_from_bytes", return_value="fake text"), \
         patch("app.api.routes._get_doc_store"), \
         patch("starlette.datastructures.UploadFile.read", return_value=b"fake pdf content"):
        mock_classifier = MagicMock()
        mock_classifier.classify = slow_classify
        mock_get_cls.return_value = mock_classifier

        routes_module._vectorstore = None
        routes_module._embeddings_instance = None
        routes_module._doc_store = None
        routes_module._doc_chat = None

        response = client.post(
            "/classify/batch",
            files=[
                ("files", ("test1.pdf", b"fake pdf content", "application/pdf")),
                ("files", ("test2.pdf", b"fake pdf content", "application/pdf")),
                ("files", ("test3.pdf", b"fake pdf content", "application/pdf")),
            ],
        )
        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")

        # Parse SSE events
        text = response.text
        assert "event: result" in text
        assert "event: done" in text
        assert "test1.pdf" in text
        assert "test2.pdf" in text
        assert "test3.pdf" in text
        # Verify all 3 succeeded
        assert text.count("event: result") == 3


def test_list_documents_empty(client, tmp_path):
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    res = client.get("/documents")
    assert res.status_code == 200
    assert res.json()["documents"] == []


def test_list_documents_with_pending(client, tmp_path):
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    rec = DocumentRecord(
        doc_id="test1", filename="test.pdf", category_code="半导体/工艺",
        category_name="工艺", confidence=0.85, classified_at="2026-01-01T00:00:00Z",
    )
    r._doc_store_persist.add(rec)
    res = client.get("/documents?status=pending")
    assert res.status_code == 200
    docs = res.json()["documents"]
    assert len(docs) == 1
    assert docs[0]["status"] == "pending"


def test_confirm_document(client, tmp_path):
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    rec = DocumentRecord(
        doc_id="test2", filename="test.pdf", category_code="半导体/工艺",
        category_name="工艺", confidence=0.85, classified_at="2026-01-01T00:00:00Z",
    )
    r._doc_store_persist.add(rec)
    res = client.post("/documents/test2/confirm")
    assert res.status_code == 200
    got = r._doc_store_persist.get("test2")
    assert got.status == "archived"


def test_reclassify_document(client, tmp_path):
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    rec = DocumentRecord(
        doc_id="test3", filename="test.pdf", category_code="半导体/工艺",
        category_name="工艺", confidence=0.85, classified_at="2026-01-01T00:00:00Z",
    )
    r._doc_store_persist.add(rec)
    res = client.post("/documents/test3/reclassify", json={
        "new_category_code": "半导体/器件",
        "new_category_name": "器件"
    })
    assert res.status_code == 200
    got = r._doc_store_persist.get("test3")
    assert got.folder_path == "半导体/器件"


def test_batch_confirm(client, tmp_path):
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    for i in range(3):
        rec = DocumentRecord(
            doc_id=f"b{i}", filename=f"test{i}.pdf", category_code="半导体/工艺",
            category_name="工艺", confidence=0.8, classified_at="2026-01-01T00:00:00Z",
        )
        r._doc_store_persist.add(rec)
    res = client.post("/documents/batch-confirm", json=["b0", "b1", "b2"])
    assert res.status_code == 200
    assert len(r._doc_store_persist.list_pending()) == 0


def test_folder_tree(client, tmp_path):
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    rec = DocumentRecord(
        doc_id="f1", filename="test.pdf", category_code="半导体/工艺",
        category_name="工艺", confidence=0.85, classified_at="2026-01-01T00:00:00Z",
    )
    r._doc_store_persist.add(rec)
    r._doc_store_persist.confirm("f1")
    res = client.get("/folders/tree")
    assert res.status_code == 200
    tree = res.json()["tree"]
    assert len(tree) > 0


def test_delete_document(client, tmp_path):
    import app.api.routes as r
    import os
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    rec = DocumentRecord(
        doc_id="del1", filename="test.pdf", category_code="半导体/工艺",
        category_name="工艺", confidence=0.85, classified_at="2026-01-01T00:00:00Z",
    )
    r._doc_store_persist.add(rec)
    # Create a fake PDF file
    files_dir = os.path.join(str(tmp_path), "files")
    os.makedirs(files_dir, exist_ok=True)
    with open(os.path.join(files_dir, "del1.pdf"), "wb") as f:
        f.write(b"fake pdf")
    with patch("app.api.routes.get_settings") as mock_settings:
        mock_settings.return_value.documents_files_path = files_dir
        res = client.delete("/documents/del1")
    assert res.status_code == 200
    assert res.json()["success"] is True
    assert r._doc_store_persist.get("del1") is None
    assert not os.path.exists(os.path.join(files_dir, "del1.pdf"))


def test_delete_document_not_found(client, tmp_path):
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    res = client.delete("/documents/nonexistent")
    assert res.status_code == 404


def test_batch_delete_documents(client, tmp_path):
    import app.api.routes as r
    import os
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    files_dir = os.path.join(str(tmp_path), "files")
    os.makedirs(files_dir, exist_ok=True)
    for i in range(3):
        rec = DocumentRecord(
            doc_id=f"bd{i}", filename=f"test{i}.pdf", category_code="半导体/工艺",
            category_name="工艺", confidence=0.8, classified_at="2026-01-01T00:00:00Z",
        )
        r._doc_store_persist.add(rec)
        with open(os.path.join(files_dir, f"bd{i}.pdf"), "wb") as f:
            f.write(b"fake pdf")
    with patch("app.api.routes.get_settings") as mock_settings:
        mock_settings.return_value.documents_files_path = files_dir
        res = client.post("/documents/batch-delete", json={"doc_ids": ["bd0", "bd1", "bd2"]})
    assert res.status_code == 200
    data = res.json()
    assert data["deleted"] == 3
    assert len(r._doc_store_persist.list_all()) == 0
    assert not os.path.exists(os.path.join(files_dir, "bd0.pdf"))
    assert not os.path.exists(os.path.join(files_dir, "bd1.pdf"))


def test_batch_delete_partial(client, tmp_path):
    import app.api.routes as r
    import os
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    files_dir = os.path.join(str(tmp_path), "files")
    os.makedirs(files_dir, exist_ok=True)
    rec = DocumentRecord(
        doc_id="bdx", filename="test.pdf", category_code="半导体/工艺",
        category_name="工艺", confidence=0.8, classified_at="2026-01-01T00:00:00Z",
    )
    r._doc_store_persist.add(rec)
    with open(os.path.join(files_dir, "bdx.pdf"), "wb") as f:
        f.write(b"fake pdf")
    with patch("app.api.routes.get_settings") as mock_settings:
        mock_settings.return_value.documents_files_path = files_dir
        res = client.post("/documents/batch-delete", json={"doc_ids": ["bdx", "missing"]})
    assert res.status_code == 200
    data = res.json()
    assert data["deleted"] == 1
    assert data["not_found"] == 1
    assert len(data["details"]) == 2
    assert any(d["doc_id"] == "bdx" and d["success"] is True for d in data["details"])
    assert any(d["doc_id"] == "missing" and d["success"] is False for d in data["details"])
    assert not os.path.exists(os.path.join(files_dir, "bdx.pdf"))
