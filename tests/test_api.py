# tests/test_api.py
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock

from app.main import app
import app.api.routes as routes_module


@pytest.fixture(autouse=True)
def _reset_globals():
    """每个测试前后重置路由模块的全局状态。"""
    routes_module._vectorstore = None
    routes_module._classifier = None
    yield
    routes_module._vectorstore = None
    routes_module._classifier = None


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
