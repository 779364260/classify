# 文档删除功能 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add hard-delete functionality for documents in both pending and archived states, with single and batch delete, confirmation dialog on the frontend, and PDF file cleanup on disk.

**Architecture:** Add `delete()` and `batch_delete()` methods to DocumentStore, add `DELETE /documents/{doc_id}` and `POST /documents/batch-delete` API endpoints, add delete buttons and confirmation modal to the frontend review and folder views.

**Tech Stack:** Python/FastAPI (backend), TailwindCSS/HTML (frontend), pytest (tests)

---

## File Structure

| Action | File | Responsibility |
|--------|------|----------------|
| Modify | `app/models/schemas.py` | Add `BatchDeleteRequest` model |
| Modify | `app/store/document_store.py` | Add `delete()` and `batch_delete()` methods |
| Modify | `app/api/routes.py` | Add DELETE and batch-delete endpoints |
| Modify | `tests/test_document_store.py` | Add tests for delete/batch_delete |
| Modify | `tests/test_api.py` | Add API tests for delete endpoints |
| Modify | `static/index.html` | Add delete buttons, batch-delete button, confirmation modal, JS functions |

---

### Task 1: Add `delete()` and `batch_delete()` to DocumentStore

**Files:**
- Modify: `app/store/document_store.py:34-35` (after `add()` method)
- Test: `tests/test_document_store.py`

- [ ] **Step 1: Write the failing tests**

Add these tests to `tests/test_document_store.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_document_store.py -v -k "delete or batch_delete"`
Expected: FAIL with `AttributeError: 'DocumentStore' object has no attribute 'delete'`

- [ ] **Step 3: Write minimal implementation**

Add these two methods to `DocumentStore` in `app/store/document_store.py`, after the `add()` method (after line 34):

```python
    def delete(self, doc_id: str) -> bool:
        """删除文献记录，返回是否成功。"""
        if doc_id not in self._records:
            return False
        del self._records[doc_id]
        self._save()
        return True

    def batch_delete(self, doc_ids: list[str]) -> dict:
        """批量删除文献记录，返回 {deleted: int, not_found: int}。"""
        deleted = 0
        not_found = 0
        for doc_id in doc_ids:
            if self.delete(doc_id):
                deleted += 1
            else:
                not_found += 1
        return {"deleted": deleted, "not_found": not_found}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_document_store.py -v -k "delete or batch_delete"`
Expected: All 8 tests PASS

- [ ] **Step 5: Commit**

```bash
git add app/store/document_store.py tests/test_document_store.py
git commit -m "feat: add delete and batch_delete methods to DocumentStore"
```

---

### Task 2: Add `BatchDeleteRequest` model and API endpoints

**Files:**
- Modify: `app/models/schemas.py:106` (after DocumentRecord)
- Modify: `app/api/routes.py:620` (after move_document endpoint)
- Test: `tests/test_api.py`

- [ ] **Step 1: Write the failing API tests**

Add these tests to `tests/test_api.py`:

```python
def test_delete_document(client, tmp_path):
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    rec = DocumentRecord(
        doc_id="del1", filename="test.pdf", category_code="半导体/工艺",
        category_name="工艺", confidence=0.85, classified_at="2026-01-01T00:00:00Z",
    )
    r._doc_store_persist.add(rec)
    # Create a fake PDF file
    import os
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


def test_delete_document_not_found(client, tmp_path):
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    res = client.delete("/documents/nonexistent")
    assert res.status_code == 404


def test_batch_delete_documents(client, tmp_path):
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    for i in range(3):
        rec = DocumentRecord(
            doc_id=f"bd{i}", filename=f"test{i}.pdf", category_code="半导体/工艺",
            category_name="工艺", confidence=0.8, classified_at="2026-01-01T00:00:00Z",
        )
        r._doc_store_persist.add(rec)
    res = client.post("/documents/batch-delete", json={"doc_ids": ["bd0", "bd1", "bd2"]})
    assert res.status_code == 200
    data = res.json()
    assert data["deleted"] == 3
    assert len(r._doc_store_persist.list_all()) == 0


def test_batch_delete_partial(client, tmp_path):
    import app.api.routes as r
    r._doc_store_persist = DocumentStore(data_dir=str(tmp_path))
    rec = DocumentRecord(
        doc_id="bdx", filename="test.pdf", category_code="半导体/工艺",
        category_name="工艺", confidence=0.8, classified_at="2026-01-01T00:00:00Z",
    )
    r._doc_store_persist.add(rec)
    res = client.post("/documents/batch-delete", json={"doc_ids": ["bdx", "missing"]})
    assert res.status_code == 200
    data = res.json()
    assert data["deleted"] == 1
    assert data["not_found"] == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_api.py -v -k "delete"`
Expected: FAIL with 404 or 405 on DELETE /documents/{doc_id}

- [ ] **Step 3: Add BatchDeleteRequest model**

Add to `app/models/schemas.py` after the `DocumentRecord` class (after line 104):

```python
class BatchDeleteRequest(BaseModel):
    """批量删除请求体。"""

    doc_ids: list[str] = Field(description="要删除的文献ID列表")
```

- [ ] **Step 4: Add API endpoints**

Add to `app/api/routes.py`:

First, update the import at line 21-29 to include `BatchDeleteRequest`:

```python
from app.models.schemas import (
    BatchDeleteRequest,
    BatchDoneEvent,
    BatchErrorEvent,
    BatchResultEvent,
    ChatRequest,
    ClassificationResult,
    DocumentRecord,
    RulesStatus,
)
```

Then add these two endpoints after the `move_document` endpoint (after line 620):

```python
@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """删除单篇文献（记录+PDF文件）。"""
    store = _get_doc_store_persist()
    rec = store.get(doc_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"文献 {doc_id} 不存在")
    filename = rec.filename
    # 删除磁盘 PDF 文件（失败不阻塞记录删除）
    try:
        settings = get_settings()
        filepath = os.path.join(settings.documents_files_path, f"{doc_id}.pdf")
        if os.path.exists(filepath):
            os.remove(filepath)
    except Exception:
        logger.warning(f"删除 PDF 文件失败: {doc_id}.pdf")
    # 删除记录
    store.delete(doc_id)
    return {"success": True, "doc_id": doc_id, "filename": filename}


@router.post("/documents/batch-delete")
async def batch_delete_documents(request: BatchDeleteRequest):
    """批量删除文献。"""
    store = _get_doc_store_persist()
    deleted = 0
    not_found = 0
    details = []
    for doc_id in request.doc_ids:
        rec = store.get(doc_id)
        if rec is None:
            not_found += 1
            details.append({"doc_id": doc_id, "success": False, "reason": "not_found"})
            continue
        # 删除 PDF 文件
        try:
            settings = get_settings()
            filepath = os.path.join(settings.documents_files_path, f"{doc_id}.pdf")
            if os.path.exists(filepath):
                os.remove(filepath)
        except Exception:
            logger.warning(f"删除 PDF 文件失败: {doc_id}.pdf")
        # 删除记录
        store.delete(doc_id)
        deleted += 1
        details.append({"doc_id": doc_id, "filename": rec.filename, "success": True})
    return {"deleted": deleted, "not_found": not_found, "details": details}
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_api.py -v -k "delete"`
Expected: All 4 new tests PASS

- [ ] **Step 6: Run full test suite**

Run: `python -m pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 7: Commit**

```bash
git add app/models/schemas.py app/api/routes.py tests/test_api.py
git commit -m "feat: add DELETE /documents/{doc_id} and POST /documents/batch-delete endpoints"
```

---

### Task 3: Add delete UI to the frontend

**Files:**
- Modify: `static/index.html`

- [ ] **Step 1: Add delete confirmation modal HTML**

Add this modal after the existing `reclassify-modal` div (after line 382):

```html
    <!-- Delete confirmation modal -->
    <div id="delete-modal" class="modal-overlay hidden">
        <div class="bg-white rounded-xl shadow-2xl w-full max-w-sm mx-4 overflow-hidden fade-in">
            <div class="px-5 py-4 border-b border-gray-100">
                <h3 class="text-sm font-semibold text-gray-900">确认删除</h3>
                <p id="delete-modal-msg" class="text-xs text-gray-500 mt-1"></p>
            </div>
            <div class="px-5 py-3 border-t border-gray-100 flex justify-end gap-2">
                <button onclick="closeDeleteModal()" class="px-4 py-2 text-sm text-gray-600 hover:text-gray-800 transition-colors">取消</button>
                <button onclick="confirmDelete()" class="px-4 py-2 text-sm font-medium text-white bg-danger-600 rounded-lg hover:bg-danger-700 transition-colors">确认删除</button>
            </div>
        </div>
    </div>
```

- [ ] **Step 2: Add delete-related JavaScript variables and functions**

Add these variables and functions in the JavaScript section, near the review-view functions (after the `submitReclassify` function around line 1093):

```javascript
    // Delete modal state
    let deleteTargetIds = [];
    let deleteIsBatch = false;
    let deleteViewSource = 'review'; // 'review' or 'folder'

    function deleteDocument(docId, filename, viewSource) {
        deleteTargetIds = [docId];
        deleteIsBatch = false;
        deleteViewSource = viewSource || 'review';
        document.getElementById('delete-modal-msg').textContent = `确定要删除「${filename}」吗？此操作不可恢复。`;
        document.getElementById('delete-modal').classList.remove('hidden');
    }

    function batchDeleteDocuments() {
        if (selectedDocIds.size === 0) return;
        deleteTargetIds = Array.from(selectedDocIds);
        deleteIsBatch = true;
        deleteViewSource = 'review';
        document.getElementById('delete-modal-msg').textContent = `确定要删除选中的 ${deleteTargetIds.length} 个文档吗？此操作不可恢复。`;
        document.getElementById('delete-modal').classList.remove('hidden');
    }

    function closeDeleteModal() {
        document.getElementById('delete-modal').classList.add('hidden');
        deleteTargetIds = [];
        deleteIsBatch = false;
    }

    async function confirmDelete() {
        if (deleteTargetIds.length === 0) return;
        try {
            if (deleteIsBatch || deleteTargetIds.length > 1) {
                const res = await fetch(`${API_BASE}/documents/batch-delete`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ doc_ids: deleteTargetIds }),
                });
                if (!res.ok) { const data = await res.json(); throw new Error(data.detail || '批量删除失败'); }
                const result = await res.json();
                showNotice(`已删除 ${result.deleted} 篇文献`);
            } else {
                const docId = deleteTargetIds[0];
                const res = await fetch(`${API_BASE}/documents/${docId}`, { method: 'DELETE' });
                if (!res.ok) { const data = await res.json(); throw new Error(data.detail || '删除失败'); }
                showNotice('已删除文献');
            }
            closeDeleteModal();
            // Remove cards from UI
            deleteTargetIds.forEach(id => {
                const card = document.getElementById('review-card-' + id) || document.getElementById('folder-card-' + id);
                if (card) { card.style.opacity = '0'; card.style.transform = 'translateX(20px)'; card.style.transition = 'all 0.3s'; setTimeout(() => card.remove(), 300); }
            });
            // Update review view state
            if (deleteViewSource === 'review') {
                pendingDocuments = pendingDocuments.filter(d => !deleteTargetIds.includes(d.doc_id));
                deleteTargetIds.forEach(id => selectedDocIds.delete(id));
                document.getElementById('review-select-all').checked = false;
                document.getElementById('review-count').textContent = pendingDocuments.length > 0 ? `(${pendingDocuments.length})` : '';
                if (pendingDocuments.length === 0) renderPendingDocuments();
                updateBatchConfirmButton();
                fetchPendingCount();
            }
            // Update folder view state
            if (deleteViewSource === 'folder') {
                allArchivedDocs = allArchivedDocs.filter(d => !deleteTargetIds.includes(d.doc_id));
                renderFolderDocs();
            }
            fetchFolderTree();
        } catch (e) {
            closeDeleteModal();
            showNotice('删除失败: ' + e.message);
        }
    }
```

- [ ] **Step 3: Add "删除" button to review card action buttons**

In the `renderPendingDocuments()` function, locate the action buttons div (around line 987-991). Add a delete button after the existing "对话" button:

Replace:
```html
                        <div class="mt-3 ml-7 flex items-center gap-2">
                            <button onclick="confirmDocument('${doc.doc_id}')" class="px-3 py-1.5 text-xs font-medium text-accent-700 bg-accent-50 border border-accent-200 rounded-lg hover:bg-accent-100 transition-colors">✓ 确认</button>
                            <button onclick="reclassifyDocument('${doc.doc_id}', '${escapeAttr(doc.filename)}')" class="px-3 py-1.5 text-xs font-medium text-primary-700 bg-primary-50 border border-primary-200 rounded-lg hover:bg-primary-100 transition-colors">✏️ 修改</button>
                            <button onclick="switchToChatWithDoc('${escapeAttr(doc.filename)}')" class="px-3 py-1.5 text-xs font-medium text-gray-600 bg-gray-50 border border-gray-200 rounded-lg hover:bg-gray-100 transition-colors">💬 对话</button>
                        </div>
```

With:
```html
                        <div class="mt-3 ml-7 flex items-center gap-2">
                            <button onclick="confirmDocument('${doc.doc_id}')" class="px-3 py-1.5 text-xs font-medium text-accent-700 bg-accent-50 border border-accent-200 rounded-lg hover:bg-accent-100 transition-colors">✓ 确认</button>
                            <button onclick="reclassifyDocument('${doc.doc_id}', '${escapeAttr(doc.filename)}')" class="px-3 py-1.5 text-xs font-medium text-primary-700 bg-primary-50 border border-primary-200 rounded-lg hover:bg-primary-100 transition-colors">✏️ 修改</button>
                            <button onclick="switchToChatWithDoc('${escapeAttr(doc.filename)}')" class="px-3 py-1.5 text-xs font-medium text-gray-600 bg-gray-50 border border-gray-200 rounded-lg hover:bg-gray-100 transition-colors">💬 对话</button>
                            <button onclick="deleteDocument('${doc.doc_id}', '${escapeAttr(doc.filename)}', 'review')" class="px-3 py-1.5 text-xs font-medium text-danger-700 bg-danger-50 border border-danger-200 rounded-lg hover:bg-danger-100 transition-colors">🗑️ 删除</button>
                        </div>
```

- [ ] **Step 4: Add "批量删除" button to review header**

In the review header (around line 226-228), add a batch delete button next to the batch confirm button. Replace:

```html
                            <button onclick="batchConfirm()" id="btn-batch-confirm" class="px-4 py-1.5 text-sm font-medium text-white bg-accent-600 rounded-lg hover:bg-accent-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors" disabled>
                                批量确认
                            </button>
```

With:

```html
                            <button onclick="batchConfirm()" id="btn-batch-confirm" class="px-4 py-1.5 text-sm font-medium text-white bg-accent-600 rounded-lg hover:bg-accent-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors" disabled>
                                批量确认
                            </button>
                            <button onclick="batchDeleteDocuments()" id="btn-batch-delete" class="px-4 py-1.5 text-sm font-medium text-white bg-danger-600 rounded-lg hover:bg-danger-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors" disabled>
                                批量删除
                            </button>
```

- [ ] **Step 5: Update `updateBatchConfirmButton` to also enable/disable batch-delete button**

In the `updateBatchConfirmButton()` function (around line 1106-1115), add batch-delete button logic. Replace the function:

```javascript
    function updateBatchConfirmButton() {
        selectedDocIds.clear();
        document.querySelectorAll('.review-checkbox:checked').forEach(cb => {
            selectedDocIds.add(cb.dataset.docId);
        });
        const count = selectedDocIds.size;
        const confirmBtn = document.getElementById('btn-batch-confirm');
        confirmBtn.disabled = count === 0;
        confirmBtn.textContent = count > 0 ? `批量确认 (${count})` : '批量确认';
        const deleteBtn = document.getElementById('btn-batch-delete');
        deleteBtn.disabled = count === 0;
        deleteBtn.textContent = count > 0 ? `批量删除 (${count})` : '批量删除';
    }
```

- [ ] **Step 6: Add delete button to folder view document cards**

In the `renderFolderDocs()` function, add `id="folder-card-${doc.doc_id}"` to the card div and a delete button. The card div (around line 1187) currently is:

```html
            <div class="bg-white rounded-xl border border-gray-200 shadow-sm p-4 fade-in">
```

Change it to:

```html
            <div class="bg-white rounded-xl border border-gray-200 shadow-sm p-4 fade-in" id="folder-card-${doc.doc_id}">
```

And add a delete button in the action area (after the "对话" button around line 1207):

```html
                        <button onclick="switchToChatWithDoc('${escapeAttr(doc.filename)}')" class="text-xs text-gray-500 hover:text-primary-600 ml-3">💬 对话</button>
                        <button onclick="deleteDocument('${doc.doc_id}', '${escapeAttr(doc.filename)}', 'folder')" class="text-xs text-danger-500 hover:text-danger-700 ml-3">🗑️ 删除</button>
```

- [ ] **Step 7: Manual verification**

Run the app with `python -m uvicorn app.main:app --reload` and verify:
1. Review view: each card has a red "🗑️ 删除" button → click → confirmation modal → confirm → card removed
2. Review view: select multiple → "批量删除" button enabled → click → confirmation modal → cards removed
3. Folder view: each card has "🗑️ 删除" link → click → confirmation modal → card removed
4. Cancel in modal → no deletion
5. Sidebar folder tree updates after delete

- [ ] **Step 8: Commit**

```bash
git add static/index.html
git commit -m "feat: add delete buttons and confirmation modal to frontend"
```
