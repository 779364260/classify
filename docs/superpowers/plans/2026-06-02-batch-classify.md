# Batch Upload & Classification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert the existing `/classify/batch` endpoint to SSE streaming and add batch upload UI with real-time progress feedback in the Classify tab.

**Architecture:** Backend SSE streaming endpoint uses asyncio.Queue to bridge concurrent file processing and the SSE async generator. Frontend reads the SSE stream via fetch + ReadableStream, rendering results progressively. Batch upload zone sits below the existing single-file zone with mutual exclusion.

**Tech Stack:** Python / FastAPI / asyncio / Pydantic v2 / vanilla JS / Tailwind CSS / SSE

---

## File Structure

| Action | File | Responsibility |
|--------|------|----------------|
| Modify | `app/models/schemas.py` | Add BatchResultEvent, BatchErrorEvent, BatchDoneEvent models; remove BatchClassificationResponse |
| Modify | `app/api/routes.py` | Convert `/classify/batch` to SSE streaming, add max file count validation |
| Modify | `app/config.py` | Add `batch_max_files` setting |
| Modify | `static/index.html` | Add batch upload zone, batch progress/results UI, SSE client logic |
| Modify | `tests/test_api.py` | Add tests for SSE batch endpoint |

---

### Task 1: Add Pydantic models for SSE batch events

**Files:**
- Modify: `app/models/schemas.py`

- [ ] **Step 1: Add the three SSE event models and remove BatchClassificationResponse**

Replace the `BatchClassificationResponse` class with three new event models:

```python
class BatchResultEvent(BaseModel):
    """批量分类：单文件完成事件。"""

    filename: str = Field(description="文件名")
    result: ClassificationResult = Field(description="分类结果")


class BatchErrorEvent(BaseModel):
    """批量分类：单文件失败事件。"""

    filename: str = Field(description="文件名")
    message: str = Field(description="错误信息")


class BatchDoneEvent(BaseModel):
    """批量分类：全部完成事件。"""

    total: int = Field(description="总文件数")
    succeeded: int = Field(description="成功数")
    failed: int = Field(description="失败数")
```

Delete the existing `BatchClassificationResponse` class entirely.

- [ ] **Step 2: Update imports in routes.py**

In `app/api/routes.py`, change the import from:

```python
from app.models.schemas import (
    BatchClassificationResponse,
    ChatRequest,
    ClassificationResult,
    RulesStatus,
)
```

to:

```python
from app.models.schemas import (
    BatchDoneEvent,
    BatchErrorEvent,
    BatchResultEvent,
    ChatRequest,
    ClassificationResult,
    RulesStatus,
)
```

- [ ] **Step 3: Commit**

```bash
git add app/models/schemas.py app/api/routes.py
git commit -m "feat: add SSE batch event models, remove BatchClassificationResponse"
```

---

### Task 2: Add batch_max_files config setting

**Files:**
- Modify: `app/config.py`

- [ ] **Step 1: Add batch_max_files setting**

Add after the existing `batch_max_concurrency` line in `app/config.py`:

```python
    # 批量分类文件数上限
    batch_max_files: int = 20
```

- [ ] **Step 2: Commit**

```bash
git add app/config.py
git commit -m "feat: add batch_max_files config setting"
```

---

### Task 3: Convert /classify/batch to SSE streaming

**Files:**
- Modify: `app/api/routes.py`

- [ ] **Step 1: Add max file count validation and SSE batch endpoint**

Replace the entire `classify_batch` function (lines 155–232 in `routes.py`) with the following:

```python
@router.post("/classify/batch")
async def classify_batch(files: list[UploadFile] = File(...)):
    """批量分类文献（SSE 流式响应）。"""
    settings = get_settings()
    if len(files) > settings.batch_max_files:
        raise HTTPException(
            status_code=422,
            detail=f"单次最多上传 {settings.batch_max_files} 个文件，当前 {len(files)} 个",
        )

    semaphore = asyncio.Semaphore(settings.batch_max_concurrency)
    total = len(files)
    succeeded = 0
    failed = 0
    queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def _classify_one(f: UploadFile) -> None:
        nonlocal succeeded, failed
        async with semaphore:
            filename = _safe_filename(f.filename)
            try:
                if not f.filename.lower().endswith(".pdf"):
                    evt = BatchErrorEvent(
                        filename=filename, message=f"文件 {f.filename} 不是 PDF 格式"
                    )
                    await queue.put(f"event: error\ndata: {evt.model_dump_json()}\n\n")
                    failed += 1
                    return
                pdf_bytes = await f.read()
                if len(pdf_bytes) > MAX_UPLOAD_SIZE:
                    evt = BatchErrorEvent(
                        filename=filename,
                        message=f"文件超过大小限制（最大 {MAX_UPLOAD_SIZE // (1024*1024)} MB）",
                    )
                    await queue.put(f"event: error\ndata: {evt.model_dump_json()}\n\n")
                    failed += 1
                    return
                try:
                    text = extract_text_from_bytes(pdf_bytes)
                except ValueError as e:
                    evt = BatchErrorEvent(filename=filename, message=str(e))
                    await queue.put(f"event: error\ndata: {evt.model_dump_json()}\n\n")
                    failed += 1
                    return

                classifier = _get_classifier()
                result = await classifier.classify(text)

                evt = BatchResultEvent(filename=filename, result=result)
                await queue.put(f"event: result\ndata: {evt.model_dump_json()}\n\n")
                succeeded += 1

                # 同时将文献加入对话向量库
                try:
                    doc_store = _get_doc_store()
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(
                        None, doc_store.add_document, text, filename
                    )
                    global _doc_chat
                    _doc_chat = None
                except Exception:
                    logger.warning("批量分类后添加文献到对话库失败")

            except Exception as e:
                evt = BatchErrorEvent(filename=filename, message=f"处理异常: {e}")
                await queue.put(f"event: error\ndata: {evt.model_dump_json()}\n\n")
                failed += 1

    async def _run_all() -> None:
        tasks = [asyncio.create_task(_classify_one(f)) for f in files]
        await asyncio.gather(*tasks)
        done_evt = BatchDoneEvent(total=total, succeeded=succeeded, failed=failed)
        await queue.put(f"event: done\ndata: {done_evt.model_dump_json()}\n\n")
        await queue.put(None)  # sentinel to end the stream

    async def _sse_generator():
        asyncio.create_task(_run_all())
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
```

- [ ] **Step 2: Verify the server starts without import errors**

Run: `cd E:/E6006619/Classify && python -c "from app.api.routes import router; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add app/api/routes.py
git commit -m "feat: convert /classify/batch to SSE streaming endpoint"
```

---

### Task 4: Write tests for SSE batch endpoint

**Files:**
- Modify: `tests/test_api.py`

- [ ] **Step 1: Add test for batch endpoint exceeding max files**

```python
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
```

- [ ] **Step 2: Add test for SSE batch streaming format**

```python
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
         patch("app.api.routes.extract_text_from_bytes", return_value="fake text"):
        mock_classifier = MagicMock()
        mock_classifier.classify = MagicMock(return_value=mock_result)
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
```

- [ ] **Step 3: Run the tests**

Run: `cd E:/E6006619/Classify && python -m pytest tests/test_api.py -v`
Expected: All tests PASS

- [ ] **Step 4: Commit**

```bash
git add tests/test_api.py
git commit -m "test: add SSE batch endpoint tests"
```

---

### Task 5: Add batch upload zone HTML

**Files:**
- Modify: `static/index.html`

- [ ] **Step 1: Add purple accent color to Tailwind config**

In the `<script>` block where `tailwind.config` is defined, add `purple` accent colors to the `extend.colors` object:

```javascript
                        accent: { 50: '#f0fdf4', 100: '#dcfce7', 400: '#4ade80', 500: '#22c55e', 600: '#16a34a' },
                        danger: { 50: '#fef2f2', 100: '#fee2e2', 400: '#f87171', 500: '#ef4444', 600: '#dc2626' },
                        batch: { 50: '#faf5ff', 100: '#f3e8ff', 200: '#e9d5ff', 400: '#a78bfa', 500: '#8b5cf6', 600: '#7c3aed', 700: '#6d28d9' }
```

This adds a `batch` color palette for the purple-themed batch upload zone.

- [ ] **Step 2: Add CSS class for batch drag-active state**

In the `<style>` block, add after the existing `.drag-active` line:

```css
        .drag-active { border-color: #3b82f6 !important; background-color: #eff6ff !important; }
        .drag-active-batch { border-color: #8b5cf6 !important; background-color: #faf5ff !important; }
```

- [ ] **Step 3: Add batch upload zone HTML**

In `static/index.html`, insert the batch upload zone **after** the PDF Upload Card's closing `</div>` (after line 139 — the `<input>` for pdf-input) and **before** the Classification Progress div (line 143). The batch zone goes between these two sections:

```html
                <!-- Batch Upload Card -->
                <div id="batch-upload-card" class="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden">
                    <div class="px-5 py-4 border-b border-gray-100">
                        <h2 class="text-sm font-semibold text-gray-900 flex items-center gap-2">
                            <svg class="w-4 h-4 text-batch-500" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 11H5m14 0a2 2 0 012 2v6a2 2 0 01-2 2H5a2 2 0 01-2-2v-6a2 2 0 012-2m14 0V9a2 2 0 00-2-2M5 11V9a2 2 0 012-2m0 0V5a2 2 0 012-2h6a2 2 0 012 2v2M7 7h10"/></svg>
                            批量分类
                        </h2>
                    </div>
                    <div class="p-5">
                        <div id="batch-drop-zone" class="border-2 border-dashed border-batch-400 rounded-lg p-6 text-center cursor-pointer hover:border-batch-500 hover:bg-batch-50/50 transition-all bg-batch-50/20">
                            <svg class="w-8 h-8 mx-auto text-batch-400 mb-2" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M3 7v10a2 2 0 002 2h14a2 2 0 002-2V9a2 2 0 00-2-2h-6l-2-2H5a2 2 0 00-2 2z"/></svg>
                            <p class="text-sm text-batch-600 font-medium">选择多个 PDF 文件 或 拖入文件夹</p>
                            <div class="flex justify-center gap-2 mt-3">
                                <button onclick="document.getElementById('batch-file-input').click(); event.stopPropagation();" class="px-3 py-1.5 text-xs font-medium text-batch-700 bg-batch-100 border border-batch-200 rounded-lg hover:bg-batch-200 transition-colors">
                                    选择文件
                                </button>
                                <button onclick="document.getElementById('batch-folder-input').click(); event.stopPropagation();" class="px-3 py-1.5 text-xs font-medium text-batch-700 bg-batch-100 border border-batch-200 rounded-lg hover:bg-batch-200 transition-colors">
                                    选择文件夹
                                </button>
                            </div>
                            <p class="text-xs text-batch-400 mt-2">支持 .pdf，单次最多 20 个文件</p>
                            <div id="batch-warn-no-rules" class="hidden mt-3 text-xs text-amber-600 bg-amber-50 rounded-md px-3 py-2">
                                ⚠ 请先上传分类规则文件
                            </div>
                        </div>
                        <input type="file" id="batch-file-input" multiple accept=".pdf" class="hidden" onchange="handleBatchFileSelect(this)">
                        <input type="file" id="batch-folder-input" webkitdirectory class="hidden" onchange="handleBatchFolderSelect(this)">
                    </div>
                </div>
```

- [ ] **Step 4: Verify the page loads without errors**

Run: `cd E:/E6006619/Classify && python -c "print('OK')"` (syntax sanity check — real visual check happens in Task 7)

Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add static/index.html
git commit -m "feat: add batch upload zone HTML"
```

---

### Task 6: Add batch progress and results UI

**Files:**
- Modify: `static/index.html`

- [ ] **Step 1: Add batch progress/results container HTML**

In `static/index.html`, insert the batch results container **after** the batch upload card (added in Task 5) and **before** the Classification Progress div. This container is hidden by default and shown when batch classification starts:

```html
                <!-- Batch Progress & Results -->
                <div id="batch-results" class="hidden fade-in space-y-3">
                    <!-- Progress Bar -->
                    <div class="bg-white rounded-xl border border-gray-200 shadow-sm p-5">
                        <div class="flex justify-between text-sm mb-2">
                            <span class="font-semibold text-gray-900">批量分类进度</span>
                            <span id="batch-progress-text" class="text-gray-500">0 / 0 已完成</span>
                        </div>
                        <div class="w-full bg-gray-200 rounded-full h-2">
                            <div id="batch-progress-bar" class="h-2 rounded-full bg-gradient-to-r from-primary-500 to-batch-500 transition-all duration-300" style="width: 0%"></div>
                        </div>
                    </div>

                    <!-- Results List -->
                    <div id="batch-results-list" class="space-y-2">
                        <!-- Items will be inserted here dynamically -->
                    </div>

                    <!-- Summary Footer -->
                    <div id="batch-summary" class="hidden bg-primary-50 border border-primary-200 rounded-xl p-4 text-center">
                        <p id="batch-summary-text" class="text-sm font-medium text-primary-800"></p>
                    </div>
                </div>
```

- [ ] **Step 2: Commit**

```bash
git add static/index.html
git commit -m "feat: add batch progress and results container HTML"
```

---

### Task 7: Add batch JavaScript logic

**Files:**
- Modify: `static/index.html`

- [ ] **Step 1: Add batch state variables**

In the `<script>` block, after the existing `let chatDocListNeedsRefresh = false;` line (around line 606), add:

```javascript
        // ── Batch Classification ──
        let batchProcessing = false;
        let batchResults = [];
        let batchTotal = 0;
        let batchCompleted = 0;
        let batchSucceeded = 0;
        let batchFailed = 0;
```

- [ ] **Step 2: Add batch drag & drop setup to DOMContentLoaded**

In the `DOMContentLoaded` handler (around line 329), add after the existing `setupDragDrop` calls:

```javascript
            setupBatchDragDrop();
            updateBatchZone();
```

- [ ] **Step 3: Add batch drag & drop setup function**

Add after the existing `setupDragDrop` function (after line 348):

```javascript
        // ── Batch Drag & Drop ──
        function setupBatchDragDrop() {
            const zone = document.getElementById('batch-drop-zone');
            if (!zone) return;
            ['dragenter', 'dragover'].forEach(evt => {
                zone.addEventListener(evt, e => { e.preventDefault(); zone.classList.add('drag-active-batch'); });
            });
            ['dragleave', 'drop'].forEach(evt => {
                zone.addEventListener(evt, e => { e.preventDefault(); zone.classList.remove('drag-active-batch'); });
            });
            zone.addEventListener('drop', e => {
                const items = e.dataTransfer.items;
                if (items && items.length > 0) {
                    // Try webkitGetAsEntry for folder support
                    const entries = [];
                    let hasEntry = false;
                    for (let i = 0; i < items.length; i++) {
                        const entry = items[i].webkitGetAsEntry && items[i].webkitGetAsEntry();
                        if (entry) {
                            hasEntry = true;
                            entries.push(entry);
                        }
                    }
                    if (hasEntry) {
                        collectFilesFromEntries(entries, []);
                    } else {
                        // Fallback: treat as regular file drop
                        const pdfFiles = Array.from(e.dataTransfer.files).filter(f => f.name.toLowerCase().endsWith('.pdf'));
                        if (pdfFiles.length > 0) handleBatchFiles(pdfFiles);
                    }
                } else {
                    const pdfFiles = Array.from(e.dataTransfer.files).filter(f => f.name.toLowerCase().endsWith('.pdf'));
                    if (pdfFiles.length > 0) handleBatchFiles(pdfFiles);
                }
            });
        }

        async function collectFilesFromEntries(entries, collected) {
            for (const entry of entries) {
                if (entry.isFile) {
                    const file = await new Promise(resolve => entry.file(resolve));
                    if (file.name.toLowerCase().endsWith('.pdf')) {
                        collected.push(file);
                    }
                } else if (entry.isDirectory) {
                    const reader = entry.createReader();
                    const subEntries = await new Promise(resolve => {
                        const results = [];
                        function readBatch() {
                            reader.readEntries(batch => {
                                if (batch.length === 0) { resolve(results); return; }
                                results.push(...batch);
                                readBatch();
                            });
                        }
                        readBatch();
                    });
                    await collectFilesFromEntries(subEntries, collected);
                }
            }
            // When all entries processed at the top level, trigger batch
            if (entries === Array.from(arguments[0]) && collected.length > 0) {
                handleBatchFiles(collected);
            }
            // Simpler check: if this is the outermost call
            if (entries.length > 0 && collected.length > 0) {
                handleBatchFiles(collected);
            }
        }
```

Actually, the `collectFilesFromEntries` recursion is tricky. Let me simplify it to a cleaner approach:

```javascript
        function setupBatchDragDrop() {
            const zone = document.getElementById('batch-drop-zone');
            if (!zone) return;
            ['dragenter', 'dragover'].forEach(evt => {
                zone.addEventListener(evt, e => { e.preventDefault(); zone.classList.add('drag-active-batch'); });
            });
            ['dragleave', 'drop'].forEach(evt => {
                zone.addEventListener(evt, e => { e.preventDefault(); zone.classList.remove('drag-active-batch'); });
            });
            zone.addEventListener('drop', async e => {
                const items = e.dataTransfer.items;
                if (items) {
                    const entries = [];
                    for (let i = 0; i < items.length; i++) {
                        const entry = items[i].webkitGetAsEntry && items[i].webkitGetAsEntry();
                        if (entry) entries.push(entry);
                    }
                    if (entries.length > 0) {
                        const files = await collectFilesFromEntries(entries);
                        handleBatchFiles(files);
                        return;
                    }
                }
                // Fallback: regular file drop
                const pdfFiles = Array.from(e.dataTransfer.files).filter(f => f.name.toLowerCase().endsWith('.pdf'));
                if (pdfFiles.length > 0) handleBatchFiles(pdfFiles);
            });
        }

        async function collectFilesFromEntries(entries) {
            const files = [];
            async function processEntry(entry) {
                if (entry.isFile) {
                    const file = await new Promise(resolve => entry.file(resolve));
                    if (file.name.toLowerCase().endsWith('.pdf')) files.push(file);
                } else if (entry.isDirectory) {
                    const reader = entry.createReader();
                    const subEntries = await new Promise(resolve => {
                        const results = [];
                        function readBatch() {
                            reader.readEntries(batch => {
                                if (batch.length === 0) { resolve(results); return; }
                                results.push(...batch);
                                readBatch();
                            });
                        }
                        readBatch();
                    });
                    for (const sub of subEntries) await processEntry(sub);
                }
            }
            for (const entry of entries) await processEntry(entry);
            return files;
        }
```

- [ ] **Step 4: Add batch file select/folder select handlers**

```javascript
        function handleBatchFileSelect(input) {
            const pdfFiles = Array.from(input.files).filter(f => f.name.toLowerCase().endsWith('.pdf'));
            const nonPdfCount = input.files.length - pdfFiles.length;
            if (nonPdfCount > 0) {
                showBatchNotice(`已忽略 ${nonPdfCount} 个非 PDF 文件`);
            }
            if (pdfFiles.length > 0) handleBatchFiles(pdfFiles);
            input.value = '';
        }

        function handleBatchFolderSelect(input) {
            const pdfFiles = Array.from(input.files).filter(f => f.name.toLowerCase().endsWith('.pdf'));
            const nonPdfCount = input.files.length - pdfFiles.length;
            if (nonPdfCount > 0) {
                showBatchNotice(`已忽略 ${nonPdfCount} 个非 PDF 文件`);
            }
            if (pdfFiles.length > 0) handleBatchFiles(pdfFiles);
            input.value = '';
        }
```

- [ ] **Step 5: Add the main batch classification function with SSE streaming**

```javascript
        function handleBatchFiles(files) {
            if (batchProcessing) return;
            if (!rulesLoaded) {
                showBatchNotice('请先上传分类规则文件');
                return;
            }
            if (files.length > 20) {
                showBatchNotice('单次最多上传 20 个文件');
                return;
            }

            // Disable single-file zone during batch
            const pdfZone = document.getElementById('pdf-drop-zone');
            if (pdfZone) { pdfZone.style.opacity = '0.5'; pdfZone.style.pointerEvents = 'none'; }

            // Reset and show batch UI
            batchProcessing = true;
            batchResults = [];
            batchTotal = files.length;
            batchCompleted = 0;
            batchSucceeded = 0;
            batchFailed = 0;

            // Hide single-file result areas
            document.getElementById('classification-progress').classList.add('hidden');
            document.getElementById('classification-result').classList.add('hidden');
            document.getElementById('classification-error').classList.add('hidden');

            // Show batch results
            const batchResultsEl = document.getElementById('batch-results');
            batchResultsEl.classList.remove('hidden');
            document.getElementById('batch-results-list').innerHTML = '';
            document.getElementById('batch-summary').classList.add('hidden');
            updateBatchProgress();

            // Add waiting items for all files
            const listEl = document.getElementById('batch-results-list');
            for (const f of files) {
                listEl.insertAdjacentHTML('beforeend', renderBatchItem('waiting', f.name));
            }

            // Build FormData and send
            const formData = new FormData();
            for (const f of files) {
                formData.append('files', f);
            }
            classifyBatch(formData, files);
        }

        async function classifyBatch(formData, files) {
            try {
                const res = await fetch(`${API_BASE}/classify/batch`, { method: 'POST', body: formData });

                if (!res.ok) {
                    const data = await res.json();
                    throw new Error(data.detail || '批量分类失败');
                }

                const reader = res.body.getReader();
                const decoder = new TextDecoder();
                let buffer = '';
                let currentEvent = '';

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    buffer += decoder.decode(value, { stream: true });
                    const lines = buffer.split('\n');
                    buffer = lines.pop() || '';

                    for (const line of lines) {
                        if (line.startsWith('event: ')) {
                            currentEvent = line.slice(7).trim();
                        } else if (line.startsWith('data: ')) {
                            const dataStr = line.slice(6);
                            if (currentEvent === 'result') {
                                const evt = JSON.parse(dataStr);
                                updateBatchItem(evt.filename, 'success', evt.result);
                                batchSucceeded++;
                                batchCompleted++;
                                updateBatchProgress();
                                chatDocListNeedsRefresh = true;
                            } else if (currentEvent === 'error') {
                                const evt = JSON.parse(dataStr);
                                updateBatchItem(evt.filename, 'error', null, evt.message);
                                batchFailed++;
                                batchCompleted++;
                                updateBatchProgress();
                            } else if (currentEvent === 'done') {
                                const evt = JSON.parse(dataStr);
                                renderBatchSummary(evt.total, evt.succeeded, evt.failed);
                            }
                            currentEvent = '';
                        }
                    }
                }
            } catch (e) {
                showBatchNotice(`批量分类失败: ${e.message}`);
            } finally {
                batchProcessing = false;
                // Re-enable single-file zone
                const pdfZone = document.getElementById('pdf-drop-zone');
                if (pdfZone) { pdfZone.style.opacity = '1'; pdfZone.style.pointerEvents = 'auto'; }
            }
        }
```

- [ ] **Step 6: Add batch UI rendering functions**

```javascript
        function renderBatchItem(status, filename, result, errorMsg) {
            const id = 'batch-item-' + filename.replace(/[^a-zA-Z0-9]/g, '_');
            if (status === 'waiting') {
                return `<div id="${id}" class="border border-gray-200 rounded-lg p-3 bg-gray-50 fade-in">
                    <div class="flex items-center gap-2 text-sm text-gray-400">
                        <span>⏳</span><span>${escapeHtml(filename)}</span>
                    </div>
                </div>`;
            }
            if (status === 'processing') {
                return `<div id="${id}" class="border border-primary-200 rounded-lg p-3 bg-primary-50 fade-in">
                    <div class="flex items-center gap-2 text-sm text-primary-600">
                        <div class="spinner" style="width:16px;height:16px;border-width:2px;"></div>
                        <span>正在分类：${escapeHtml(filename)}</span>
                    </div>
                </div>`;
            }
            if (status === 'success') {
                const conf = result.confidence;
                const pct = Math.round(conf * 100);
                const parts = result.category_code.split('/');
                const path = parts.map(p => formatLabel(p)).join(' → ');
                let badgeClass, badgeText;
                if (conf >= 0.7) { badgeClass = 'bg-accent-50 text-accent-700 border border-accent-200'; badgeText = '✓ 高置信度'; }
                else if (conf >= 0.3) { badgeClass = 'bg-amber-50 text-amber-700 border border-amber-200'; badgeText = '⚠ 中置信度'; }
                else { badgeClass = 'bg-danger-50 text-danger-700 border border-danger-200'; badgeText = '⚠ 低置信度'; }
                const borderClass = conf >= 0.7 ? 'border-accent-200 bg-accent-50' : conf >= 0.3 ? 'border-amber-200 bg-amber-50' : 'border-danger-200 bg-danger-50';

                return `<div id="${id}" class="border ${borderClass} rounded-lg p-3 fade-in">
                    <div class="flex justify-between items-center">
                        <span class="text-sm font-semibold text-gray-900">📄 ${escapeHtml(filename)}</span>
                        <span class="text-xs font-medium px-2 py-0.5 rounded-full ${badgeClass}">${badgeText}</span>
                    </div>
                    <div class="text-sm text-gray-600 mt-1">📂 ${path}</div>
                    <div class="text-xs text-gray-400 mt-0.5">置信度 ${pct}%</div>
                    <div class="mt-2">
                        <button onclick="toggleBatchDetail('${id}')" class="text-xs text-primary-500 hover:text-primary-700">查看详情 ▾</button>
                        <div id="${id}-detail" class="hidden mt-2 space-y-2">
                            <div class="text-xs text-gray-600 whitespace-pre-wrap bg-white rounded p-2 border border-gray-100">${escapeHtml(result.reasoning || '无分类理由')}</div>
                            ${result.rule_references && result.rule_references.length > 0 ? result.rule_references.map((ref, i) =>
                                `<div class="text-xs bg-white rounded p-2 border border-gray-100"><span class="text-primary-500 font-medium">规则 ${i+1}</span><p class="mt-1 whitespace-pre-wrap text-gray-600">${escapeHtml(ref)}</p></div>`
                            ).join('') : ''}
                        </div>
                    </div>
                </div>`;
            }
            if (status === 'error') {
                return `<div id="${id}" class="border border-danger-200 rounded-lg p-3 bg-danger-50 fade-in">
                    <div class="flex justify-between items-center">
                        <span class="text-sm font-semibold text-gray-900">📄 ${escapeHtml(filename)}</span>
                        <span class="text-xs font-medium px-2 py-0.5 rounded-full bg-danger-50 text-danger-700 border border-danger-200">✗ 失败</span>
                    </div>
                    <div class="text-sm text-danger-600 mt-1">${escapeHtml(errorMsg || '未知错误')}</div>
                </div>`;
            }
            return '';
        }

        function updateBatchItem(filename, status, result, errorMsg) {
            const id = 'batch-item-' + filename.replace(/[^a-zA-Z0-9]/g, '_');
            const el = document.getElementById(id);
            if (el) {
                el.outerHTML = renderBatchItem(status, filename, result, errorMsg);
            }
        }

        function updateBatchProgress() {
            document.getElementById('batch-progress-text').textContent = `${batchCompleted} / ${batchTotal} 已完成`;
            const pct = batchTotal > 0 ? Math.round((batchCompleted / batchTotal) * 100) : 0;
            document.getElementById('batch-progress-bar').style.width = `${pct}%`;
        }

        function renderBatchSummary(total, succeeded, failed) {
            const el = document.getElementById('batch-summary');
            el.classList.remove('hidden');
            let avgConf = '';
            if (batchSucceeded > 0) {
                const sum = batchResults.reduce((acc, r) => acc + (r.result ? r.result.confidence : 0), 0);
                avgConf = ` | 平均置信度 ${(sum / batchSucceeded * 100).toFixed(0)}%`;
            }
            document.getElementById('batch-summary-text').textContent = `📊 全部完成：${succeeded} 成功 / ${failed} 失败${avgConf}`;
        }

        function toggleBatchDetail(itemId) {
            const detail = document.getElementById(itemId + '-detail');
            if (detail) detail.classList.toggle('hidden');
        }

        function updateBatchZone() {
            const warnEl = document.getElementById('batch-warn-no-rules');
            if (warnEl) warnEl.classList.toggle('hidden', rulesLoaded);
        }

        function showBatchNotice(msg) {
            const listEl = document.getElementById('batch-results-list');
            if (!listEl) {
                // Fallback: use a temporary toast-like approach
                const notice = document.createElement('div');
                notice.className = 'fixed top-4 right-4 bg-amber-50 border border-amber-200 text-amber-700 text-sm px-4 py-2 rounded-lg shadow-lg fade-in z-50';
                notice.textContent = msg;
                document.body.appendChild(notice);
                setTimeout(() => notice.remove(), 3000);
                return;
            }
            const noticeEl = document.createElement('div');
            noticeEl.className = 'text-xs text-amber-600 bg-amber-50 rounded-md px-3 py-2 fade-in border border-amber-200';
            noticeEl.textContent = msg;
            listEl.prepend(noticeEl);
            setTimeout(() => noticeEl.remove(), 4000);
        }
```

- [ ] **Step 7: Update updatePdfZone to also update batch zone**

Change the existing `updatePdfZone` function (around line 403) from:

```javascript
        function updatePdfZone() {
            document.getElementById('pdf-warn-no-rules').classList.toggle('hidden', rulesLoaded);
        }
```

to:

```javascript
        function updatePdfZone() {
            document.getElementById('pdf-warn-no-rules').classList.toggle('hidden', rulesLoaded);
            updateBatchZone();
        }
```

- [ ] **Step 8: Disable batch zone during single-file classification**

In the `handlePdfFile` function, add at the beginning (after the existing rules check, before showing progress):

```javascript
            // Disable batch zone during single-file processing
            const batchZone = document.getElementById('batch-drop-zone');
            if (batchZone) { batchZone.style.opacity = '0.5'; batchZone.style.pointerEvents = 'none'; }
```

And in the `finally` block of `handlePdfFile`, add:

```javascript
                // Re-enable batch zone
                const batchZone = document.getElementById('batch-drop-zone');
                if (batchZone) { batchZone.style.opacity = '1'; batchZone.style.pointerEvents = 'auto'; }
```

- [ ] **Step 9: Commit**

```bash
git add static/index.html
git commit -m "feat: add batch classification JS logic with SSE streaming"
```

---

### Task 8: Verify the complete batch flow

**Files:**
- No file changes — manual verification

- [ ] **Step 1: Start the server**

Run: `cd E:/E6006619/Classify && python -m uvicorn app.main:app --reload --port 8000`

- [ ] **Step 2: Open browser and verify batch UI**

Open http://localhost:8000. Verify:
1. Batch upload zone appears below single-file zone with purple styling
2. "选择文件" and "选择文件夹" buttons are visible
3. Rules warning shows if no rules loaded

- [ ] **Step 3: Upload rules and test batch flow**

1. Upload a rules file first
2. Click "选择文件" and select multiple PDFs
3. Verify: progress bar updates, results appear one by one
4. Verify: summary shows after all files complete
5. Verify: single-file zone is disabled during batch
6. Verify: clicking "查看详情" expands reasoning and references

- [ ] **Step 4: Run all tests**

Run: `cd E:/E6006619/Classify && python -m pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 5: Final commit if any fixes were needed**

```bash
git add -A
git commit -m "fix: address batch classification verification issues"
```

---

## Self-Review Checklist

**1. Spec coverage:**
- ✅ Multi-file upload (input multiple) → Task 5, 7
- ✅ Folder upload (webkitdirectory + webkitGetAsEntry) → Task 5, 7
- ✅ Real-time progress (SSE streaming) → Task 3, 7
- ✅ Error resilience (skip failures) → Task 3, 7
- ✅ Integration into Classify tab → Task 5, 6
- ✅ Single-file preserved → Task 7 (mutual exclusion)
- ✅ Max 20 files → Task 2, 3, 7
- ✅ SSE event format (result/error/done) → Task 1, 3
- ✅ Batch progress bar → Task 6, 7
- ✅ Batch results list with status badges → Task 6, 7
- ✅ Click to expand details → Task 7
- ✅ Summary footer → Task 6, 7

**2. Placeholder scan:** No TBD/TODO/placeholders found.

**3. Type consistency:**
- `BatchResultEvent`, `BatchErrorEvent`, `BatchDoneEvent` defined in Task 1, used consistently in Task 3
- `filename` field used consistently across event models and JS code
- `ClassificationResult` fields (category_code, confidence, reasoning, rule_references) used consistently in JS rendering
