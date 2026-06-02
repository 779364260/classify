# Batch Upload & Classification Design

## Overview

Add batch upload and classification functionality to the existing Classify application. Users can select multiple PDF files or drag a folder to upload, and the system classifies them concurrently with real-time progress feedback.

**Approach:** SSE-based streaming batch endpoint (方案 A). The existing `/classify/batch` endpoint is converted to SSE, streaming each result as it completes. Frontend receives results in real-time and updates the UI progressively.

## Requirements

1. **Multi-file upload**: Users can select multiple PDF files via file picker (input multiple)
2. **Folder upload**: Users can drag a folder into the upload zone, auto-filtering `.pdf` files (`webkitdirectory` — Chrome/Edge; folder drag-drop via `webkitGetAsEntry()` for broader support)
3. **Real-time progress**: Each file's classification result appears as soon as it completes
4. **Error resilience**: Individual file failures are skipped; the batch continues
5. **Integration**: Batch upload UI integrates into the existing "分类" (Classify) tab
6. **Single-file preserved**: The existing single-file upload flow remains unchanged

## Backend: SSE Batch Endpoint

### Endpoint

`POST /classify/batch` — converted from JSON response to SSE streaming.

**Request:** Same as current — `multipart/form-data` with `files[]` field containing multiple PDF files.

**Response:** `text/event-stream`

### SSE Event Format

**Result event** (per completed file):
```
event: result
data: {"filename":"doc1.pdf","result":{"category_code":"Wafer_House/Geometry/Bow_Warp","category_name":"Bow Warp","confidence":0.92,"reasoning":"...","rule_references":["..."],"low_confidence":false}}
```

**Error event** (per failed file):
```
event: error
data: {"filename":"doc2.pdf","message":"PDF 解析失败：文件损坏"}
```

**Done event** (after all files processed):
```
event: done
data: {"total":5,"succeeded":4,"failed":1}
```

### Implementation Details

- `StreamingResponse` with `text/event-stream` content type
- Each file processed via `_classify_one()` (existing helper), wrapped in the semaphore
- Uses `asyncio.Queue` as a bridge: a background task processes files and puts result/error events into the queue; the async generator reads from the queue and yields SSE events. This avoids blocking the SSE stream while waiting for LLM calls.
- Auto-add to chat document store preserved (same as single-file behavior)
- File validation: `.pdf` extension check, 50 MB size limit per file
- Max files per request: 20 (enforced server-side with 422 error if exceeded)
- Concurrency: `asyncio.Semaphore(batch_max_concurrency)` (default 5, same as current)

### Code Changes (routes.py)

1. Change `classify_batch()` return type from `BatchClassificationResponse` to `StreamingResponse`
2. Create an async generator `_batch_sse_generator()` that:
   - Enqueues result/error events as files complete
   - Yields SSE formatted strings
   - Sends `done` event at the end
3. Remove the old `BatchClassificationResponse` return path (note: this is a breaking API change for any existing consumers of the JSON batch endpoint)
4. Add max file count validation (return 422 if > 20)

### Pydantic Model Changes (schemas.py)

- Add `BatchResultEvent` model: `{filename: str, result: ClassificationResult}`
- Add `BatchErrorEvent` model: `{filename: str, message: str}`
- Add `BatchDoneEvent` model: `{total: int, succeeded: int, failed: int}`
- `BatchClassificationResponse` can be removed (no longer returned by API)

## Frontend: UI Changes

### Upload Zone Layout

The existing "分类" tab right panel gains a second upload zone below the single-file zone:

1. **Single-file zone** (existing, blue dashed border): unchanged behavior
2. **Batch upload zone** (new, purple dashed border, `#8b5cf6`): supports multi-file select and folder drag

The two zones are **mutually exclusive** — when one zone is actively processing (uploading/classifying), the other zone becomes disabled (opacity reduced, pointer-events none) until the operation completes or is cleared.

### Batch Upload Zone HTML

```html
<div id="batch-drop-zone" class="border-2 border-dashed border-purple-400 ...">
  <input type="file" id="batch-file-input" multiple accept=".pdf" class="hidden">
  <input type="file" id="batch-folder-input" webkitdirectory class="hidden">
  <div class="text-purple-600 font-semibold">📁 批量上传</div>
  <p>选择多个 PDF 文件 或 拖入文件夹</p>
  <div class="flex gap-2">
    <button id="batch-select-files">选择文件</button>
    <button id="batch-select-folder">选择文件夹</button>
  </div>
  <p class="text-xs text-purple-400">支持 .pdf，单次最多 20 个文件</p>
</div>
```

### Batch Progress & Results Area

When batch classification is in progress, the results area transforms from single-result display to a batch results list:

**Progress bar:**
```html
<div class="flex justify-between text-sm mb-1">
  <span class="font-semibold">批量分类进度</span>
  <span class="text-gray-500">3 / 5 已完成</span>
</div>
<div class="bg-gray-200 rounded-full h-2">
  <div class="bg-gradient-to-r from-blue-500 to-purple-500 h-2 rounded-full" style="width: 60%"></div>
</div>
```

**Result list items:**

| Status | Border Color | Background | Badge |
|--------|-------------|-----------|-------|
| Completed (high confidence ≥ 0.7) | green | `#f0fdf4` | ✓ 高置信度 |
| Completed (medium 0.3-0.7) | amber | `#fffbeb` | ⚠ 中置信度 |
| Completed (low < 0.3) | red | `#fef2f2` | ⚠ 低置信度 |
| Failed | red | `#fef2f2` | ✗ 失败 |
| Processing | blue | `#eff6ff` | spinner |
| Waiting | gray | `#f9fafb` | ⏳ |

Each completed item shows: filename, category path, confidence score. Clicking expands to show reasoning and rule references (same as single-file result detail).

**Summary footer** (shown after `done` event):
```
📊 全部完成：4 成功 / 1 失败 | 平均置信度 0.74
```

### JavaScript Functions

1. `handleBatchFiles(fileList)` — Filter PDFs from file list, validate count ≤ 20, build FormData, call `classifyBatch()`
2. `classifyBatch(formData)` — POST to `/classify/batch`, read SSE stream, update UI per event
3. `renderBatchProgress(completed, total)` — Update progress bar
4. `renderBatchResult(filename, result)` — Add completed item to results list
5. `renderBatchError(filename, message)` — Add failed item to results list
6. `renderBatchSummary(total, succeeded, failed)` — Show summary footer
7. `toggleBatchResultDetail(filename)` — Expand/collapse result details

### SSE Client Logic

```javascript
async function classifyBatch(formData) {
  const response = await fetch('/classify/batch', { method: 'POST', body: formData });
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    // Parse SSE events from buffer...
    // On 'result' event → renderBatchResult()
    // On 'error' event → renderBatchError()
    // On 'done' event → renderBatchSummary()
  }
}
```

### Drag & Drop

The batch drop zone handles:
- **File drop**: `e.dataTransfer.files` — filter to `.pdf` only
- **Folder drop**: `e.dataTransfer.items` with `webkitGetAsEntry()` — recursively collect `.pdf` files from directories
- Non-PDF files are filtered out with a count notice: "已忽略 N 个非 PDF 文件"

## Error Handling

| Scenario | Behavior |
|----------|----------|
| Single file PDF parse fails | SSE `error` event, continue other files |
| Single file LLM call fails | SSE `error` event, continue other files |
| Single file exceeds 50 MB | SSE `error` event (file too large), skip |
| SSE connection lost | Frontend shows "连接中断" notice, preserves received results |
| User uploads non-PDF files | Frontend filters them out, shows "已忽略 N 个非 PDF 文件" |
| No classification rules loaded | Frontend blocks batch upload, shows "请先上传分类规则" |
| Exceeds 20 files | Frontend blocks + shows "单次最多上传 20 个文件" |
| All files fail | Shows summary "0 成功 / N 失败" |

## Constraints

- **Max files per batch**: 20 (both frontend and server-side enforcement)
- **Max file size**: 50 MB per file (existing limit)
- **Concurrency**: 5 concurrent LLM calls (existing semaphore)
- **File types**: `.pdf` only
- **Prerequisite**: Classification rules must be loaded before batch upload

## Out of Scope

- Retry failed files (future enhancement)
- Export batch results to CSV/Excel
- Batch cancellation (user can close tab/refresh)
- Persisting batch results across page refreshes
