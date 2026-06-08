# Per-Document Chat Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Change the chat feature from a global mixed-document conversation to per-document independent conversations, where clicking "对话" on a document card opens a chat scoped to that specific document, with preserved history.

**Architecture:** Use FAISS metadata filtering (the `doc_id` is already stored in each chunk's metadata) to scope retrieval to specific documents. Add `doc_ids` field to `ChatRequest` and propagate through the stack. Unify the doc_id between `DocumentStore` (persistent records) and `DocumentVectorStore` (chat chunks). Frontend stores per-document chat history in a dict keyed by doc_id.

**Tech Stack:** Python/FastAPI (backend), LangChain/FAISS (RAG), TailwindCSS/HTML (frontend)

---

## File Structure

| Action | File | Responsibility |
|--------|------|----------------|
| Modify | `app/models/schemas.py` | Add `doc_ids` to `ChatRequest`, `doc_id` to `ChatSource` |
| Modify | `app/rag/doc_vectorstore.py` | Add `doc_ids` filter to `retrieve()`, optional `doc_id` param to `add_document()` |
| Modify | `app/agent/doc_chat.py` | Add `doc_ids` param to `chat()` |
| Modify | `app/api/routes.py` | Pass `doc_ids` in `/chat`, add `/chat/documents/{doc_id}` endpoint, unify doc_ids in classify/batch |
| Modify | `static/index.html` | Per-doc chat history, scoped chat UI, `switchToChatWithDoc` with doc_id |

---

### Task 1: Backend — Unify doc_id and add metadata-filtered retrieval

**Files:**
- Modify: `app/rag/doc_vectorstore.py`
- Modify: `app/models/schemas.py`
- Modify: `app/agent/doc_chat.py`
- Test: `tests/test_doc_chat.py` (new) or add to existing test files

- [ ] **Step 1: Add `doc_id` to `ChatSource` and `doc_ids` to `ChatRequest`**

In `app/models/schemas.py`:

`ChatSource` — add `doc_id` field:
```python
class ChatSource(BaseModel):
    """检索到的文献片段来源。"""
    content: str = Field(description="原文片段")
    filename: str = Field(description="来源文献文件名")
    chunk_index: int = Field(description="片段序号")
    doc_id: str = Field(description="来源文献ID", default="")
```

`ChatRequest` — add `doc_ids` field:
```python
class ChatRequest(BaseModel):
    """对话请求。"""
    question: str = Field(description="用户提问")
    history: list[ChatMessage] = Field(description="对话历史", default_factory=list)
    doc_ids: list[str] = Field(description="限定检索的文献ID列表", default_factory=list)
```

- [ ] **Step 2: Modify `DocumentVectorStore` — add `doc_id` param to `add_document()` and `doc_ids` filter to `retrieve()`**

In `app/rag/doc_vectorstore.py`:

`add_document()` — accept optional `doc_id`:
```python
def add_document(self, text: str, filename: str, doc_id: str | None = None) -> str:
    settings = get_settings()
    if doc_id is None:
        doc_id = uuid.uuid4().hex[:12]
    # rest is the same, just use doc_id instead of generating new one
```

`retrieve()` — add `doc_ids` filter:
```python
def retrieve(self, query: str, top_k: int = 6, doc_ids: list[str] | None = None) -> list[ChatSource]:
    if self._vectorstore is None:
        return []

    if doc_ids:
        # Per-document retrieval: filter FAISS results by doc_id
        # Use fetch_k to over-fetch before filtering
        fetch_k = max(top_k * 4, 50)
        all_results = []
        for target_doc_id in doc_ids:
            results = self._vectorstore.similarity_search(
                query, k=top_k, filter={"doc_id": target_doc_id}, fetch_k=fetch_k
            )
            for doc in results:
                meta = doc.metadata
                all_results.append(
                    ChatSource(
                        content=doc.page_content,
                        filename=meta.get("filename", "未知"),
                        chunk_index=meta.get("chunk_index", 0),
                        doc_id=meta.get("doc_id", ""),
                    )
                )
        return all_results[:top_k]
    else:
        # Global retrieval (original behavior)
        results = self._vectorstore.similarity_search(query, k=top_k)
        sources = []
        for doc in results:
            meta = doc.metadata
            sources.append(
                ChatSource(
                    content=doc.page_content,
                    filename=meta.get("filename", "未知"),
                    chunk_index=meta.get("chunk_index", 0),
                    doc_id=meta.get("doc_id", ""),
                )
            )
        return sources
```

- [ ] **Step 3: Modify `DocumentChat.chat()` — add `doc_ids` param**

In `app/agent/doc_chat.py`:

```python
async def chat(
    self,
    question: str,
    history: list[ChatMessage],
    doc_ids: list[str] | None = None,
) -> AsyncGenerator[str, None]:
```

And pass `doc_ids` to `doc_store.retrieve()`:
```python
doc_sources = self._doc_store.retrieve(question, top_k=6, doc_ids=doc_ids)
```

- [ ] **Step 4: Modify `/chat` route to pass `doc_ids`**

In `app/api/routes.py`, find the `chat_with_documents` endpoint and update:

```python
@router.post("/chat")
async def chat_with_documents(request: ChatRequest):
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="问题不能为空")
    doc_chat = _get_doc_chat()

    async def event_stream():
        async for chunk in doc_chat.chat(request.question, request.history, doc_ids=request.doc_ids):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(...)
```

- [ ] **Step 5: Add `POST /chat/documents/{doc_id}` endpoint**

This endpoint adds a persistent DocumentRecord's PDF to the chat vectorstore using the SAME doc_id. Called when user clicks "对话" from a review/folder card.

```python
@router.post("/chat/documents/{doc_id}")
async def add_document_to_chat(doc_id: str):
    """将已归档/待审核文献加入对话上下文。"""
    store = _get_doc_store_persist()
    rec = store.get(doc_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"文献 {doc_id} 不存在")

    # Read PDF from disk and extract text
    settings = get_settings()
    filepath = os.path.join(settings.documents_files_path, f"{doc_id}.pdf")
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="原始PDF文件未找到")

    with open(filepath, "rb") as f:
        pdf_bytes = f.read()

    try:
        text = extract_text_from_bytes(pdf_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    # Add to chat vectorstore with unified doc_id
    doc_store = _get_doc_store()
    try:
        loop = asyncio.get_running_loop()
        existing_doc_id = await loop.run_in_executor(
            _doc_io_pool, doc_store.add_document, text, rec.filename, doc_id
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    # Reset chat engine to bind new documents
    global _doc_chat
    _doc_chat = None

    return {
        "doc_id": existing_doc_id,
        "filename": rec.filename,
        "chunk_count": doc_store.document_list[-1].chunk_count if doc_store.document_list else 0,
    }
```

- [ ] **Step 6: Unify doc_ids in classify/batch classify flows**

In `app/api/routes.py`, find the classify_document function. After the DocumentRecord is created with `doc_id`, modify the chat vectorstore add to use the SAME doc_id:

Current code (around line 182-192):
```python
doc_store = _get_doc_store()
loop = asyncio.get_running_loop()
await loop.run_in_executor(
    _doc_io_pool, doc_store.add_document, text, _safe_filename(file.filename)
)
```

Change to:
```python
doc_store = _get_doc_store()
loop = asyncio.get_running_loop()
await loop.run_in_executor(
    _doc_io_pool, doc_store.add_document, text, _safe_filename(file.filename), doc_id
)
```

Same change in `classify_batch._classify_one` (around line 316-325):
```python
await loop.run_in_executor(
    _doc_io_pool, doc_store.add_document, text, filename, _batch_doc_id
)
```

- [ ] **Step 7: Run tests**

Run: `python -m pytest tests/ -v`
Expected: All tests PASS

- [ ] **Step 8: Commit**

```bash
git add app/models/schemas.py app/rag/doc_vectorstore.py app/agent/doc_chat.py app/api/routes.py
git commit -m "feat: per-document chat with FAISS metadata filter and unified doc_id"
```

---

### Task 2: Frontend — Per-document chat UI and history

**Files:**
- Modify: `static/index.html`

- [ ] **Step 1: Add per-document chat state variables**

Add after the existing `chatMessages` / `chatDocList` declarations:

```javascript
let chatHistories = {};      // { doc_id: [{role, content}, ...] }
let activeChatDocId = null;  // currently chatting with this document
let activeChatFilename = '';
```

- [ ] **Step 2: Modify `switchToChatWithDoc(docId, filename)`**

Replace the current function (which just switches view):

```javascript
async function switchToChatWithDoc(docId, filename) {
    // Save current chat history if any
    if (activeChatDocId && chatMessages.length > 0) {
        chatHistories[activeChatDocId] = [...chatMessages];
    }
    activeChatDocId = docId;
    activeChatFilename = filename;

    // Ensure document is in chat vectorstore
    try {
        await fetch(`${API_BASE}/chat/documents/${docId}`, { method: 'POST' });
    } catch (e) {
        showNotice('加载文献到对话上下文失败: ' + e.message);
    }

    // Load this document's chat history
    chatMessages = chatHistories[docId] || [];
    renderChatMessages();
    renderChatDocHeader();
    switchView('view-chat');
}
```

- [ ] **Step 3: Add `renderChatDocHeader()` function**

This replaces the current document chips display with a single-document header:

```javascript
function renderChatDocHeader() {
    const container = document.getElementById('chat-doc-chips-list');
    if (activeChatDocId) {
        container.innerHTML = `
            <span class="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-sm bg-primary-50 text-primary-700 border border-primary-200 font-medium">
                📄 ${escapeHtml(activeChatFilename)}
            </span>`;
    } else {
        container.innerHTML = '<span class="text-xs text-gray-400">暂无</span>';
    }
}
```

- [ ] **Step 4: Modify `sendChatMessage()` — include `doc_ids`**

Find the line that builds the request body (currently `{ question, history }`). Replace:

```javascript
const history = chatMessages.slice(0, -2).map(m => ({ role: m.role, content: m.content }));
const requestBody = {
    question,
    history,
    doc_ids: activeChatDocId ? [activeChatDocId] : [],
};
```

And after the stream completes successfully, save to `chatHistories`:
```javascript
// At the end of successful stream processing, before the while loop exits:
chatHistories[activeChatDocId] = [...chatMessages];
```

Add this line right after the SSE stream reading finishes (after the while(true) loop).

- [ ] **Step 5: Modify `clearChat()` — only clear current document's history**

```javascript
async function clearChat() {
    if (activeChatDocId) {
        // Clear just this document's conversation history
        chatHistories[activeChatDocId] = [];
        chatMessages = [];
    } else {
        // No active document — clear all
        try {
            await fetch(`${API_BASE}/chat/clear`, { method: 'POST' });
        } catch {}
        chatHistories = {};
        chatMessages = [];
        chatDocList = [];
    }
    renderChatMessages();
    renderChatDocHeader();
}
```

- [ ] **Step 6: Update "对话" button onclick calls to pass doc_id**

In the review card template (`renderPendingDocuments`), find the 对话 button:
```html
<button onclick="switchToChatWithDoc('${escapeAttr(doc.filename)}')"
```
Replace with:
```html
<button onclick="switchToChatWithDoc('${doc.doc_id}', '${escapeAttr(doc.filename)}')"
```

In the folder card template (`renderFolderDocs`), same change:
```html
<button onclick="switchToChatWithDoc('${escapeAttr(doc.filename)}')"
```
Replace with:
```html
<button onclick="switchToChatWithDoc('${doc.doc_id}', '${escapeAttr(doc.filename)}')"
```

- [ ] **Step 7: Update the chat view top bar HTML**

The current top bar has "上传文献" and "清空" buttons. Simplify it:
- Keep "清空对话" button (clears current document's chat history)
- Change the label from "清空" to "清空对话" to clarify scope
- Remove the standalone "上传文献" button from the top bar (documents are entered via review/folder cards)
- But keep the hidden file input for direct chat uploads (can still be triggered if needed)

Actually, we should still allow direct uploads in the chat view. Let me keep the upload button but change its behavior to create a new per-document chat.

Wait — let me reconsider. The current "上传文献" button in the chat view uploads a PDF directly. If we want to keep this, we need to make it also start a per-document chat for the uploaded file. This requires knowing the `doc_id` returned from the upload endpoint.

Let me modify `handleChatDocFile` to set the active chat document after upload:

```javascript
async function handleChatDocFile(file) {
    if (!file.name.toLowerCase().endsWith('.pdf')) {
        showNotice('仅支持 PDF 文件');
        return;
    }
    const formData = new FormData();
    formData.append('file', file);
    try {
        const res = await fetch(`${API_BASE}/chat/documents`, { method: 'POST', body: formData });
        if (!res.ok) { const data = await res.json(); throw new Error(data.detail || '上传失败'); }
        const data = await res.json();
        // Switch to this document's chat
        if (activeChatDocId && chatMessages.length > 0) {
            chatHistories[activeChatDocId] = [...chatMessages];
        }
        activeChatDocId = data.doc_id;
        activeChatFilename = file.name;
        chatMessages = chatHistories[data.doc_id] || [];
        renderChatMessages();
        renderChatDocHeader();
    } catch (e) {
        showNotice('上传失败: ' + e.message);
    } finally {
        document.getElementById('chat-doc-input').value = '';
    }
}
```

And update the top bar to show a "上传文献" button that works in the per-doc context:

The top bar HTML currently is (lines 267-282). Replace with:

```html
<div class="bg-white border-b border-gray-200 px-5 py-3 flex items-center justify-between flex-shrink-0">
    <div class="flex items-center gap-2 overflow-x-auto" id="chat-doc-chips">
        <span class="text-xs text-gray-500 flex-shrink-0">当前文献:</span>
        <div id="chat-doc-chips-list" class="flex items-center gap-1.5 overflow-x-auto">
            <span class="text-xs text-gray-400">暂无</span>
        </div>
    </div>
    <div class="flex items-center gap-2 flex-shrink-0">
        <button onclick="document.getElementById('chat-doc-input').click()" class="px-3 py-1.5 text-xs font-medium text-primary-700 bg-primary-50 border border-primary-200 rounded-lg hover:bg-primary-100 transition-colors">
            📤 上传文献
        </button>
        <button onclick="clearChat()" class="px-3 py-1.5 text-xs text-danger-600 hover:bg-danger-50 rounded-lg border border-danger-200 transition-colors">
            清空对话
        </button>
    </div>
</div>
```

The only change is "清空" → "清空对话". The rest stays the same.

- [ ] **Step 8: Verify manually**

1. Classify a document → click "对话" on the review card → opens chat scoped to that document
2. Ask a question → get an answer scoped to that document's content
3. Click "对话" on another document → switches to that document's chat, previous history preserved
4. Switch back to first document → previous chat history restored
5. "清空对话" → clears only the current document's history

- [ ] **Step 9: Commit**

```bash
git add static/index.html
git commit -m "feat: per-document chat with scoped retrieval and preserved history"
```

---

## Verification

1. Run all tests: `python -m pytest tests/ -v`
2. Start the app: `python -m uvicorn app.main:app --reload`
3. Classify a document → click "对话" → chat is scoped to that document
4. Switch to another document's chat → history preserved
5. Clear chat → only current document's history cleared