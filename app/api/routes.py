# app/api/routes.py
import asyncio
import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import PurePosixPath, PureWindowsPath

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

logger = logging.getLogger(__name__)

from pydantic import BaseModel, Field

from app.agent.classifier import DocumentClassifier
from app.agent.doc_chat import DocumentChat
from app.config import get_settings
from app.models.schemas import (
    BatchDeleteRequest,
    BatchDoneEvent,
    BatchErrorEvent,
    BatchResultEvent,
    ChatRequest,
    ClassificationResult,
    DocumentRecord,
    RulesStatus,
    LabelItem,
)
from app.store.document_store import DocumentStore
from app.pdf.extractor import extract_text_from_bytes
from app.rag.doc_vectorstore import DocumentVectorStore
from app.rag.embeddings import create_embeddings
from app.rag.splitter import split_rules_text
from app.rag.vectorstore import RuleVectorStore

router = APIRouter()

# 上传文件大小上限（50 MB）
MAX_UPLOAD_SIZE = 50 * 1024 * 1024

# 独立线程池：避免 doc_store.add_document 等阻塞调用占满默认线程池
_doc_io_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="doc_io")


def _safe_filename(filename: str) -> str:
    """提取纯文件名，防止路径遍历攻击（如 ../../etc/passwd）。"""
    # 同时处理 Windows 和 POSIX 风格的路径分隔符
    name = PureWindowsPath(PurePosixPath(filename).name).name
    if not name or name.startswith("."):
        raise HTTPException(status_code=422, detail="文件名无效")
    return name


def _save_pdf_file(doc_id: str, pdf_bytes: bytes) -> str:
    """保存 PDF 文件到磁盘，返回文件路径。"""
    settings = get_settings()
    files_dir = settings.documents_files_path
    os.makedirs(files_dir, exist_ok=True)
    filepath = os.path.join(files_dir, f"{doc_id}.pdf")
    with open(filepath, "wb") as f:
        f.write(pdf_bytes)
    return filepath


# 全局单例实例
_vectorstore: RuleVectorStore | None = None
_classifier: DocumentClassifier | None = None
_doc_store: DocumentVectorStore | None = None
_doc_chat: DocumentChat | None = None
_embeddings_instance = None
_doc_store_persist: DocumentStore | None = None


def _get_doc_store_persist() -> DocumentStore:
    """获取全局文献记录持久化存储实例。"""
    global _doc_store_persist
    if _doc_store_persist is None:
        settings = get_settings()
        _doc_store_persist = DocumentStore(data_dir=settings.documents_path)
    return _doc_store_persist


def _get_embeddings():
    """获取全局共享的 Embedding 实例（单例）。"""
    global _embeddings_instance
    if _embeddings_instance is None:
        _embeddings_instance = create_embeddings()
    return _embeddings_instance


def _get_vectorstore() -> RuleVectorStore:
    """获取全局向量库实例。"""
    global _vectorstore
    if _vectorstore is None:
        embeddings = _get_embeddings()
        _vectorstore = RuleVectorStore(embeddings)
        # 尝试从磁盘加载已有索引
        _vectorstore.load()
    return _vectorstore


def _get_classifier() -> DocumentClassifier:
    """获取分类器实例（复用 LLM 客户端），若规则未加载则抛出 400。"""
    global _classifier
    vs = _get_vectorstore()
    if not vs.is_loaded:
        raise HTTPException(
            status_code=400,
            detail="分类规则未加载，请先通过 POST /rules/upload 上传分类规则文件",
        )
    # 复用现有分类器（绑定同一 vectorstore 实例时直接返回）
    if _classifier is not None and _classifier._vectorstore is vs:
        return _classifier
    # 否则创建新实例（规则重新上传后 vs 对象会变）
    from langchain_openai import ChatOpenAI

    settings = get_settings()
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0,
        request_timeout=180,
    )
    _classifier = DocumentClassifier(llm=llm, vectorstore=vs)
    return _classifier


def _get_doc_store() -> DocumentVectorStore:
    """获取全局文献向量库实例。"""
    global _doc_store
    if _doc_store is None:
        embeddings = _get_embeddings()
        _doc_store = DocumentVectorStore(embeddings)
    return _doc_store


def _get_doc_chat() -> DocumentChat:
    """获取文献对话引擎实例。"""
    global _doc_chat
    vs = _get_vectorstore()
    doc_store = _get_doc_store()

    settings = get_settings()
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0.3,
        streaming=True,
    )
    _doc_chat = DocumentChat(llm=llm, doc_store=doc_store, rule_store=vs)
    return _doc_chat


@router.post("/classify", response_model=ClassificationResult)
async def classify_document(file: UploadFile = File(...)):
    """分类单篇文献。"""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="仅支持 PDF 文件")

    # 提取文本
    pdf_bytes = await file.read()
    if len(pdf_bytes) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"文件大小超过限制（最大 {MAX_UPLOAD_SIZE // (1024*1024)} MB）",
        )
    try:
        text = extract_text_from_bytes(pdf_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    # 分类
    classifier = _get_classifier()
    result = await classifier.classify(text)

    # 统一 doc_id：向量库与持久化存储共用同一 ID
    doc_id = uuid.uuid4().hex[:12]

    # 同时将文献加入对话向量库，这样切换到对话页无需重新上传
    try:
        doc_store = _get_doc_store()
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            _doc_io_pool, doc_store.add_document, text, _safe_filename(file.filename), doc_id
        )
        global _doc_chat
        _doc_chat = None  # 重置对话引擎以绑定新文献
    except Exception:
        logger.warning("分类后添加文献到对话库失败，不影响分类结果")

    # 将分类结果写入持久化存储（状态=pending）
    try:
        store = _get_doc_store_persist()
        rec = DocumentRecord(
            doc_id=doc_id,
            filename=_safe_filename(file.filename),
            category_code=result.category_code,
            category_name=result.category_name,
            confidence=result.confidence,
            reasoning=result.reasoning,
            rule_references=result.rule_references,
            low_confidence=result.low_confidence,
            labels=result.labels,
            status="pending",
            classified_at=datetime.now(timezone.utc).isoformat(),
        )
        store.add(rec)
        # 保存原始 PDF 文件
        _save_pdf_file(doc_id, pdf_bytes)
    except Exception:
        logger.warning("分类结果写入持久化存储失败，不影响分类返回")

    # 返回分类结果，附带 doc_id 供前端下载原始文件
    response = result.model_dump()
    response["doc_id"] = doc_id
    return response


@router.post("/classify/batch")
async def classify_batch(files: list[UploadFile] = File(...)):
    """批量分类文献（SSE 流式响应）。"""
    settings = get_settings()
    if len(files) > settings.batch_max_files:
        raise HTTPException(
            status_code=422,
            detail=f"单次最多上传 {settings.batch_max_files} 个文件，当前 {len(files)} 个",
        )

    # 检查分类规则是否已加载
    try:
        _get_classifier()
    except HTTPException:
        raise

    # ★ 在 SSE 流式响应启动之前，先把所有文件读入内存
    # Starlette 的 Request.close() 会在响应开始流式传输后关闭
    # UploadFile 底层的 SpooledTemporaryFile，导致后续 f.read() 报
    # "I/O operation on closed file"。提前读取可规避此问题。
    file_payloads: list[tuple[str, bytes]] = []
    for f in files:
        filename = _safe_filename(f.filename)
        if not f.filename.lower().endswith(".pdf"):
            file_payloads.append((filename, None))
        else:
            pdf_bytes = await f.read()
            file_payloads.append((filename, pdf_bytes))

    semaphore = asyncio.Semaphore(settings.batch_max_concurrency)
    total = len(file_payloads)
    succeeded = 0
    failed = 0
    queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def _classify_one(filename: str, pdf_bytes: bytes | None) -> None:
        nonlocal succeeded, failed
        async with semaphore:
            try:
                if pdf_bytes is None:
                    evt = BatchErrorEvent(
                        filename=filename, message=f"文件 {filename} 不是 PDF 格式"
                    )
                    await queue.put(f"event: error\ndata: {evt.model_dump_json()}\n\n")
                    failed += 1
                    return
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

                # 将分类结果写入持久化存储并保存 PDF
                _batch_doc_id = ""
                try:
                    import uuid as _uuid
                    from datetime import datetime as _dt, timezone as _tz
                    _batch_doc_id = _uuid.uuid4().hex[:12]
                    rec = DocumentRecord(
                        doc_id=_batch_doc_id,
                        filename=filename,
                        category_code=result.category_code,
                        category_name=result.category_name,
                        confidence=result.confidence,
                        reasoning=result.reasoning,
                        rule_references=result.rule_references,
                        low_confidence=result.low_confidence,
                        labels=result.labels,
                        status="pending",
                        classified_at=_dt.now(_tz.utc).isoformat(),
                    )
                    _get_doc_store_persist().add(rec)
                    # 保存原始 PDF 文件
                    _save_pdf_file(_batch_doc_id, pdf_bytes)
                except Exception:
                    logger.warning("批量分类结果写入持久化存储失败")

                evt = BatchResultEvent(filename=filename, result=result, doc_id=_batch_doc_id)
                await queue.put(f"event: result\ndata: {evt.model_dump_json()}\n\n")
                succeeded += 1

                # 同时将文献加入对话向量库
                try:
                    doc_store = _get_doc_store()
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(
                        _doc_io_pool, doc_store.add_document, text, filename, _batch_doc_id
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
        tasks = [
            asyncio.create_task(_classify_one(name, data))
            for name, data in file_payloads
        ]
        await asyncio.gather(*tasks, return_exceptions=True)
        done_evt = BatchDoneEvent(total=total, succeeded=succeeded, failed=failed)
        await queue.put(f"event: done\ndata: {done_evt.model_dump_json()}\n\n")
        await queue.put(None)  # sentinel to end the stream

    async def _sse_generator():
        bg_task = asyncio.create_task(_run_all())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
        finally:
            bg_task.cancel()
            try:
                await bg_task
            except asyncio.CancelledError:
                pass

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/rules/upload")
async def upload_rules(file: UploadFile = File(...)):
    """上传分类规则文件并重建向量索引。"""
    try:
        if not file.filename.lower().endswith((".txt", ".md")):
            raise HTTPException(
                status_code=422, detail="规则文件仅支持 .txt 或 .md 格式"
            )

        content = await file.read()
        if len(content) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=413,
                detail=f"文件大小超过限制（最大 {MAX_UPLOAD_SIZE // (1024*1024)} MB）",
            )
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(
                status_code=422, detail="规则文件编码错误，请使用 UTF-8 编码"
            )

        if not text.strip():
            raise HTTPException(status_code=422, detail="规则文件内容为空")

        # 保存规则文件（使用安全文件名防止路径遍历）
        settings = get_settings()
        safe_name = _safe_filename(file.filename)
        os.makedirs(settings.rules_path, exist_ok=True)
        save_path = os.path.join(settings.rules_path, safe_name)
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(text)

        # 切分并构建索引
        chunks = split_rules_text(text)
        if not chunks:
            raise HTTPException(status_code=422, detail="规则文件切分后无有效内容")

        vs = _get_vectorstore()
        # build_from_texts 包含同步 Embedding 调用，放入线程池避免阻塞事件循环
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None, partial(vs.build_from_texts, chunks, 1)
        )
        await loop.run_in_executor(None, vs.save)

        # 重置分类器（下次调用时重建）
        global _classifier
        _classifier = None

        return {
            "message": "分类规则已上传并建立索引",
            "chunk_count": len(chunks),
            "filename": file.filename,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("上传规则文件失败")
        raise HTTPException(status_code=500, detail="上传规则文件失败，请查看服务器日志")


@router.post("/chat/documents")
async def upload_chat_document(file: UploadFile = File(...)):
    """上传 PDF 到文献对话上下文。"""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="仅支持 PDF 文件")

    pdf_bytes = await file.read()
    if len(pdf_bytes) > MAX_UPLOAD_SIZE:

        
        raise HTTPException(
            status_code=413,
            detail=f"文件大小超过限制（最大 {MAX_UPLOAD_SIZE // (1024*1024)} MB）",
        )

    try:
        text = extract_text_from_bytes(pdf_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    doc_store = _get_doc_store()

    try:
        loop = asyncio.get_running_loop()
        doc_id = await loop.run_in_executor(
            _doc_io_pool, doc_store.add_document, text, _safe_filename(file.filename)
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception:
        logger.exception("添加文献到对话上下文失败")
        raise HTTPException(status_code=500, detail="添加文献失败，请查看服务器日志")

    return {
        "doc_id": doc_id,
        "filename": file.filename,
        "chunk_count": doc_store.document_list[-1].chunk_count if doc_store.document_list else 0,
    }


@router.get("/chat/documents")
async def list_chat_documents():
    """查看已加载的文献列表。"""
    doc_store = _get_doc_store()
    return {"documents": [d.model_dump() for d in doc_store.document_list]}


@router.post("/chat")
async def chat_with_documents(request: ChatRequest):
    """与文献对话（SSE 流式响应）。"""
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="问题不能为空")

    doc_chat = _get_doc_chat()

    doc_ids = request.doc_ids if request.doc_ids else None

    async def event_stream():
        async for chunk in doc_chat.chat(request.question, request.history, doc_ids=doc_ids):
            yield f"data: {chunk}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/clear")
async def clear_chat():
    """清空文献对话上下文。"""
    global _doc_chat
    doc_store = _get_doc_store()
    doc_store.clear()
    _doc_chat = None
    return {"message": "对话上下文已清空"}


@router.post("/chat/documents/{doc_id}")
async def add_document_to_chat(doc_id: str):
    """将已归档/待审核文献加入对话上下文。"""
    store = _get_doc_store_persist()
    rec = store.get(doc_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"文献 {doc_id} 不存在")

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

    doc_store = _get_doc_store()
    try:
        loop = asyncio.get_running_loop()
        existing_doc_id = await loop.run_in_executor(
            _doc_io_pool, doc_store.add_document, text, rec.filename, doc_id
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    global _doc_chat
    _doc_chat = None

    return {
        "doc_id": existing_doc_id,
        "filename": rec.filename,
        "chunk_count": doc_store.document_list[-1].chunk_count if doc_store.document_list else 0,
    }


@router.get("/rules/status", response_model=RulesStatus)
async def get_rules_status():
    """查看规则索引状态。"""
    vs = _get_vectorstore()
    return RulesStatus(
        loaded=vs.is_loaded,
        document_count=vs.document_count,
        chunk_count=vs.chunk_count,
        last_updated=vs.last_updated,
    )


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


@router.delete("/documents/{doc_id}/labels/{label_index}")
async def remove_label(doc_id: str, label_index: int):
    """移除指定标签（不允许移除唯一的主标签）。"""
    store = _get_doc_store_persist()
    rec = store.get(doc_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"文献 {doc_id} 不存在")
    try:
        store.remove_label(doc_id, label_index)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"message": "标签已移除", "doc_id": doc_id, "label_index": label_index}


@router.post("/documents/{doc_id}/labels/{label_index}/reclassify")
async def reclassify_label(doc_id: str, label_index: int, request: ReclassifyRequest):
    """修改指定标签的分类路径和名称。"""
    store = _get_doc_store_persist()
    rec = store.get(doc_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"文献 {doc_id} 不存在")
    try:
        store.reclassify_label(
            doc_id, label_index,
            request.new_category_code, request.new_category_name,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"message": "标签已修改", "doc_id": doc_id, "label_index": label_index}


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


@router.post("/documents/batch-delete")
async def batch_delete_documents(request: BatchDeleteRequest):
    """批量删除文献。

    采用 best-effort 策略：不存在的 doc_id 跳过而非报错，
    与 batch-confirm 的 fail-fast 策略不同，因为删除操作天然幂等。
    """
    store = _get_doc_store_persist()
    # 先收集记录信息，用于后续 PDF 清理
    records_to_delete: dict[str, str] = {}  # doc_id -> filename
    not_found_ids: list[str] = []
    for doc_id in request.doc_ids:
        rec = store.get(doc_id)
        if rec is None:
            not_found_ids.append(doc_id)
        else:
            records_to_delete[doc_id] = rec.filename
    # 批量删除记录
    result = store.batch_delete(list(records_to_delete.keys()))
    # 清理 PDF 文件
    for doc_id in records_to_delete:
        try:
            settings = get_settings()
            filepath = os.path.join(settings.documents_files_path, f"{doc_id}.pdf")
            if os.path.exists(filepath):
                os.remove(filepath)
        except Exception:
            logger.warning(f"删除 PDF 文件失败: {doc_id}.pdf")
    details = [
        {"doc_id": doc_id, "filename": records_to_delete[doc_id], "success": True}
        for doc_id in records_to_delete
    ] + [
        {"doc_id": doc_id, "success": False, "reason": "not_found"}
        for doc_id in not_found_ids
    ]
    return {"deleted": result["deleted"], "not_found": len(not_found_ids), "details": details}


@router.get("/folders/tree")
async def get_folder_tree():
    """获取文件夹树。"""
    store = _get_doc_store_persist()
    tree = store.get_folder_tree()
    return {"tree": [node.model_dump() for node in tree]}


@router.get("/documents/{doc_id}/file")
async def get_document_file(doc_id: str):
    """下载文献原始 PDF 文件。"""
    store = _get_doc_store_persist()
    rec = store.get(doc_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"文献 {doc_id} 不存在")
    settings = get_settings()
    filepath = os.path.join(settings.documents_files_path, f"{doc_id}.pdf")
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="原始文件未找到")
    return FileResponse(
        filepath,
        media_type="application/pdf",
        filename=rec.filename,
    )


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


@router.get("/health")
async def health_check():
    """健康检查。"""
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}
