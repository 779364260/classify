# app/api/routes.py
import asyncio
import logging
import os
import shutil
from datetime import datetime, timezone
from functools import partial

from fastapi import APIRouter, File, HTTPException, UploadFile

logger = logging.getLogger(__name__)

from app.agent.classifier import DocumentClassifier
from app.config import get_settings
from app.models.schemas import (
    BatchClassificationResponse,
    ClassificationResult,
    RulesStatus,
)
from app.pdf.extractor import extract_text_from_bytes
from app.rag.embeddings import create_embeddings
from app.rag.splitter import split_rules_text
from app.rag.vectorstore import RuleVectorStore

router = APIRouter()

# 全局向量库实例（服务启动后由 lifespan 或首次上传初始化）
_vectorstore: RuleVectorStore | None = None
_classifier: DocumentClassifier | None = None


def _get_vectorstore() -> RuleVectorStore:
    """获取全局向量库实例。"""
    global _vectorstore
    # 确保读取最新配置（避免 lru_cache 缓存旧值）
    get_settings.cache_clear()
    if _vectorstore is None:
        embeddings = create_embeddings()
        _vectorstore = RuleVectorStore(embeddings)
        # 尝试从磁盘加载已有索引
        _vectorstore.load()
    return _vectorstore


def _get_classifier() -> DocumentClassifier:
    """获取分类器实例，若规则未加载则抛出 400。"""
    global _classifier
    vs = _get_vectorstore()
    if not vs.is_loaded:
        raise HTTPException(
            status_code=400,
            detail="分类规则未加载，请先通过 POST /rules/upload 上传分类规则文件",
        )
    # 每次重新创建 classifier（确保与最新 vectorstore 绑定）
    from langchain_openai import ChatOpenAI

    settings = get_settings()
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        temperature=0,
    )
    _classifier = DocumentClassifier(llm=llm, vectorstore=vs)
    return _classifier


@router.post("/classify", response_model=ClassificationResult)
async def classify_document(file: UploadFile = File(...)):
    """分类单篇文献。"""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="仅支持 PDF 文件")

    # 提取文本
    pdf_bytes = await file.read()
    try:
        text = extract_text_from_bytes(pdf_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    # 分类
    classifier = _get_classifier()
    result = await classifier.classify(text)
    return result


@router.post("/classify/batch", response_model=BatchClassificationResponse)
async def classify_batch(files: list[UploadFile] = File(...)):
    """批量分类文献。"""
    settings = get_settings()
    semaphore = asyncio.Semaphore(settings.batch_max_concurrency)

    async def _classify_one(f: UploadFile) -> ClassificationResult:
        async with semaphore:
            if not f.filename.lower().endswith(".pdf"):
                return ClassificationResult(
                    category_code="ERROR",
                    category_name="非PDF文件",
                    confidence=0.0,
                    reasoning=f"文件 {f.filename} 不是 PDF 格式",
                    rule_references=[],
                    low_confidence=True,
                )
            pdf_bytes = await f.read()
            try:
                text = extract_text_from_bytes(pdf_bytes)
            except ValueError as e:
                return ClassificationResult(
                    category_code="ERROR",
                    category_name="提取失败",
                    confidence=0.0,
                    reasoning=str(e),
                    rule_references=[],
                    low_confidence=True,
                )
            classifier = _get_classifier()
            return await classifier.classify(text)

    results = await asyncio.gather(
        *[_classify_one(f) for f in files],
        return_exceptions=True,
    )

    # 处理异常
    final_results = []
    for r in results:
        if isinstance(r, Exception):
            final_results.append(
                ClassificationResult(
                    category_code="ERROR",
                    category_name="处理异常",
                    confidence=0.0,
                    reasoning=str(r),
                    rule_references=[],
                    low_confidence=True,
                )
            )
        else:
            final_results.append(r)

    return BatchClassificationResponse(results=final_results)


@router.post("/rules/upload")
async def upload_rules(file: UploadFile = File(...)):
    """上传分类规则文件并重建向量索引。"""
    try:
        if not file.filename.lower().endswith((".txt", ".md")):
            raise HTTPException(
                status_code=422, detail="规则文件仅支持 .txt 或 .md 格式"
            )

        content = await file.read()
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(
                status_code=422, detail="规则文件编码错误，请使用 UTF-8 编码"
            )

        if not text.strip():
            raise HTTPException(status_code=422, detail="规则文件内容为空")

        # 保存规则文件
        settings = get_settings()
        os.makedirs(settings.rules_path, exist_ok=True)
        save_path = os.path.join(settings.rules_path, file.filename)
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
        raise HTTPException(status_code=500, detail=f"上传规则文件失败: {str(e)}")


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


@router.get("/health")
async def health_check():
    """健康检查。"""
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}
