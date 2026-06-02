# app/rag/doc_vectorstore.py
import uuid
from datetime import datetime, timezone

from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.embeddings import Embeddings

from app.config import get_settings
from app.models.schemas import ChatSource, DocMeta


class DocumentVectorStore:
    """文献向量库 — 支持多篇文献的切分、嵌入和检索。

    与 RuleVectorStore 并行，用于存储文献切分片段。
    纯内存，不做磁盘持久化。
    """

    def __init__(self, embeddings: Embeddings):
        self._embeddings = embeddings
        self._vectorstore: FAISS | None = None
        self._documents: dict[str, DocMeta] = {}

    @property
    def is_loaded(self) -> bool:
        return self._vectorstore is not None

    @property
    def document_list(self) -> list[DocMeta]:
        return list(self._documents.values())

    def add_document(self, text: str, filename: str) -> str:
        settings = get_settings()
        doc_id = uuid.uuid4().hex[:12]

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", "。", "；", "，", " ", ""],
            length_function=len,
        )
        chunks = [c for c in splitter.split_text(text) if c.strip()]

        if not chunks:
            raise ValueError("文献切分后无有效内容，可能是扫描件或加密文件")

        metadatas = [
            {"doc_id": doc_id, "filename": filename, "chunk_index": i}
            for i in range(len(chunks))
        ]

        if self._vectorstore is None:
            self._vectorstore = FAISS.from_texts(
                texts=chunks,
                embedding=self._embeddings,
                metadatas=metadatas,
            )
        else:
            self._vectorstore.add_texts(
                texts=chunks,
                metadatas=metadatas,
            )

        self._documents[doc_id] = DocMeta(
            doc_id=doc_id,
            filename=filename,
            chunk_count=len(chunks),
            added_at=datetime.now(timezone.utc).isoformat(),
        )

        return doc_id

    def retrieve(self, query: str, top_k: int = 6) -> list[ChatSource]:
        if self._vectorstore is None:
            return []

        results = self._vectorstore.similarity_search(query, k=top_k)
        sources = []
        for doc in results:
            meta = doc.metadata
            sources.append(
                ChatSource(
                    content=doc.page_content,
                    filename=meta.get("filename", "未知"),
                    chunk_index=meta.get("chunk_index", 0),
                )
            )
        return sources

    def clear(self) -> None:
        self._vectorstore = None
        self._documents.clear()
