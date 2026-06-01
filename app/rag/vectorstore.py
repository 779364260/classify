import json
import os
from datetime import datetime, timezone

from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from app.config import get_settings


class RuleVectorStore:
    """管理分类规则的 FAISS 向量库。

    职责：构建索引、持久化、检索、状态查询。
    """

    def __init__(self, embeddings: OpenAIEmbeddings):
        self._embeddings = embeddings
        self._vectorstore: FAISS | None = None
        self._chunk_count: int = 0
        self._document_count: int = 0
        self._last_updated: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._vectorstore is not None

    @property
    def chunk_count(self) -> int:
        return self._chunk_count

    @property
    def document_count(self) -> int:
        return self._document_count

    @property
    def last_updated(self) -> str | None:
        return self._last_updated

    def build_from_texts(
        self, texts: list[str], document_count: int = 1
    ) -> None:
        """从文本列表构建 FAISS 索引。"""
        if not texts:
            raise ValueError("规则文本不能为空")

        self._vectorstore = FAISS.from_texts(
            texts=texts,
            embedding=self._embeddings,
        )
        self._chunk_count = len(texts)
        self._document_count = document_count
        self._last_updated = datetime.now(timezone.utc).isoformat()

    def retrieve(self, query: str, top_k: int | None = None) -> list[str]:
        """检索与查询最相关的规则片段。"""
        if self._vectorstore is None:
            raise ValueError("向量库未初始化，请先上传分类规则文件")

        settings = get_settings()
        k = top_k or settings.retrieval_top_k

        results = self._vectorstore.similarity_search(query, k=k)
        # 去重
        seen = set()
        unique = []
        for doc in results:
            content = doc.page_content
            if content not in seen:
                seen.add(content)
                unique.append(content)
        return unique

    def save(self) -> None:
        """将向量库持久化到磁盘。"""
        if self._vectorstore is None:
            return

        settings = get_settings()
        path = settings.vectorstore_path
        os.makedirs(path, exist_ok=True)
        self._vectorstore.save_local(path)

        # 保存元数据
        meta = {
            "chunk_count": self._chunk_count,
            "document_count": self._document_count,
            "last_updated": self._last_updated,
        }
        with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)

    def load(self) -> bool:
        """从磁盘加载向量库。"""
        settings = get_settings()
        path = settings.vectorstore_path
        meta_path = os.path.join(path, "meta.json")

        if not os.path.exists(os.path.join(path, "index.faiss")):
            return False

        self._vectorstore = FAISS.load_local(
            path,
            embeddings=self._embeddings,
            allow_dangerous_deserialization=True,
        )

        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self._chunk_count = meta.get("chunk_count", 0)
            self._document_count = meta.get("document_count", 0)
            self._last_updated = meta.get("last_updated")

        return True
