# app/agent/doc_chat.py
import logging
from typing import AsyncGenerator

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from app.agent.prompts import DOC_CHAT_SYSTEM_PROMPT
from app.config import get_settings
from app.models.schemas import ChatMessage, ChatSource
from app.rag.doc_vectorstore import DocumentVectorStore
from app.rag.vectorstore import RuleVectorStore

logger = logging.getLogger(__name__)


class DocumentChat:
    """基于文献的对话引擎。

    使用双库 RAG 检索 + LLM 流式对话。
    """

    def __init__(
        self,
        llm: ChatOpenAI,
        doc_store: DocumentVectorStore,
        rule_store: RuleVectorStore,
    ):
        self._llm = llm
        self._doc_store = doc_store
        self._rule_store = rule_store

    async def chat(
        self,
        question: str,
        history: list[ChatMessage],
        doc_ids: list[str] | None = None,
    ) -> AsyncGenerator[str, None]:
        """流式对话。"""
        settings = get_settings()

        # 1. 文献库检索
        doc_sources: list[ChatSource] = []
        if self._doc_store.is_loaded:
            doc_sources = self._doc_store.retrieve(question, top_k=6, doc_ids=doc_ids)

        # 2. 规则库检索（仅当规则已加载时）
        rule_sources: list[str] = []
        if self._rule_store.is_loaded:
            rule_sources = self._rule_store.retrieve(question, top_k=4)

        # 3. 格式化检索结果
        doc_sources_text = self._format_doc_sources(doc_sources)
        rule_sources_text = self._format_rule_sources(rule_sources)

        # 4. 构造 system prompt
        system_content = DOC_CHAT_SYSTEM_PROMPT.format(
            doc_sources=doc_sources_text,
            rule_sources=rule_sources_text,
        )

        # 5. 构造消息列表
        messages: list = [SystemMessage(content=system_content)]

        # 限制历史轮数
        max_history_pairs = settings.chat_max_history_pairs
        recent_history = history[-(max_history_pairs * 2):]
        for msg in recent_history:
            if msg.role == "user":
                messages.append(HumanMessage(content=msg.content))
            else:
                messages.append(AIMessage(content=msg.content))

        # 追加当前问题
        messages.append(HumanMessage(content=question))

        # 6. 流式调用 LLM
        async for chunk in self._llm.astream(messages):
            if chunk.content:
                yield chunk.content

    @staticmethod
    def _format_doc_sources(sources: list[ChatSource]) -> str:
        """格式化文献检索结果。"""
        if not sources:
            return "（未检索到相关文献片段）"
        parts = []
        for s in sources:
            parts.append(f"[{s.filename} 片段{s.chunk_index}]\n{s.content}")
        return "\n\n".join(parts)

    @staticmethod
    def _format_rule_sources(sources: list[str]) -> str:
        """格式化规则检索结果。"""
        if not sources:
            return "（未检索到相关分类规则）"
        parts = []
        for i, s in enumerate(sources, 1):
            parts.append(f"[规则片段 {i}]\n{s}")
        return "\n\n".join(parts)
