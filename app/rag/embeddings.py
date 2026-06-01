from langchain_core.embeddings import Embeddings
from openai import OpenAI

from app.config import get_settings


class DashScopeEmbeddings(Embeddings):
    """兼容阿里 DashScope 的 Embedding 封装。

    DashScope 的兼容模式接口与 LangChain OpenAIEmbeddings
    存在参数格式差异，因此直接使用 OpenAI SDK 封装。
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str,
    ):
        self._model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量文本 Embedding，自动分批（DashScope 限制 batch≤10）。"""
        batch_size = 10
        all_embeddings: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self._client.embeddings.create(
                model=self._model,
                input=batch,
            )
            all_embeddings.extend(item.embedding for item in resp.data)
        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        """单条文本 Embedding。"""
        resp = self._client.embeddings.create(
            model=self._model,
            input=text,
        )
        return resp.data[0].embedding


def create_embeddings() -> Embeddings:
    """创建 Embedding 实例。

    支持通过 base_url 配置任意 OpenAI 兼容 API。
    支持使用独立的 API Key（如 Embedding 和 LLM 来自不同提供商）。
    """
    settings = get_settings()
    api_key = settings.openai_embedding_api_key or settings.openai_api_key
    base_url = settings.openai_embedding_base_url or settings.openai_base_url

    return DashScopeEmbeddings(
        model=settings.openai_embedding_model,
        api_key=api_key,
        base_url=base_url,
    )
