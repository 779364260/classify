from langchain_openai import OpenAIEmbeddings

from app.config import get_settings


def create_embeddings() -> OpenAIEmbeddings:
    """创建 OpenAI Embedding 实例。

    支持通过 base_url 配置任意 OpenAI 兼容 API。
    """
    settings = get_settings()
    kwargs = {
        "model": settings.openai_embedding_model,
        "api_key": settings.openai_api_key,
    }
    if settings.openai_embedding_base_url:
        kwargs["base_url"] = settings.openai_embedding_base_url
    return OpenAIEmbeddings(**kwargs)
