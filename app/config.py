from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """应用配置，从 .env 文件和环境变量加载。"""

    # LLM 配置
    openai_api_key: str = "sk-placeholder"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o"

    # Embedding 配置
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_base_url: str | None = None
    openai_embedding_api_key: str | None = None

    # RAG 配置
    chunk_size: int = 600
    chunk_overlap: int = 150
    retrieval_top_k: int = 6

    # 向量库路径
    vectorstore_path: str = "data/vectorstore"
    rules_path: str = "data/rules"

    # 文献记录持久化路径
    documents_path: str = "data/documents"

    # 文献 PDF 文件存储路径
    documents_files_path: str = "data/documents/files"

    # 批量分类并发限制
    batch_max_concurrency: int = 5

    # 扇量分类文件数上限
    batch_max_files: int = 20

    # 置信度阈值
    low_confidence_threshold: float = 0.3

    # 分类采样文本长度（多段采样策略的总提取上限）
    classification_excerpt_length: int = 6000

    # 对话历史最大轮数（1轮 = 1问1答）
    chat_max_history_pairs: int = 10

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
