from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings


def split_rules_text(text: str) -> list[str]:
    """将分类规则文本切分为适合向量化的 chunk。

    使用 RecursiveCharacterTextSplitter，优先按段落分隔，
    保证每个 chunk 包含完整的规则描述。

    Args:
        text: 规则文件的原始文本

    Returns:
        切分后的文本 chunk 列表
    """
    if not text.strip():
        return []

    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
        length_function=len,
    )
    chunks = splitter.split_text(text)
    return [c for c in chunks if c.strip()]
