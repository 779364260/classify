import os

import fitz  # PyMuPDF


def extract_text_from_pdf(file_path: str) -> str:
    """从 PDF 文件提取全部文本内容。

    Args:
        file_path: PDF 文件路径

    Returns:
        提取的文本内容

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: PDF 无法提取文本（加密/扫描件等）
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在或无法打开: {file_path}")

    try:
        doc = fitz.open(file_path)
    except fitz.FileDataError as e:
        raise ValueError("无法提取文本：PDF 可能是扫描件或加密文件") from e
    except Exception as e:
        raise FileNotFoundError(f"文件不存在或无法打开: {file_path}") from e

    text_parts = []
    for page in doc:
        text = page.get_text()
        if text.strip():
            text_parts.append(text)

    doc.close()

    full_text = "\n".join(text_parts).strip()
    if not full_text:
        raise ValueError("无法提取文本：PDF 可能是扫描件或加密文件")

    return full_text


def extract_text_from_bytes(pdf_bytes: bytes) -> str:
    """从 PDF 字节流提取全部文本内容。

    Args:
        pdf_bytes: PDF 文件的字节内容

    Returns:
        提取的文本内容

    Raises:
        ValueError: PDF 无法提取文本
    """
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as e:
        raise ValueError("无法提取文本：PDF 可能是扫描件或加密文件") from e

    text_parts = []
    for page in doc:
        text = page.get_text()
        if text.strip():
            text_parts.append(text)

    doc.close()

    full_text = "\n".join(text_parts).strip()
    if not full_text:
        raise ValueError("无法提取文本：PDF 可能是扫描件或加密文件")

    return full_text
