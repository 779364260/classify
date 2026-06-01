import pytest
from app.pdf.extractor import extract_text_from_pdf


def test_extract_text_from_nonexistent_file():
    """不存在的文件应抛出 FileNotFoundError。"""
    with pytest.raises(FileNotFoundError):
        extract_text_from_pdf("nonexistent.pdf")


def test_extract_text_from_invalid_pdf(tmp_path):
    """非 PDF 文件应抛出 ValueError。"""
    bad_file = tmp_path / "fake.pdf"
    bad_file.write_text("this is not a pdf")
    with pytest.raises(ValueError, match="无法提取文本"):
        extract_text_from_pdf(str(bad_file))


def test_extract_text_from_bytes_invalid():
    """无效字节流应抛出 ValueError。"""
    from app.pdf.extractor import extract_text_from_bytes

    with pytest.raises(ValueError):
        extract_text_from_bytes(b"not a pdf")
