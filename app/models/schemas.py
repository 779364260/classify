from pydantic import BaseModel, Field


class ClassificationResult(BaseModel):
    """单篇文献分类结果。"""

    category_code: str = Field(description="分类号，如 R319")
    category_name: str = Field(description="分类名，如 医学信息技术")
    confidence: float = Field(
        description="置信度 0-1", ge=0.0, le=1.0
    )
    reasoning: str = Field(description="分类理由")
    rule_references: list[str] = Field(
        description="引用的规则原文", default_factory=list
    )
    low_confidence: bool = Field(
        description="置信度低于阈值标记", default=False
    )


class RulesStatus(BaseModel):
    """规则索引状态。"""

    loaded: bool = Field(description="是否已加载规则")
    document_count: int = Field(description="原始文档数", default=0)
    chunk_count: int = Field(description="切分后的 chunk 数", default=0)
    last_updated: str | None = Field(
        description="最后更新时间 ISO 格式", default=None
    )


class BatchClassificationResponse(BaseModel):
    """批量分类结果。"""

    results: list[ClassificationResult] = Field(
        description="各文献分类结果", default_factory=list
    )
