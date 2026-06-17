from typing import Literal

from pydantic import BaseModel, Field


class LabelItem(BaseModel):
    """单个分类标签。"""

    category_code: str = Field(description="分类号路径，如 Wafer_House/Geometry/Bow_Warp")
    category_name: str = Field(description="分类名，如 弯曲和翘曲")
    confidence: float = Field(
        description="置信度 0-1", ge=0.0, le=1.0
    )
    reasoning: str = Field(description="分类理由，引用原文关键句")
    rule_references: list[str] = Field(
        description="引用的规则原文", default_factory=list
    )
    low_confidence: bool = Field(
        description="置信度低于阈值标记", default=False
    )


class ClassificationResult(BaseModel):
    """单篇文献分类结果——支持多标签。"""

    labels: list[LabelItem] = Field(
        description="分类标签列表（多标签），按置信度降序排列",
        default_factory=list,
    )
    # 兼容字段：取 labels[0] 的值，方便前端无需改动即可使用
    category_code: str = Field(description="首标签分类号（最高置信度标签，labels[0] 的快捷方式）", default="")
    category_name: str = Field(description="首标签分类名（最高置信度标签，labels[0] 的快捷方式）", default="")
    confidence: float = Field(
        description="首标签置信度（最高置信度标签，labels[0] 的快捷方式）", ge=0.0, le=1.0, default=0.0
    )
    reasoning: str = Field(description="首标签理由（最高置信度标签，labels[0] 的快捷方式）", default="")
    rule_references: list[str] = Field(
        description="首标签引用规则（最高置信度标签，labels[0] 的快捷方式）", default_factory=list
    )
    low_confidence: bool = Field(
        description="首标签低置信度标记（最高置信度标签，labels[0] 的快捷方式）", default=False
    )

    def sync_compatibility_fields(self) -> None:
        """将 labels[0] 的值同步到兼容字段，确保旧代码/前端正常工作。"""
        if self.labels:
            primary = self.labels[0]
            self.category_code = primary.category_code
            self.category_name = primary.category_name
            self.confidence = primary.confidence
            self.reasoning = primary.reasoning
            self.rule_references = primary.rule_references
            self.low_confidence = primary.low_confidence


class RulesStatus(BaseModel):
    """规则索引状态。"""

    loaded: bool = Field(description="是否已加载规则")
    document_count: int = Field(description="原始文档数", default=0)
    chunk_count: int = Field(description="切分后的 chunk 数", default=0)
    last_updated: str | None = Field(
        description="最后更新时间 ISO 格式", default=None
    )


class BatchResultEvent(BaseModel):
    """批量分类——单文件完成事件。"""

    filename: str = Field(description="文件名")
    result: ClassificationResult = Field(description="分类结果")
    doc_id: str = Field(description="文献记录ID", default="")


class BatchErrorEvent(BaseModel):
    """批量分类——单文件失败事件。"""

    filename: str = Field(description="文件名")
    message: str = Field(description="错误信息")


class BatchDoneEvent(BaseModel):
    """批量分类——全部完成事件。"""

    total: int = Field(description="总文件数")
    succeeded: int = Field(description="成功数")
    failed: int = Field(description="失败数")


class ChatMessage(BaseModel):
    """对话消息。"""

    role: Literal["user", "assistant"] = Field(description="消息角色")
    content: str = Field(description="消息内容")


class ChatRequest(BaseModel):
    """对话请求。"""

    question: str = Field(description="用户提问")
    history: list[ChatMessage] = Field(
        description="对话历史", default_factory=list
    )
    doc_ids: list[str] = Field(
        description="限定检索的文献ID列表", default_factory=list
    )


class ChatSource(BaseModel):
    """检索到的文献片段来源。"""

    content: str = Field(description="原文片段")
    filename: str = Field(description="来源文献文件名")
    chunk_index: int = Field(description="片段序号")
    doc_id: str = Field(description="来源文献ID", default="")


class DocMeta(BaseModel):
    """已加载文献的元信息。"""

    doc_id: str = Field(description="文献唯一标识")
    filename: str = Field(description="文件名")
    chunk_count: int = Field(description="切分片段数")
    added_at: str = Field(description="添加时间 ISO 格式")


class DocumentRecord(BaseModel):
    """文献记录——持久化分类结果与审核状态。"""

    doc_id: str = Field(description="文献唯一标识")
    filename: str = Field(description="文件名")
    category_code: str = Field(description="首标签分类号", default="")
    category_name: str = Field(description="首标签分类名", default="")
    confidence: float = Field(description="首标签置信度 0-1", ge=0.0, le=1.0, default=0.0)
    reasoning: str = Field(description="分类理由", default="")
    rule_references: list[str] = Field(description="引用规则", default_factory=list)
    low_confidence: bool = Field(description="低置信度标记", default=False)
    labels: list[LabelItem] = Field(
        description="多标签分类列表（按置信度降序）", default_factory=list
    )
    status: Literal["pending", "archived"] = Field(description="审核状态", default="pending")
    folder_path: str = Field(description="归档文件夹路径（首标签路径）", default="")
    classified_at: str = Field(description="分类时间 ISO 格式")
    archived_at: str | None = Field(description="归档时间 ISO 格式", default=None)


class BatchDeleteRequest(BaseModel):
    """批量删除请求体。"""

    doc_ids: list[str] = Field(description="要删除的文献ID列表")


class FolderNode(BaseModel):
    """文件夹树节点。"""

    name: str = Field(description="文件夹名")
    path: str = Field(description="完整路径，如 半导体/工艺")
    count: int = Field(description="该文件夹下文献数", default=0)
    children: list["FolderNode"] = Field(default_factory=list)
