# app/agent/tools.py
from langchain_core.tools import tool

from app.rag.vectorstore import RuleVectorStore


def create_analyze_document_tool():
    """创建文献分析工具。

    该工具让 Agent 能提取文献的关键信息。
    注意：实际文本分析由 LLM 在 Agent 循环中直接完成，
    此工具主要用于结构化提取标题、摘要、关键词等。
    """

    @tool
    def analyze_document(document_text: str) -> str:
        """提取学术论文的关键信息，包括标题、摘要、关键词、研究领域和研究方法。

        Args:
            document_text: 文献的完整文本内容

        Returns:
            包含标题、摘要、关键词等关键信息的结构化文本
        """
        # 截取前3000字符避免 token 过长
        truncated = document_text[:3000]
        return (
            f"以下是文献的关键内容片段，请据此分析文献主题和研究方向：\n\n{truncated}"
        )

    return analyze_document


def create_retrieve_rules_tool(vectorstore: RuleVectorStore):
    """创建规则检索工具。

    Args:
        vectorstore: 已初始化的规则向量库实例
    """

    @tool
    def retrieve_classification_rules(query: str) -> str:
        """检索与文献主题相关的分类规则。

        输入文献的主题关键词、研究方向或分类相关的描述，
        返回最相关的分类规则片段。

        Args:
            query: 检索关键词，如"医学影像 深度学习"

        Returns:
            相关分类规则的文本内容
        """
        results = vectorstore.retrieve(query)
        if not results:
            return "未找到相关分类规则。请尝试使用不同的关键词检索。"

        formatted = "\n\n".join(
            f"[规则片段 {i+1}]\n{rule}"
            for i, rule in enumerate(results)
        )
        return formatted

    return retrieve_classification_rules
