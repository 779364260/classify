# app/agent/classifier.py
import json
import re

from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate

from app.agent.prompts import SYSTEM_PROMPT
from app.agent.tools import create_analyze_document_tool, create_retrieve_rules_tool
from app.config import get_settings
from app.models.schemas import ClassificationResult
from app.rag.vectorstore import RuleVectorStore


class DocumentClassifier:
    """文献分类智能体。

    使用 ReAct Agent 结合 RAG 检索分类规则，对文献进行分类。
    """

    def __init__(self, llm: ChatOpenAI, vectorstore: RuleVectorStore):
        if not vectorstore.is_loaded:
            raise ValueError("分类规则未加载，请先上传分类规则文件")

        self._llm = llm
        self._vectorstore = vectorstore

        # 创建 Tools
        analyze_tool = create_analyze_document_tool()
        retrieve_tool = create_retrieve_rules_tool(vectorstore)
        self._tools = [analyze_tool, retrieve_tool]

        # 构建 Agent
        self._agent = self._build_agent()
        self._executor = AgentExecutor(
            agent=self._agent,
            tools=self._tools,
            verbose=True,
            max_iterations=6,
            handle_parsing_errors=True,
        )

    def _build_agent(self):
        """构建 ReAct Agent。"""
        prompt_template = PromptTemplate.from_template(
            SYSTEM_PROMPT
            + "\n\n## 可用工具\n\n"
            + "{tools}\n\n"
            + "你可以使用以下工具: {tool_names}\n\n"
            + "使用格式：\n"
            + "思考: 我需要做什么\n"
            + "行动: 工具名称\n"
            + "行动输入: 工具输入参数\n"
            + "观察: 工具返回结果\n"
            + "... (可以多次 思考/行动/观察)\n"
            + "最终答案: 分类结果的 JSON 格式\n\n"
            + "开始！\n\n"
            + "文献内容：\n{input}\n\n"
            + "思考: {agent_scratchpad}"
        )

        return create_react_agent(
            llm=self._llm,
            tools=self._tools,
            prompt=prompt_template,
        )

    async def classify(self, document_text: str) -> ClassificationResult:
        """对单篇文献进行分类。"""
        settings = get_settings()

        try:
            result = await self._executor.ainvoke(
                {"input": document_text}
            )
            output = result.get("output", "")
        except Exception as e:
            return ClassificationResult(
                category_code="UNKNOWN",
                category_name="分类失败",
                confidence=0.0,
                reasoning=f"分类过程出错: {str(e)}",
                rule_references=[],
                low_confidence=True,
            )

        return self._parse_result(output)

    def _parse_result(self, output: str) -> ClassificationResult:
        """解析 Agent 输出为结构化结果。"""
        settings = get_settings()

        # 尝试从输出中提取 JSON
        json_match = re.search(r"\{[\s\S]*\}", output)
        if json_match:
            try:
                data = json.loads(json_match.group())
                confidence = float(data.get("confidence", 0.5))
                return ClassificationResult(
                    category_code=data.get("category_code", "UNKNOWN"),
                    category_name=data.get("category_name", "未知"),
                    confidence=confidence,
                    reasoning=data.get("reasoning", ""),
                    rule_references=data.get("rule_references", []),
                    low_confidence=confidence < settings.low_confidence_threshold,
                )
            except (json.JSONDecodeError, ValueError):
                pass

        # JSON 解析失败，作为自由文本处理
        return ClassificationResult(
            category_code="UNKNOWN",
            category_name="需人工审核",
            confidence=0.1,
            reasoning=output,
            rule_references=[],
            low_confidence=True,
        )
