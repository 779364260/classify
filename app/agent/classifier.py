# app/agent/classifier.py
import json
import re
import asyncio

from langchain_openai import ChatOpenAI

from app.agent.prompts import CLASSIFICATION_PROMPT
from app.config import get_settings
from app.models.schemas import ClassificationResult
from app.rag.vectorstore import RuleVectorStore


class DocumentClassifier:
    """文献分类智能体。

    使用 RAG 检索分类规则 + LLM 直接推理，对文献进行分类。
    支持多角度检索和多层分类结果。
    """

    def __init__(self, llm: ChatOpenAI, vectorstore: RuleVectorStore):
        if not vectorstore.is_loaded:
            raise ValueError("分类规则未加载，请先上传分类规则文件")

        self._llm = llm
        self._vectorstore = vectorstore

    async def classify(self, document_text: str) -> ClassificationResult:
        """对单篇文献进行分类（整体在线程池中执行，不阻塞事件循环）。"""
        settings = get_settings()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, self._classify_sync, document_text, settings
        )

    def _classify_sync(
        self, document_text: str, settings
    ) -> ClassificationResult:
        """同步分类逻辑，在线程池中运行。

        包含 RAG 检索 + LLM 调用，全部为同步阻塞操作，
        通过 classify() 中的 run_in_executor 在线程池中执行，
        不阻塞主事件循环，使批量并发真正生效。
        """
        try:
            # 截取文献前3000字符用于分类
            doc_excerpt = document_text[:3000]

            # 多角度检索分类规则
            # 第一轮：用文献原文直接检索
            rules_1 = self._vectorstore.retrieve(doc_excerpt, top_k=6)

            # 第二轮：提取关键词再检索（取标题和关键术语）
            keywords = self._extract_keywords(doc_excerpt)
            rules_2 = self._vectorstore.retrieve(keywords, top_k=4)

            # 合并去重
            all_rules = list(dict.fromkeys(rules_1 + rules_2))
            rules_text = "\n\n".join(
                f"[规则片段 {i+1}]\n{rule}"
                for i, rule in enumerate(all_rules)
            )

            # 构造分类 prompt
            prompt = CLASSIFICATION_PROMPT.format(
                document=doc_excerpt,
                rules=rules_text,
            )

            # 调用 LLM（已经在线程池中，直接同步调用）
            response = self._llm.invoke(prompt)
            output = response.content

        except Exception as e:
            return ClassificationResult(
                category_code="UNKNOWN",
                category_name="分类失败",
                confidence=0.0,
                reasoning=f"分类过程出错: {str(e)}",
                rule_references=[],
                low_confidence=True,
            )

        # 解析结果（可能是单个或多个分类，取第一个主要分类）
        results = self._parse_results(output, settings)
        if results:
            primary = results[0]
            # 如果有多个分类，附加到 reasoning
            if len(results) > 1:
                extra = "; ".join(
                    f"{r.category_code}({r.confidence:.0%})"
                    for r in results[1:]
                )
                primary.reasoning += f"\n\n其他相关分类: {extra}"
            return primary

        return ClassificationResult(
            category_code="UNKNOWN",
            category_name="需人工审核",
            confidence=0.1,
            reasoning=output,
            rule_references=[],
            low_confidence=True,
        )

    def _extract_keywords(self, text: str) -> str:
        """从文献中提取关键词用于检索。

        简单策略：取前200字符 + 换行后的关键词行。
        """
        lines = text.split("\n")
        title = lines[0][:100] if lines else text[:100]

        # 查找 Keywords 行
        keywords_line = ""
        for line in lines:
            lower = line.lower().strip()
            if lower.startswith("keyword") or lower.startswith("关键词"):
                keywords_line = line
                break

        if keywords_line:
            return f"{title} {keywords_line}"
        return title

    def _parse_results(
        self, output: str, settings
    ) -> list[ClassificationResult]:
        """解析 LLM 输出为结构化结果列表。

        LLM 可能输出单个 JSON 对象或 JSON 数组。
        """
        results = []

        # 尝试提取 JSON 数组
        array_match = re.search(r"\[[\s\S]*\]", output)
        if array_match:
            try:
                data_list = json.loads(array_match.group())
                if isinstance(data_list, list):
                    for data in data_list:
                        result = self._json_to_result(data, settings)
                        if result:
                            results.append(result)
                    if results:
                        return results
            except (json.JSONDecodeError, ValueError):
                pass

        # 尝试提取单个 JSON 对象
        obj_matches = re.findall(r"\{[\s\S]*?\}", output)
        for match in obj_matches:
            try:
                data = json.loads(match)
                result = self._json_to_result(data, settings)
                if result:
                    results.append(result)
            except (json.JSONDecodeError, ValueError):
                continue

        return results

    def _json_to_result(
        self, data: dict, settings
    ) -> ClassificationResult | None:
        """将单个 JSON dict 转换为 ClassificationResult。"""
        if not isinstance(data, dict):
            return None

        category_code = data.get("category_code", "")
        if not category_code or category_code == "UNKNOWN":
            return None

        confidence = 0.5
        try:
            confidence = float(data.get("confidence", 0.5))
        except (ValueError, TypeError):
            pass

        # 处理 rule_references 可能是字符串或列表
        refs = data.get("rule_references", [])
        if isinstance(refs, str):
            refs = [refs]

        return ClassificationResult(
            category_code=category_code,
            category_name=data.get("category_name", "未知"),
            confidence=confidence,
            reasoning=data.get("reasoning", ""),
            rule_references=refs,
            low_confidence=confidence < settings.low_confidence_threshold,
        )