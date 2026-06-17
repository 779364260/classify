# app/agent/classifier.py
import json
import logging
import re
import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

from langchain_openai import ChatOpenAI

from app.agent.prompts import CLASSIFICATION_PROMPT
from app.config import get_settings
from app.models.schemas import ClassificationResult, LabelItem
from app.rag.vectorstore import RuleVectorStore

logger = logging.getLogger(__name__)

# 独立线程池：避免 LLM 阻塞调用占满 uvicorn 默认线程池
_classifier_pool = ThreadPoolExecutor(max_workers=10, thread_name_prefix="classifier")


class DocumentClassifier:
    """文献分类智能体。

    使用 RAG 检索分类规则 + LLM 直接推理，对文献进行分类。
    支持多角度检索和多层分类结果。
    支持多标签输出：一篇文献可同时归属多个分类。
    采用多段采样策略覆盖全文，避免遗漏后半部分的技术点。
    """

    def __init__(self, llm: ChatOpenAI, vectorstore: RuleVectorStore):
        if not vectorstore.is_loaded:
            raise ValueError("分类规则未加载，请先上传分类规则文件")

        self._llm = llm
        self._vectorstore = vectorstore

    async def classify(self, document_text: str) -> ClassificationResult:
        """对单篇文献进行分类（在独立线程池中执行，不阻塞事件循环）。"""
        settings = get_settings()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _classifier_pool, self._classify_sync, document_text, settings
        )

    def _classify_sync(
        self, document_text: str, settings
    ) -> ClassificationResult:
        """同步分类逻辑，在线程池中运行。"""
        t0 = time.monotonic()
        try:
            # 多段采样：覆盖全文技术点，避免仅取前3000字遗漏后半部分
            doc_excerpt = self._extract_doc_excerpt(document_text, settings)
            excerpt_len = len(doc_excerpt)
            total_len = len(document_text)
            logger.info(
                "开始分类 | 全文 %d 字 | 采样 %d 字 | 文献前200字: %s",
                total_len, excerpt_len,
                doc_excerpt[:200].replace("\n", " "),
            )

            # 多角度检索分类规则
            # 第一轮：用采样文本直接检索
            t1 = time.monotonic()
            rules_1 = self._vectorstore.retrieve(doc_excerpt, top_k=6)
            logger.info("RAG 检索第1轮 | 耗时 %.2fs | 命中 %d 条规则", time.monotonic() - t1, len(rules_1))

            # 第二轮：提取关键词再检索（取标题和关键术语）
            t2 = time.monotonic()
            keywords = self._extract_keywords(document_text)
            rules_2 = self._vectorstore.retrieve(keywords, top_k=4)
            logger.info("RAG 检索第2轮 | 关键词: %s | 耗时 %.2fs | 命中 %d 条规则", keywords[:60], time.monotonic() - t2, len(rules_2))

            # 第三轮：用尾部文本检索（覆盖文献后半部分可能涉及的 Fab 方向）
            tail_excerpt = document_text[-1500:] if len(document_text) > 4500 else ""
            if tail_excerpt:
                t2b = time.monotonic()
                rules_3 = self._vectorstore.retrieve(tail_excerpt, top_k=4)
                logger.info("RAG 检索第3轮(尾部) | 耗时 %.2fs | 命中 %d 条规则", time.monotonic() - t2b, len(rules_3))
            else:
                rules_3 = []

            # 合并去重
            all_rules = list(dict.fromkeys(rules_1 + rules_2 + rules_3))
            rules_text = "\n\n".join(
                f"[规则片段 {i+1}]\n{rule}"
                for i, rule in enumerate(all_rules)
            )
            logger.info("RAG 合并去重 | 共 %d 条规则片段", len(all_rules))

            # 构造分类 prompt
            prompt = CLASSIFICATION_PROMPT.format(
                document=doc_excerpt,
                rules=rules_text,
            )
            prompt_chars = len(prompt)
            logger.info("构造 Prompt | %d 字符", prompt_chars)
            logger.debug("Prompt 内容:\n%s", prompt[:2000])

            # 调用 LLM（已在线程池中，直接同步调用）
            # 区分可重试错误（网络超时、rate limit）和不可重试错误（API返回无效JSON）
            t3 = time.monotonic()
            max_retries = 2
            output = None
            for attempt in range(max_retries + 1):
                try:
                    response = self._llm.invoke(prompt)
                    output = response.content
                    if output and output.strip():
                        break
                    # 空输出视为API异常，重试
                    logger.warning("LLM 返回空输出 (第 %d 次)", attempt + 1)
                    output = None
                except json.JSONDecodeError as decode_err:
                    # API返回无效JSON：不可重试，直接降级
                    logger.error("LLM API返回无效JSON (不可重试): %s", str(decode_err)[:200])
                    output = None
                    break
                except Exception as llm_err:
                    err_type = type(llm_err).__name__
                    # 可重试：网络超时、rate limit、连接错误等
                    if attempt < max_retries:
                        logger.warning(
                            "LLM 调用失败 (%s, 第 %d 次), %ds 后重试: %s",
                            err_type, attempt + 1, 10, str(llm_err)[:200],
                        )
                        import time as _time
                        _time.sleep(10)
                    else:
                        logger.error("LLM 调用失败 (%s), 已重试 %d 次: %s", err_type, max_retries, str(llm_err)[:200])
                        output = None
                        break

            llm_elapsed = time.monotonic() - t3
            if output is None:
                # LLM调用全部失败或返回无效JSON，直接降级
                logger.warning("LLM 未返回有效输出 | 耗时 %.2fs | 降级为UNKNOWN", llm_elapsed)
                result = ClassificationResult(
                    category_code="UNKNOWN",
                    category_name="LLM调用失败",
                    confidence=0.0,
                    reasoning="LLM未返回有效输出（API返回无效JSON或网络错误）",
                    rule_references=[],
                    low_confidence=True,
                )
                result.sync_compatibility_fields()
                return result
            logger.info("LLM 响应 | 耗时 %.2fs | 输出 %d 字符", llm_elapsed, len(output))
            logger.debug("LLM 原始输出:\n%s", output)

        except Exception as e:
            logger.error("分类过程异常: %s", e, exc_info=True)
            result = ClassificationResult(
                category_code="UNKNOWN",
                category_name="分类失败",
                confidence=0.0,
                reasoning=f"分类过程出错: {str(e)}",
                rule_references=[],
                low_confidence=True,
            )
            result.sync_compatibility_fields()
            return result

        # 解析结果：构建多标签 ClassificationResult
        label_items = self._parse_labels(output, settings)
        total_elapsed = time.monotonic() - t0

        if label_items:
            result = ClassificationResult(labels=label_items)
            result.sync_compatibility_fields()

            logger.info(
                "分类完成 | 耗时 %.2fs (LLM %.2fs) | 标签数 %d | 主分类 %s (%.0f%%)",
                total_elapsed, llm_elapsed, len(label_items),
                result.category_code, result.confidence * 100,
            )
            if len(label_items) > 1:
                extra = "; ".join(
                    f"{lb.category_code}({lb.confidence:.0%})"
                    for lb in label_items[1:]
                )
                logger.info("多标签结果 | 主: %s | 其他: %s", result.category_code, extra)
            return result

        logger.warning("分类结果解析失败 | LLM 输出无法解析 | 耗时 %.2fs | 输出前200字: %s", total_elapsed, output[:200])
        result = ClassificationResult(
            category_code="UNKNOWN",
            category_name="需人工审核",
            confidence=0.1,
            reasoning=output,
            rule_references=[],
            low_confidence=True,
        )
        result.sync_compatibility_fields()
        return result

    def _extract_doc_excerpt(self, text: str, settings) -> str:
        """多段采样策略：从全文提取分类用的代表性文本。

        策略：头部(标题+摘要) + 中部关键段落 + 尾部(结论+讨论)
        确保覆盖文献后半部分可能涉及的 Wafer House 或 Fab 技术点。

        总提取长度由 config.classification_excerpt_length 控制（默认6000字符）。
        """
        max_len = settings.classification_excerpt_length
        total_len = len(text)

        # 短文本直接返回全部
        if total_len <= max_len:
            return text

        # 采样比例：头部40% + 中部20% + 尾部40%
        head_len = int(max_len * 0.4)
        mid_len = int(max_len * 0.2)
        tail_len = max_len - head_len - mid_len

        head = text[:head_len]

        # 中部：取全文中间位置的一段
        mid_start = (total_len // 2) - (mid_len // 2)
        mid = text[mid_start:mid_start + mid_len]

        # 尾部：取全文末尾
        tail = text[-tail_len:]

        # 用标记分隔各段，让 LLM 知晓这是采样文本
        excerpt = (
            f"[文献开头部分]\n{head}\n\n"
            f"[文献中间部分]\n{mid}\n\n"
            f"[文献结尾部分]\n{tail}"
        )
        return excerpt

    def _extract_keywords(self, text: str) -> str:
        """从文献全文提取关键词用于检索。

        策略：取标题 + 关键词行 + 尾部关键术语。
        """
        lines = text.split("\n")
        title = lines[0][:100] if lines else text[:100]

        # 查找 Keywords 行
        keywords_line = ""
        for line in lines[:50]:  # 关键词行通常在前50行
            lower = line.lower().strip()
            if lower.startswith("keyword") or lower.startswith("关键词"):
                keywords_line = line
                break

        # 提取尾部关键术语：文献结论部分常提及核心发现
        tail_words = ""
        if len(text) > 3000:
            tail_text = text[-1500:]
            # 取尾部非空行中的关键短句
            tail_lines = [l.strip() for l in tail_text.split("\n") if l.strip() and len(l.strip()) > 20]
            if tail_lines:
                tail_words = " ".join(tail_lines[:3])[:300]

        parts = [title]
        if keywords_line:
            parts.append(keywords_line)
        if tail_words:
            parts.append(tail_words)

        return " ".join(parts)

    def _parse_labels(
        self, output: str, settings
    ) -> list[LabelItem]:
        """解析 LLM 输出为 LabelItem 列表。"""
        labels = []

        # 尝试提取 JSON 数组
        array_match = re.search(r"\[[\s\S]*\]", output)
        if array_match:
            try:
                data_list = json.loads(array_match.group())
                if isinstance(data_list, list):
                    for data in data_list:
                        label = self._json_to_label(data, settings)
                        if label:
                            labels.append(label)
                    if labels:
                        return labels
            except (json.JSONDecodeError, ValueError):
                pass

        # 尝试提取单个 JSON 对象
        obj_matches = re.findall(r"\{[\s\S]*?\}", output)
        for match in obj_matches:
            try:
                data = json.loads(match)
                label = self._json_to_label(data, settings)
                if label:
                    labels.append(label)
            except (json.JSONDecodeError, ValueError):
                continue

        return labels

    def _json_to_label(
        self, data: dict, settings
    ) -> LabelItem | None:
        """将单个 JSON dict 转换为 LabelItem。"""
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

        refs = data.get("rule_references", [])
        if isinstance(refs, str):
            refs = [refs]

        return LabelItem(
            category_code=category_code,
            category_name=data.get("category_name", "未知"),
            confidence=confidence,
            reasoning=data.get("reasoning", ""),
            rule_references=refs,
            low_confidence=confidence < settings.low_confidence_threshold,
        )

    # 保留旧方法以兼容外部依赖
    def _parse_results(
        self, output: str, settings
    ) -> list[ClassificationResult]:
        """解析 LLM 输出为 ClassificationResult 列表（兼容旧接口）。"""
        label_items = self._parse_labels(output, settings)
        results = []
        for lb in label_items:
            cr = ClassificationResult(
                category_code=lb.category_code,
                category_name=lb.category_name,
                confidence=lb.confidence,
                reasoning=lb.reasoning,
                rule_references=lb.rule_references,
                low_confidence=lb.low_confidence,
                labels=[lb],
            )
            cr.sync_compatibility_fields()
            results.append(cr)
        return results
