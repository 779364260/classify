# 文献分类智能体

基于 LangChain + FastAPI 的文献自动分类服务，使用 RAG + ReAct Agent 根据分类规则文件对学术论文 PDF 进行分类。

## 功能

- 📄 上传 PDF 文献，自动提取文本并分类
- 📋 上传自然语言分类规则，自动构建向量索引
- 🔍 RAG 检索相关规则，Agent 推理分类结果
- 📊 输出分类标签、置信度和分类理由（可解释）
- 🔄 支持批量分类（并发控制）

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 填入你的 API Key
```

### 3. 启动服务

```bash
python -m app.main
# 或
uvicorn app.main:app --reload
```

### 4. 使用 API

```bash
# 上传分类规则
curl -X POST http://localhost:8000/rules/upload \
  -F "file=@classification_rules.txt"

# 查看规则状态
curl http://localhost:8000/rules/status

# 分类单篇文献
curl -X POST http://localhost:8000/classify \
  -F "file=@paper.pdf"

# 批量分类
curl -X POST http://localhost:8000/classify/batch \
  -F "files=@paper1.pdf" \
  -F "files=@paper2.pdf"
```

## 配置说明

| 环境变量 | 说明 | 默认值 |
|----------|------|--------|
| OPENAI_API_KEY | OpenAI API Key | sk-placeholder |
| OPENAI_BASE_URL | OpenAI 兼容 API 地址 | https://api.openai.com/v1 |
| OPENAI_MODEL | 使用的模型名称 | gpt-4o |
| OPENAI_EMBEDDING_MODEL | Embedding 模型名称 | text-embedding-3-small |
| OPENAI_EMBEDDING_BASE_URL | Embedding API 地址（可选） | - |

支持任意 OpenAI 兼容 API，只需修改 `OPENAI_BASE_URL` 即可切换到 DeepSeek、通义千问等。

## 测试

```bash
# 单元测试
pytest tests/ -v -k "not integration"

# 集成测试（需要 API Key）
OPENAI_API_KEY=sk-xxx pytest tests/ -v
```
