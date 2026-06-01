# app/main.py
import os

# 解决 FAISS + PyTorch OpenMP 库冲突
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from fastapi import FastAPI

from app.api.routes import router

app = FastAPI(
    title="文献分类智能体",
    description="基于 LangChain + RAG 的文献自动分类服务",
    version="0.1.0",
)

app.include_router(router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
