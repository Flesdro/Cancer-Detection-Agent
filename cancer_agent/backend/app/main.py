"""
OncoAgent · FastAPI 应用入口。

  - 分层架构：routers(接口) -> services(业务) -> core/(算法，复用既有模块)
  - 自动 OpenAPI 文档：启动后访问 /docs (Swagger) 或 /redoc
  - 生产可选：构建后的前端静态资源若存在则一并托管（单服务部署）

启动：
    cd cancer_agent
    ./.venv/bin/uvicorn backend.app.main:app --reload --port 8000
"""
from __future__ import annotations
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from .routers import health, diagnose, chat
from .services.diagnosis import ensure_samples

app = FastAPI(
    title="OncoAgent API",
    description="多模态肿瘤辅助诊断 Agent — 融合两篇深度学习论文的识别与诊断通路。",
    version="2.0.0",
)

# 开发期允许跨域（Vite dev server :5173 调用 :8000）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(diagnose.router)
app.include_router(chat.router)


@app.on_event("startup")
def _startup() -> None:
    ensure_samples()  # 预生成演示样本


# ---- 生产模式：托管构建后的前端（frontend/dist），开发期此目录不存在则跳过 ----
_DIST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "frontend", "dist")
_DIST = os.path.abspath(_DIST)
if os.path.isdir(_DIST):
    app.mount("/assets", StaticFiles(directory=os.path.join(_DIST, "assets")), name="assets")

    @app.get("/")
    def _index():
        return FileResponse(os.path.join(_DIST, "index.html"))

    @app.get("/{path:path}")
    def _spa(path: str):
        candidate = os.path.join(_DIST, path)
        if os.path.isfile(candidate):
            return FileResponse(candidate)
        return FileResponse(os.path.join(_DIST, "index.html"))  # SPA 回退
