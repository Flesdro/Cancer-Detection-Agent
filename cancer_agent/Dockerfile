# ============================================================
# OncoAgent · 多阶段构建：Node 构建前端 → Python 运行时托管全栈
# ============================================================

# ---- 阶段 1：构建 React 前端 ----
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- 阶段 2：Python 运行时（FastAPI + 算法通路 + 托管前端）----
FROM python:3.13-slim AS runtime
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# 仅先装依赖以利用层缓存
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# 拷贝后端 + 算法代码（.dockerignore 已排除 .venv/node_modules 等）
COPY . .
# 注入构建好的前端静态资源，由 FastAPI 单服务托管
COPY --from=web /web/dist ./frontend/dist

EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
