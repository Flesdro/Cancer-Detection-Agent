"""Pydantic v2 数据模型：请求/响应的类型契约，FastAPI 自动据此生成 OpenAPI 文档与校验。"""
from __future__ import annotations
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


# ----------------------------- 通用 -----------------------------
class Health(BaseModel):
    status: str = "ok"
    mode: Literal["llm", "local"]
    ems_threshold: float
    version: str


class Sample(BaseModel):
    id: str
    title: str
    modality: str
    desc: str


class SampleList(BaseModel):
    samples: list[Sample]


class Step(BaseModel):
    k: str
    label: str
    detail: str


# ----------------------------- 诊断 -----------------------------
class SampleDiagnoseRequest(BaseModel):
    sample: Literal["ct", "pathology"]
    question: str = ""


class DiagnoseResponse(BaseModel):
    modality: str
    modality_label: str
    paper: str
    result: dict[str, Any]
    preview: str = Field(description="base64 PNG data URL")
    preview_slice: Optional[int] = None
    steps: list[Step]
    report: str
    source: str
    elapsed_ms: int
    agent_mode: Literal["llm", "local"]


# ----------------------------- 追问 -----------------------------
class ChatRequest(BaseModel):
    question: str
    context: dict[str, Any]


class ChatResponse(BaseModel):
    answer: str
    mode: Literal["llm", "local"]


class ErrorResponse(BaseModel):
    error: str
