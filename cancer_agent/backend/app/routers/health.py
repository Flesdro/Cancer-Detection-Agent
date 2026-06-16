"""健康检查与样本列表路由。"""
from __future__ import annotations
from fastapi import APIRouter

from ..schemas import Health, SampleList
from ..services.diagnosis import SAMPLES, EMS_THRESHOLD
from ..services.chat import ANTHROPIC_API_KEY

router = APIRouter(tags=["meta"])
VERSION = "2.0.0"


@router.get("/api/health", response_model=Health, summary="服务状态与运行模式")
def health() -> Health:
    return Health(mode="llm" if ANTHROPIC_API_KEY else "local",
                  ems_threshold=EMS_THRESHOLD, version=VERSION)


@router.get("/api/samples", response_model=SampleList, summary="内置演示样本列表")
def samples() -> SampleList:
    return SampleList(samples=list(SAMPLES.values()))
