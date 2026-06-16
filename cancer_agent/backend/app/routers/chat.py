"""追问路由：基于诊断结果的多轮问答。"""
from __future__ import annotations
from fastapi import APIRouter, HTTPException

from ..schemas import ChatRequest, ChatResponse
from ..services.chat import answer_question

router = APIRouter(tags=["chat"])


@router.post("/api/chat", response_model=ChatResponse, summary="对诊断结果追问")
def chat(req: ChatRequest) -> ChatResponse:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="问题为空")
    return ChatResponse(**answer_question(req.question.strip(), req.context))
