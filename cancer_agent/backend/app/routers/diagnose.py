"""诊断路由：内置样本(JSON) 与 上传文件(multipart) 两种入口。"""
from __future__ import annotations
import os
import time
import tempfile

from fastapi import APIRouter, UploadFile, File, Form, HTTPException

from ..schemas import SampleDiagnoseRequest, DiagnoseResponse
from ..services import diagnosis as dg
from ..services.chat import ANTHROPIC_API_KEY

router = APIRouter(tags=["diagnose"])


def _finalize(out: dict, source: str, t0: float) -> DiagnoseResponse:
    out["source"] = source
    out["elapsed_ms"] = int((time.time() - t0) * 1000)
    out["agent_mode"] = "llm" if ANTHROPIC_API_KEY else "local"
    return DiagnoseResponse(**out)


@router.post("/api/diagnose/sample", response_model=DiagnoseResponse, summary="对内置样本诊断")
def diagnose_sample(req: SampleDiagnoseRequest) -> DiagnoseResponse:
    t0 = time.time()
    paths = dg.ensure_samples()
    image_path = paths[req.sample]
    try:
        out = dg.run_diagnose(image_path, req.question)
    except dg.DiagnosisError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _finalize(out, f"内置样本 · {dg.SAMPLES[req.sample]['title']}", t0)


@router.post("/api/diagnose/upload", response_model=DiagnoseResponse, summary="对上传影像诊断")
async def diagnose_upload(file: UploadFile = File(...), question: str = Form("")) -> DiagnoseResponse:
    t0 = time.time()
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in dg.SUPPORTED_EXT:
        raise HTTPException(status_code=400,
                            detail=f"不支持的文件类型 {ext or '(无扩展名)'}，请上传 CT(.npy) 或病理图(.png/.jpg/.tif)。")
    data = await file.read()
    fd, image_path = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        out = dg.run_diagnose(image_path, question)
    except dg.DiagnosisError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        try:
            os.remove(image_path)
        except OSError:
            pass
    return _finalize(out, f"上传文件 · {file.filename}", t0)
