"""FastAPI application for Enterprise Fin-ChatBI v2 (REST + SSE + MCP + Flywheel + Web Workbench)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from app.models import AuditRecord, ChatRequest, ChatResponse, FeedbackRecord
from app.orchestration.pipeline import FinChatBIPipeline

app = FastAPI(
    title="Fin-ChatBI v2 Enterprise Financial Intelligent Data QA",
    version="2.0.0",
    description=(
        "JoinGraph Anti-Fanout Semantic Layer + JSON-RPC 2.0 MCP Server + "
        "Recursive SQL AST Guard (Dynamic PII Masking & Cost Guard) + "
        "StateGraph Data Agent (Adtributor / LMDI / Z-Score) + Durable LLMOps Flywheel"
    ),
)

pipeline = FinChatBIPipeline()
WEB_HTML_PATH = Path(__file__).resolve().parents[1] / "web" / "index.html"


class BatchRotateRequest(BaseModel):
    batch_id: str


@app.get("/", response_class=HTMLResponse)
def web_workbench() -> HTMLResponse:
    if WEB_HTML_PATH.exists():
        return HTMLResponse(WEB_HTML_PATH.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>Fin-ChatBI API is running. Visit /docs</h1>")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "version": "2.0.0",
        "batch_id": pipeline.batch_id,
        "registered_metrics": list(pipeline.hub.metrics.keys()),
        "l1_mcp_tools": list(pipeline.l1_engine.tools.keys()),
        "llm_live_mode": pipeline.llm.is_live_llm,
    }


@app.get("/api/v1/mcp/tools")
def list_mcp_tools(compact: bool = False) -> Dict[str, Any]:
    return pipeline.l1_engine.mcp_server.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": "list-1", "method": "tools/list", "params": {"compact": compact}}
    )


@app.get("/api/v1/metrics/summary")
def observability_summary() -> Dict[str, Any]:
    return pipeline.get_observability_summary()


@app.post("/api/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    return pipeline.ask(req)


@app.post("/api/v1/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    def event_gen():
        for chunk in pipeline.ask_stream(req):
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/api/v1/batch/rotate")
def rotate_batch(body: BatchRotateRequest) -> Dict[str, str]:
    pipeline.rotate_batch(body.batch_id)
    return {"status": "rotated", "batch_id": pipeline.batch_id}


@app.post("/api/v1/feedback")
def submit_feedback(fb: FeedbackRecord) -> Dict[str, Any]:
    return pipeline.submit_feedback(fb)


@app.get("/api/v1/flywheel")
def list_flywheel(status: Optional[str] = None) -> List[Dict[str, Any]]:
    return pipeline.meta_store.list_flywheel_items(status=status)


@app.post("/api/v1/flywheel/{item_id}/approve")
def approve_flywheel_item(item_id: str) -> Dict[str, Any]:
    try:
        return pipeline.approve_flywheel(item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/audit", response_model=List[AuditRecord])
def list_audit_logs(limit: int = 50) -> List[AuditRecord]:
    return pipeline.meta_store.list_audits(limit=limit)
