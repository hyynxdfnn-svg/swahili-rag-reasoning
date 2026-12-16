# -*- coding: utf-8 -*-
"""KilimoRAG 后端服务（FastAPI）。

启动：python backend/app.py   或   uvicorn backend.app:app --host 127.0.0.1 --port 8000
接口：
  GET  /api/health
  GET  /api/stats
  GET  /api/examples
  POST /api/query   {"query": "...", "method": "full", "top_k": 8}
  GET  /api/entity/{entity_id}
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.pipeline import METHODS, SwahiliRAG

app = FastAPI(title="KilimoRAG API", description="面向斯瓦希里语的检索增强推理系统", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)
rag = SwahiliRAG()


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=300, description="斯瓦希里语（或中英混合）农业问句")
    method: str = Field("full", description="bm25_rag | astar | mcts | hybrid | full")
    top_k: int = Field(8, ge=1, le=12)


@app.get("/api/health")
def health():
    return {"status": "ok", "calibrator": rag.calibrator is not None, "methods": list(METHODS.keys())}


@app.get("/api/stats")
def stats():
    kg_stats = rag.kg.stats()
    return {
        "kg": kg_stats,
        "methods": [{"id": k, "name": v} for k, v in METHODS.items()],
        "config": {
            "mcts_simulations": rag.cfg.mcts_simulations,
            "mcts_c": rag.cfg.mcts_c,
            "astar_top_k": rag.cfg.astar_top_k,
            "documents": len(rag.retriever.docs),
            "calibrator_features": 15,
        },
        "types": rag.kg.types,
    }


@app.get("/api/examples")
def examples():
    # 每类问句各取一条，覆盖 1~3 跳推理
    return {"examples": rag.examples[:8]}


@app.post("/api/query")
def query(req: QueryRequest):
    q = req.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="query 不能为空")
    if req.method not in METHODS:
        raise HTTPException(status_code=400, detail=f"未知方法：{req.method}")
    try:
        result = rag.answer(q, method=req.method, top_k=req.top_k)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"推理失败：{exc}") from exc
    return result


@app.get("/api/entity/{entity_id}")
def entity(entity_id: str):
    if entity_id not in rag.kg.entities:
        raise HTTPException(status_code=404, detail="实体不存在")
    e = rag.kg.entities[entity_id]
    out = [{"pred": p, "pred_sw": rag.kg.relations[p]["sw"], "tail": t, "tail_sw": rag.kg.sw(t)} for p, t in rag.kg.out_edges.get(entity_id, [])]
    inc = [{"pred": p, "pred_sw": rag.kg.relations[p]["sw"], "head": h, "head_sw": rag.kg.sw(h)} for h, p in rag.kg.in_edges.get(entity_id, [])]
    return {"entity": e, "out": out, "in": inc}


# 静态前端（必须放在 API 路由之后）
FRONTEND = os.path.join(ROOT, "frontend")
if os.path.isdir(FRONTEND):
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app:app", host="127.0.0.1", port=8000, reload=False)
