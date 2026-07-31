
"""FastAPI server for Skill Q&A Agent."""

import os
import sys
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from .models import SearchRequest, SearchResponse, HealthResponse, SkillSchema
from .rag import search_skills, recommend_skills
from .data_loader import import_skills, incremental_import, get_qdrant_client, COLLECTION_NAME


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: ensure skills are imported."""
    print("Starting Skill Q&A Agent...")
    try:
        count = import_skills()
        print(f"Qdrant ready: {count} skills loaded")
    except Exception as e:
        print(f"WARNING: Could not connect to Qdrant: {e}")
        print("Run 'docker run -p 6333:6333 qdrant/qdrant' to start Qdrant")
    yield


app = FastAPI(
    title="Skill Q&A Agent",
    description="AI-powered search & recommendation for 240+ Agent Skills",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# === API Routes ===

@app.get("/api/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    qdrant_ok = False
    count = 0
    try:
        client = get_qdrant_client()
        info = client.get_collection(COLLECTION_NAME)
        count = info.points_count
        qdrant_ok = True
    except Exception:
        pass
    return HealthResponse(status="ok", skill_count=count, qdrant_ok=qdrant_ok)


@app.post("/api/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    """Semantic search only - no LLM recommendation."""
    results = search_skills(req.query, req.top_k)
    return SearchResponse(
        query=req.query,
        results=results,
        answer=f"找到 {len(results)} 个匹配技能",
    )


@app.post("/api/recommend", response_model=SearchResponse)
async def recommend(req: SearchRequest):
    """Full RAG pipeline: search + LLM recommendation."""
    results, answer = recommend_skills(req.query, req.top_k)
    return SearchResponse(query=req.query, results=results, answer=answer)


@app.get("/api/skills", response_model=list[SkillSchema])
async def list_skills(category: str = "", source: str = "", limit: int = 50):
    """List all skills with optional filtering. Uses Qdrant scroll."""
    client = get_qdrant_client()
    try:
        records, _ = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
    except Exception:
        return []

    skills = []
    for r in records:
        s = SkillSchema(**r.payload)
        if category and s.category != category:
            continue
        if source and s.source != source:
            continue
        skills.append(s)
    return skills


@app.post("/api/skills/reimport")
async def reimport_skills():
    """增量重新导入技能数据。只处理新增/变更的 skill。"""
    try:
        result = incremental_import()
        return {"success": True, **result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reimport failed: {e}")


# === Static Frontend (if built) ===
STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend", "static")
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def root():
    """Redirect to API docs or frontend."""
    index_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "static", "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Skill Q&A Agent API", "docs": "/docs"}


if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("skill_agent.app:app", host=host, port=port, reload=True)
