
"""Pydantic models for Skill Q&A Agent."""

from pydantic import BaseModel, Field
from typing import Optional


class SkillSchema(BaseModel):
    """A single skill entry."""
    id: str
    name: str
    description: str
    category: str = "Other"
    source: str = "official"   # "official" or "local"
    link: str = ""


class SearchRequest(BaseModel):
    """Search / Q&A request."""
    query: str = Field(..., min_length=1, description="Natural language query")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of results")


class SearchResult(BaseModel):
    """A single search result with score."""
    skill: SkillSchema
    score: float
    explanation: str = ""


class SearchResponse(BaseModel):
    """Response for search / Q&A."""
    query: str
    results: list[SearchResult]
    answer: str = ""   # LLM-generated summary/recommendation


class HealthResponse(BaseModel):
    status: str
    skill_count: int
    qdrant_ok: bool
