
"""LangChain RAG chain for Skill Q&A Agent."""

import os
from typing import Optional

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from .data_loader import (
    get_qdrant_client,
    get_embedding_model,
    build_skill_text,
    COLLECTION_NAME,
)
from .models import SearchResult, SkillSchema


# ---- Query Rewriting ----

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """你是一个搜索查询改写助手。将用户的口语化需求改写为适合向量搜索的关键词组合。
规则：
1. 中英文混合（英文术语保留原文）
2. 提取核心名词和动词，去掉废话
3. 添加同义词和相关词（如 "PPT" → 也加 "slides 演示文稿"）
4. 只输出改写后的关键词，不要解释，不要标点
5. 控制在 10-20 个词"""),
    ("user", "用户需求: {query}\n\n改写后的搜索关键词:"),
])

REWRITE_CACHE: dict[str, str] = {}   # simple in-memory cache


def rewrite_query(query: str) -> str:
    """Use LLM to rewrite user query into keyword-dense search terms."""
    if query in REWRITE_CACHE:
        return REWRITE_CACHE[query]

    try:
        llm = get_llm()
        chain = REWRITE_PROMPT | llm | StrOutputParser()
        rewritten = chain.invoke({"query": query})
        rewritten = rewritten.strip().strip('"').strip("'")
        REWRITE_CACHE[query] = rewritten
        return rewritten
    except Exception:
        # LLM unavailable -> use query as-is
        return query


# ---- LLM Recommendation ----

SYSTEM_PROMPT = """你是一个 AI Agent 技能推荐助手。你的知识库包含了 200+ 个来自顶级团队（Anthropic、微软、Vercel、Stripe 等）的 Agent Skill，以及社区贡献的中文技能。

用户会描述他们的需求，你需要：
1. 理解用户的真实需求
2. 从检索到的技能中推荐最匹配的 1-5 个
3. 用简洁的中文解释每个技能的用途和推荐理由
4. 如果检索结果不理想，诚实告诉用户并建议更具体的关键词

按以下格式输出：
## 推荐技能
1. **技能名称** - 简要说明（推荐理由）
2. ...

## 使用建议
（一句话总结如何使用这些技能）
"""

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("user", "用户需求: {query}\n\n检索到的相关技能:\n{context}\n\n请推荐最匹配的技能并给出建议。"),
])


def build_context(results: list[SearchResult]) -> str:
    """Build context string from search results."""
    lines = []
    for i, r in enumerate(results, 1):
        s = r.skill
        lines.append(f"{i}. [{s.name}] (分类: {s.category}, 来源: {s.source})")
        lines.append(f"   描述: {s.description}")
        lines.append(f"   相似度: {r.score:.2f}")
        lines.append("")
    return "\n".join(lines)


def get_llm() -> ChatOpenAI:
    """Create ChatOpenAI client."""
    return ChatOpenAI(
        model=os.getenv("LLM_MODEL", "deepseek-chat"),
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1"),
        api_key=os.getenv("LLM_API_KEY", "***"),
        temperature=0.1,   # low temp for rewrite/search tasks
    )


def search_skills(query: str, top_k: int = 5) -> list[SearchResult]:
    """Search skills by semantic similarity. Pure retrieval, no LLM.

    Query is rewritten before embedding for better keyword coverage.
    """
    client = get_qdrant_client()
    embedder = get_embedding_model()

    # ---- Query Rewrite (新增) ----
    rewritten = rewrite_query(query)
    # ---- 用改写后的 query 做向量检索 ----
    query_vec = embedder.embed_query(rewritten)

    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vec,
        limit=top_k,
        score_threshold=float(os.getenv("SIMILARITY_THRESHOLD", "0.3")),
    ).points

    results = []
    for hit in hits:
        skill = SkillSchema(**hit.payload)
        results.append(SearchResult(
            skill=skill,
            score=round(hit.score, 4),
            explanation="",
        ))
    return results


def recommend_skills(query: str, top_k: int = 5) -> tuple[list[SearchResult], str]:
    """Search skills and generate LLM recommendation. Returns (results, answer)."""
    results = search_skills(query, top_k)

    if not results:
        return results, "未找到匹配的技能。请尝试更具体的关键词，例如：'Python 测试' 或 'React 前端设计'。"

    llm = get_llm()
    context = build_context(results)
    chain = PROMPT_TEMPLATE | llm | StrOutputParser()

    answer = chain.invoke({"query": query, "context": context})
    return results, answer


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    
    q = "我需要一个自动生成PPT的技能"
    results, answer = recommend_skills(q)
    print(f"Query: {q}")
    print(f"Found {len(results)} results")
    print(f"\nAnswer:\n{answer}")
