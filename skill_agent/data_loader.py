
"""Load skill data into Qdrant for vector search."""

import json
import os
import re
import hashlib
from typing import Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels


DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
SKILLS_FILE = os.path.join(DATA_DIR, "unified_skills.json")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "skill_qa")


def load_skills_from_file(path: str = SKILLS_FILE) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_skill_text(skill: dict) -> str:
    parts = [
        f"名称: {skill['name']}",
        f"分类: {skill.get('category', 'Other')}",
        f"描述: {skill.get('description', '')}",
        f"来源: {skill.get('source', 'official')}",
    ]
    return "\n".join(parts)


# ---- Pure-stdlib embedding (hashing trick, zero dependencies) ----

_embedding_model = None


class HashEmbedder:
    """Simple embedding using hashing trick. Pure stdlib, zero install."""

    def __init__(self, dim: int = 512, ngram: int = 2):
        self.dim = dim
        self.ngram = ngram

    def _tokenize(self, text: str) -> list[str]:
        """Chinese-aware tokenizer: character bigrams + word chunks."""
        # Clean text
        text = re.sub(r'[^\w\s\u4e00-\u9fff]', ' ', text.lower())
        words = text.split()
        tokens = []
        for w in words:
            if re.search(r'[\u4e00-\u9fff]', w):
                # Chinese: character bigrams
                for i in range(len(w) - self.ngram + 1):
                    tokens.append(w[i:i + self.ngram])
            else:
                # English: keep as-is, also subwords
                tokens.append(w)
                for i in range(len(w) - self.ngram + 1):
                    tokens.append(w[i:i + self.ngram])
        return tokens

    def _hash_to_index(self, token: str) -> int:
        h = int(hashlib.md5(token.encode()).hexdigest(), 16)
        return h % self.dim

    def embed_query(self, text: str) -> list[float]:
        tokens = self._tokenize(text)
        vec = [0.0] * self.dim
        if not tokens:
            return vec
        for token in tokens:
            idx = self._hash_to_index(token)
            vec[idx] += 1.0
        # L2 normalize
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


def get_embedding_model():
    """Get embedding model. Cloud API first, pure-stdlib fallback."""
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model

    base_url = os.getenv("EMBEDDING_BASE_URL", "")
    if base_url and "{WorkspaceId}" not in base_url:
        try:
            from langchain_openai import OpenAIEmbeddings
            m = OpenAIEmbeddings(
                model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
                base_url=base_url,
                api_key=os.getenv("EMBEDDING_API_KEY", "***"),
            )
            m.embed_query("test")
            _embedding_model = m
            print("Using cloud embedding API")
            return _embedding_model
        except Exception as e:
            print(f"Cloud embedding unavailable: {e}")

    print("Using hash-based embedding (stdlib, no downloads needed)")
    _embedding_model = HashEmbedder(dim=512)
    return _embedding_model


def get_embedding_dim() -> int:
    return 512


# ---- Qdrant operations ----

def get_qdrant_client() -> QdrantClient:
    url = os.getenv("QDRANT_URL", "http://localhost:6333")
    api_key = os.getenv("QDRANT_API_KEY", None)
    if api_key:
        return QdrantClient(url=url, api_key=api_key)
    return QdrantClient(url=url)


def ensure_collection(client: QdrantClient) -> bool:
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in collections:
        dim = get_embedding_dim()
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=qmodels.VectorParams(
                size=dim,
                distance=qmodels.Distance.COSINE,
            ),
        )
        print(f"Created collection '{COLLECTION_NAME}' ({dim} dims)")
        return True
    return False


def _get_existing_ids(client: QdrantClient) -> set[str]:
    """Retrieve all existing skill IDs from Qdrant."""
    ids = set()
    offset = None
    while True:
        records, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            with_payload=["id"],
            with_vectors=False,
            offset=offset,
        )
        for r in records:
            if r.payload and "id" in r.payload:
                ids.add(r.payload["id"])
        if next_offset is None:
            break
        offset = next_offset
    return ids


def incremental_import(skills_file: Optional[str] = None, batch_size: int = 50) -> dict:
    """Incremental import: only upsert new or changed skills.

    Returns {"added": N, "updated": N, "skipped": N, "total": N}
    """
    if skills_file is None:
        skills_file = SKILLS_FILE

    skills = load_skills_from_file(skills_file)
    if not skills:
        return {"added": 0, "updated": 0, "skipped": 0, "total": 0}

    client = get_qdrant_client()
    embedder = get_embedding_model()
    ensure_collection(client)

    existing_ids = _get_existing_ids(client)
    print(f"Existing skills in Qdrant: {len(existing_ids)}, file has: {len(skills)}")

    # Find new skills
    new_skills = [(i, s) for i, s in enumerate(skills) if s["id"] not in existing_ids]
    skipped = len(skills) - len(new_skills)

    if not new_skills:
        print(f"No new skills. Skipped {skipped} existing.")
        return {"added": 0, "updated": 0, "skipped": skipped, "total": len(skills)}

    print(f"Importing {len(new_skills)} new skills (skipping {skipped} existing)...")

    for start in range(0, len(new_skills), batch_size):
        batch = new_skills[start:start + batch_size]
        texts = [build_skill_text(s) for _, s in batch]
        vectors = embedder.embed_documents(texts)

        points = [
            qmodels.PointStruct(id=idx, vector=v, payload=s)
            for (idx, s), v in zip(batch, vectors)
        ]
        client.upsert(collection_name=COLLECTION_NAME, points=points)
        print(f"  {min(start + batch_size, len(new_skills))}/{len(new_skills)}")

    result = {"added": len(new_skills), "updated": 0, "skipped": skipped, "total": len(skills)}
    print(f"Done: +{result['added']} added, {result['skipped']} skipped, {result['total']} total")
    return result


def import_skills(skills_file: Optional[str] = None, batch_size: int = 50) -> int:
    """Full import (uses incremental logic). Returns total skill count."""
    result = incremental_import(skills_file, batch_size)
    return result["total"]


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    import_skills()
