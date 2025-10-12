
# This is the main file for the FastAPI application, implementing the persistent memory client.
# This version uses Ollama for embeddings and Ontop for graph virtualization.

import os
from typing import List, Dict, Optional
import asyncio
import uuid
import json
from datetime import datetime

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import (
    text,
    select,
    delete,
    update,
    Column,
    String,
    Text,
    UUID,
    DateTime,
    func
)
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from pgvector.sqlalchemy import Vector
import httpx # A modern, async-friendly HTTP client library
from dotenv import load_dotenv
from string import Template
from datetime import datetime, timezone

# Load environment variables from .env file
load_dotenv()

# --- Configuration ---
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://user:password@localhost/memory_db")
ONTOP_ENDPOINT_URL = os.getenv("ONTOP_ENDPOINT_URL", "http://localhost:8080/sparql")
OLLAMA_ENDPOINT_URL = os.getenv("OLLAMA_ENDPOINT_URL", "http://localhost:11434")
EMBEDDING_MODEL_NAME = "nomic-embed-text:latest"

# --- Database Setup (pgvector) ---
# SQLAlchemy Base and Session
Base = declarative_base()
async_engine = create_async_engine(
    DATABASE_URL,
    echo=True,
    future=True,
)
AsyncSessionLocal = sessionmaker(
    async_engine, expire_on_commit=False, class_=AsyncSession
)

# Define the EpisodicMemoryItem table
class EpisodicMemoryItem(Base):
    __tablename__ = "episodic_memory_items"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String, index=True, nullable=False)
    text_content = Column(Text, nullable=False)
    embedding = Column(Vector(768), nullable=False)  # Nomic embedding dimension
    created_at = Column(DateTime, server_default=func.now(), nullable=False)

# Define the SemanticMemoryItem table
class SemanticMemoryItem(Base):
    __tablename__ = "semantic_memory_items"
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(String, index=True, nullable=False)
    text_content = Column(Text, nullable=False)
    embedding = Column(Vector(768), nullable=False)  # Nomic embedding dimension
    created_at = Column(DateTime, server_default=func.now(), nullable=False)

# Function to initialize the database
async def init_db():
    """Initializes the PostgreSQL database with the pgvector extension and the necessary tables."""
    async with async_engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
        print("Database initialized and tables created.")

# --- Embedding Function ---
async def get_ollama_embedding(text: str) -> List[float]:
    """Generates an embedding using the Ollama service."""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{OLLAMA_ENDPOINT_URL}/api/embeddings",
                json={
                    "model": EMBEDDING_MODEL_NAME,
                    "prompt": text
                },
            )
            response.raise_for_status()
            return response.json()["embedding"]
    except httpx.HTTPStatusError as e:
        raise HTTPException(
            status_code=e.response.status_code,
            detail=f"Ollama embedding failed: {e.response.text}",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred with Ollama: {str(e)}")

# --- FastAPI App and Models ---
app = FastAPI()

class AddMemoryRequest(BaseModel):
    user_id: str
    text_content: str

class MemorySearchRequest(BaseModel):
    user_id: str
    query: str
    limit: int = 10

class MemoryTimeSearchRequest(BaseModel):
    user_id: str
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    limit: int = 10

class MemoryResponse(BaseModel):
    id: uuid.UUID
    text_content: str
    score: Optional[float] = None
    created_at: datetime

class UpdateMemoryRequest(BaseModel):
    memory_id: uuid.UUID
    user_id: str
    new_text_content: str

class SparqlTimeSearchRequest(BaseModel):
    user_id: str
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None

# --- API Endpoints for Episodic Memory ---
@app.on_event("startup")
async def startup_event():
    """Initializes the database on application startup."""
    print("Starting up and initializing database...")
    await init_db()

@app.post("/episodic_memory/add", response_model=MemoryResponse)
async def add_episodic_memory(request: AddMemoryRequest):
    """Adds a new episodic memory to the relational database."""
    try:
        embedding = await get_ollama_embedding(request.text_content)
        new_memory = EpisodicMemoryItem(
            user_id=request.user_id,
            text_content=request.text_content,
            embedding=embedding,
        )
        async with AsyncSessionLocal() as session:
            session.add(new_memory)
            await session.commit()
            await session.refresh(new_memory)
        return MemoryResponse(id=new_memory.id, text_content=new_memory.text_content, created_at=new_memory.created_at, score=1.0)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.put("/episodic_memory/update", response_model=MemoryResponse)
async def update_episodic_memory(request: UpdateMemoryRequest):
    """Updates an existing episodic memory in the relational database."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(EpisodicMemoryItem).where(
                EpisodicMemoryItem.id == request.memory_id, EpisodicMemoryItem.user_id == request.user_id
            )
        )
        existing_memory = result.scalar_one_or_none()
        if not existing_memory:
            raise HTTPException(status_code=404, detail="Episodic memory not found for this user.")

        new_embedding = await get_ollama_embedding(request.new_text_content)
        await session.execute(
            update(EpisodicMemoryItem)
            .where(EpisodicMemoryItem.id == request.memory_id)
            .values(
                text_content=request.new_text_content,
                embedding=new_embedding,
            )
        )
        await session.commit()
        await session.refresh(existing_memory)

        return MemoryResponse(
            id=request.memory_id,
            text_content=request.new_text_content,
            created_at=existing_memory.created_at,
            score=1.0
        )

@app.delete("/episodic_memory/remove/{user_id}/{memory_id}")
async def remove_episodic_memory(user_id: str, memory_id: uuid.UUID):
    """Removes an episodic memory from the relational database."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            delete(EpisodicMemoryItem).where(
                EpisodicMemoryItem.id == memory_id, EpisodicMemoryItem.user_id == user_id
            )
        )
        if result.rowcount == 0:
            raise HTTPException(status_code=404, detail="Episodic memory not found for this user.")
        await session.commit()

    return {"message": "Episodic memory removed successfully."}

@app.delete("/episodic_memory/purge/{user_id}")
async def purge_user_episodic_memories(user_id: str):
    """Removes all episodic memories for a specific user."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            delete(EpisodicMemoryItem).where(EpisodicMemoryItem.user_id == user_id)
        )
        deleted_count = result.rowcount
        await session.commit()

    if deleted_count == 0:
        return {"message": f"No episodic memories found for user {user_id}."}
    
    return {"message": f"Successfully purged {deleted_count} episodic memories for user {user_id}."}

# --- API Endpoints for Semantic Memory ---
@app.post("/semantic_memory/add", response_model=MemoryResponse)
async def add_semantic_memory(request: AddMemoryRequest):
    """Adds a new semantic memory to the relational database."""
    try:
        embedding = await get_ollama_embedding(request.text_content)
        new_memory = SemanticMemoryItem(
            user_id=request.user_id,
            text_content=request.text_content,
            embedding=embedding,
        )
        async with AsyncSessionLocal() as session:
            session.add(new_memory)
            await session.commit()
            await session.refresh(new_memory)
        return MemoryResponse(id=new_memory.id, text_content=new_memory.text_content, created_at=new_memory.created_at, score=1.0)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/semantic_memory/search", response_model=List[MemoryResponse])
async def search_semantic_memory(request: MemorySearchRequest):
    """Performs a semantic search on semantic memory items for a given user."""
    query_embedding = await get_ollama_embedding(request.query)

    async with AsyncSessionLocal() as session:
        stmt = (
            select(
                SemanticMemoryItem.id,
                SemanticMemoryItem.text_content,
                SemanticMemoryItem.created_at,
                SemanticMemoryItem.embedding.cosine_distance(query_embedding).label("score"),
            )
            .where(SemanticMemoryItem.user_id == request.user_id)
            .order_by("score")
            .limit(request.limit)
        )

        result = await session.execute(stmt)
        rows = result.all()

    return [
        MemoryResponse(
            id=row.id,
            text_content=row.text_content,
            created_at=row.created_at,
            score=row.score,
        )
        for row in rows
    ]

@app.delete("/semantic_memory/purge/{user_id}")
async def purge_user_semantic_memories(user_id: str):
    """Removes all semantic memories for a specific user."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            delete(SemanticMemoryItem).where(SemanticMemoryItem.user_id == user_id)
        )
        deleted_count = result.rowcount
        await session.commit()

    if deleted_count == 0:
        return {"message": f"No semantic memories found for user {user_id}."}
    
    return {"message": f"Successfully purged {deleted_count} semantic memories for user {user_id}."}

# --- Search Endpoints ---
@app.post("/search/keyword", response_model=List[MemoryResponse])
async def keyword_search(request: MemorySearchRequest):
    """Performs a keyword search on episodic memory items for a given user."""
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(EpisodicMemoryItem)
            .where(
                EpisodicMemoryItem.user_id == request.user_id,
                EpisodicMemoryItem.text_content.ilike(f"%{request.query}%"),
            )
            .limit(request.limit)
        )
        memories = result.scalars().all()
        return [MemoryResponse(id=m.id, text_content=m.text_content, created_at=m.created_at, score=None) for m in memories]

@app.post("/search/similarity", response_model=List[MemoryResponse])
async def similarity_search(request: MemorySearchRequest):
    """Performs a semantic similarity search on episodic memory items for a given user."""
    query_embedding = await get_ollama_embedding(request.query)

    async with AsyncSessionLocal() as session:
        stmt = (
            select(
                EpisodicMemoryItem.id,
                EpisodicMemoryItem.text_content,
                EpisodicMemoryItem.created_at,
                EpisodicMemoryItem.embedding.cosine_distance(query_embedding).label("score"),
            )
            .where(EpisodicMemoryItem.user_id == request.user_id)
            .order_by("score")
            .limit(request.limit)
        )

        result = await session.execute(stmt)
        rows = result.all()

    return [
        MemoryResponse(
            id=row.id,
            text_content=row.text_content,
            created_at=row.created_at,
            score=row.score,
        )
        for row in rows
    ]

@app.post("/search/hybrid", response_model=List[MemoryResponse])
async def hybrid_search(request: MemorySearchRequest):
    """Combines keyword and similarity search results using a simple fusion algorithm."""
    limit = request.limit * 2
    similarity_task = similarity_search(request=MemorySearchRequest(user_id=request.user_id, query=request.query, limit=limit))
    keyword_task = keyword_search(request=MemorySearchRequest(user_id=request.user_id, query=request.query, limit=limit))
    similarity_results, keyword_results = await asyncio.gather(similarity_task, keyword_task)

    fused_scores = {}
    k = 60
    for i, res in enumerate(similarity_results):
        rank = i + 1
        rrf_score = 1 / (k + rank)
        fused_scores[res.id] = fused_scores.get(res.id, 0) + rrf_score
    for i, res in enumerate(keyword_results):
        rank = i + 1
        rrf_score = 1 / (k + rank)
        fused_scores[res.id] = fused_scores.get(res.id, 0) + rrf_score

    sorted_mem_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)

    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(EpisodicMemoryItem).where(EpisodicMemoryItem.id.in_(sorted_mem_ids[:request.limit]))
        )
        memories = {m.id: m for m in result.scalars().all()}

    final_results = []
    for mem_id in sorted_mem_ids[:request.limit]:
        if mem_id in memories:
            m = memories[mem_id]
            final_results.append(
                MemoryResponse(
                    id=mem_id,
                    text_content=m.text_content,
                    created_at=m.created_at,
                    score=fused_scores[mem_id],
                )
            )
    return final_results

@app.post("/search/time", response_model=List[MemoryResponse])
async def time_search(request: MemoryTimeSearchRequest):
    """Performs a time-based search for episodic memories within a given datetime range."""
    async with AsyncSessionLocal() as session:
        query = select(EpisodicMemoryItem).where(EpisodicMemoryItem.user_id == request.user_id)
        if request.start_time:
            query = query.where(EpisodicMemoryItem.created_at >= request.start_time)
        if request.end_time:
            query = query.where(EpisodicMemoryItem.created_at <= request.end_time)

        result = await session.execute(
            query.order_by(EpisodicMemoryItem.created_at.desc()).limit(request.limit)
        )
        memories = result.scalars().all()
        return [MemoryResponse(id=m.id, text_content=m.text_content, created_at=m.created_at, score=None) for m in memories]

@app.post("/search/sparql", response_model=List[Dict])
async def sparql_search(request: SparqlTimeSearchRequest):
    try:
        # normalize times to UTC Z format
        start_dt = (request.start_time or datetime(1970, 1, 1, tzinfo=timezone.utc))
        end_dt = (request.end_time or datetime.now(timezone.utc))
        start_time_str = start_dt.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        end_time_str = end_dt.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

        tmpl = Template("""
PREFIX : <http://example.org/memory#>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
SELECT ?id ?text ?createdAt
WHERE {
  ?id a :MemoryItem .
  ?id :forUser "$user_id" .
  ?id :text_content ?text .
  ?id :created_at ?createdAt .
  FILTER (?createdAt >= "$start_time"^^xsd:dateTime && ?createdAt <= "$end_time"^^xsd:dateTime)
}
ORDER BY DESC(?createdAt)
""")
        sparql_query = tmpl.substitute(
            user_id=request.user_id,
            start_time=start_time_str,
            end_time=end_time_str,
        )

        async with httpx.AsyncClient() as client:
            resp = await client.post(
                ONTOP_ENDPOINT_URL,
                content=sparql_query,
                headers={
                    "Content-Type": "application/sparql-query",
                    "Accept": "application/sparql-results+json",
                },
                timeout=30.0,
            )
            resp.raise_for_status()

        bindings = resp.json().get("results", {}).get("bindings", [])
        return [{k: v.get("value") for k, v in b.items()} for b in bindings]

    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=f"Ontop query failed: {e.response.text}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")
