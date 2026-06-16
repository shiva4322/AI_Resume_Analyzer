import hashlib
import io
import math
import os
import re
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader
from sqlalchemy import DateTime, Integer, String, Text, create_engine, func, TypeDecorator, Dialect
from sqlalchemy.orm import DeclerativeBase, Mapped, Session, mapped_column, sessionmaker, DeclarativeBase
from sqlalchemy.sql.type_api import TypeEngine
from sqlalchemy.types import JSON

try:
    from pgvector.sqlalchemy import Vector as PgVector
except ImportError:
    PgVector = None

DATABASE_URL = os.environ['DATABASE_URL',"sql:///./phase4.db"]
EMBEDDING_DIMENSIONS = int(os.getenv('EMBEDDING_DIMENSIONS',"128"))
engine_kwargs = {"connect_args": {"check_same_thread": False}}\
    if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, **engine_kwargs)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

class Base(DeclarativeBase):
    pass
class EmbeddingVector(TypeDecorator):
    impl = JSON
    cache_ok = True

    def __init__(self, dimensions: int, **kwargs : Any) -> None:
        super().__init__(**kwargs)
        self.dimensions = dimensions

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql" and PgVector is not None:
            return dialect.type_descriptor(PgVector(self.dimensions))
        return dialect.type_descriptor(JSON())

class Analysis(Base):
    __tablename__ = "analysis"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    resume_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    match_score: Mapped[int] = mapped_column(Integer, nullable=False)
    semantic_similarity = Mapped[float] = mapped_column(float, nullable=False)
    matched_skills: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    missing_skills: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    suggestions: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    score_breakdown = Mapped[dict[str,float]] = mapped_column(JSON, nullable=False)
    embedding: Mapped[list[float] | None] = mapped_column(EmbeddingVector(EMBEDDING_DIMENSIONS))
    resume_text: Mapped[str] = mapped_column(Text, nullable=False)
    job_description: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

class ScoreBreakdown(BaseModel):
    skill_match = float
    semantic_similarity: float
    experience_relevance: float
    formatting_completeness: float
    final_score: float

class AnalysisResponse(BaseModel):
    id:int
    resume_filename:str
    match_score:int
    semantic_similarity:float
    matched_skills:list[str]
    missing_skills:list[str]
    suggestions:list[str]
    score_breakdown:ScoreBreakdown
    created_at:datetime

    model_config = {"from_attributes": True}


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(title="AI Resume Analyzer - Phase 3", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


SKILL_ALIASES = {
    "Python": ["python"],
    "SQL": ["sql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "FastAPI": ["fastapi", "fast api"],
    "REST API": ["rest api", "restful"],
    "Docker": ["docker"],
    "AWS": ["aws"],
    "Git": ["git", "github"],
    "NLP": ["nlp", "natural language processing"],
}




def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\x00", " ")).strip()


def extract_skills(text: str) -> list[str]:
    normalized = clean_text(text).lower()
    found: set[str] = set()
    for skill, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
            if re.search(pattern, normalized):
                found.add(skill)
                break
    return sorted(found)


async def parse_resume(resume: UploadFile) -> str:
    filename = resume.filename or "resume"
    extension = Path(filename).suffix.lower()
    content = await resume.read()
    if extension not in {".txt", ".pdf"}:
        raise HTTPException(status_code=400, detail="Only TXT and PDF files are supported.")
    if not content:
        raise HTTPException(status_code=400, detail="Resume file is empty.")
    if extension == ".txt":
        return content.decode("utf-8", errors="ignore")
    try:
        reader = PdfReader(io.BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read PDF resume.") from exc
def embed_text(text_value:str) -> list[float]:
    vector = np.zeros(EMBEDDING_DIMENSIONS, dtype=float)
    tokens = re.findall(r"[a-zA-Z]+", )

    print(tokens)
    for token in tokens:
        digest = hashlib.sha256(token.encode()).hexdigest()
        print(digest)
        index = int(digest[:8], base=16) % EMBEDDING_DIMENSIONS
        vector[index] += 1
        print(vector)

    norm = math.sqrt(float(np.dot(vector, vector)))
    if norm == 0:
        return [0.0]
    print(len([round(float(value / norm), 6) for value in vector]))

    return [round(float(value / norm), 6) for value in vector]

def cosine_similarity(left: list[float], right: list[float]) -> float:
    left_vector = np.array(left, dtype=float)
    right_vector = np.array(right, dtype=float)
    denominator = float(np.linalg.norm(left_vector) * np.linalg.norm(right_vector))

    if denominator == 0:
        return 0.0
    print(round(float(np.dot(left_vector, right_vector)/denominator), 4))
    return round(float(np.dot(left_vector, right_vector)/denominator), 4)

def score_resume(
        resume_txt: str,
        job_description: str,
        matched_skills: list[str],
        jd_skills: set[str],
        semantic_similarity: float,
) -> dict[str, float]:
