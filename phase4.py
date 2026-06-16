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
    skill_match =