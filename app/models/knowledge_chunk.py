from __future__ import annotations

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime,String, Text, func
from sqlalchemy.orm import Mapped, mapped_column
from app.postgres.base import Base

class KnowledgeChunk(Base):
    """
    子段表：存放小文本块和 embedding，用于向量检索。
    """

    __tablename__ = "knowledge_chunks"
    __table_args__ = (
        {"schema": "agent_rag"},
    )

    chunk_hash: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        comment="子段 hash",
    )

    doc_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        comment="文档 hash，用于判断整篇文档是否已经导入",
    )

    fa_chunk_hash: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        comment="所属父段 hash",
    )

    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="子段内容，用于精确搜索和重排",
    )

    embedding: Mapped[list[float]] = mapped_column(
        Vector(1536),
        nullable=False,
        comment="子段向量",
    )

    create_time: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        server_default=func.now(),
        comment="创建时间",
    )