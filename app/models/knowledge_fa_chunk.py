from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, String, Text, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column
from app.postgres.base import Base

class KnowledgeFaChunk(Base):
    """
    父段表：存放大文本块，用于最终提供给 LLM 作为上下文。
    """

    __tablename__ = "knowledge_fa_chunks"
    __table_args__ = (
        {"schema": "agent_rag"},
    )

    fa_chunk_hash: Mapped[str] = mapped_column(
        String(64),
        primary_key=True,
        comment="父段内容 hash",
    )

    content: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        comment="父段完整内容",
    )

    title: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
        comment="文档标题或父段标题",
    )

    extra_metadata: Mapped[dict] = mapped_column(
        "metadata",
        JSONB,
        nullable=False,
        server_default=text("'{}'::jsonb"),
        comment="父段元数据",
    )

    create_time: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        server_default=func.now(),
        comment="创建时间",
    )

