import json

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


class KnowledgeRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    #判断文档是否已经上传过
    async def exists_by_doc_hash(self, doc_hash: str) -> bool:
        sql = text("""
            SELECT EXISTS (
                SELECT 1
                FROM agent_rag.knowledge_chunks
                WHERE doc_hash = :doc_hash
            )
        """)
        result = await self.db.execute(
            sql,
            {"doc_hash": doc_hash},
        )
        return result.scalar_one()

    #判断子段是否已经存在
    async def exists_by_chunk_hash(self, chunk_hash: str) -> bool:
        sql = text("""
            SELECT EXISTS (
                SELECT 1
                FROM agent_rag.knowledge_chunks
                WHERE chunk_hash = :chunk_hash
            )
        """)
        result = await self.db.execute(
            sql,
            {"chunk_hash": chunk_hash},
        )
        return result.scalar_one()

    #判断父段是否已经存在
    async def exists_by_fa_chunk_hash(self, fa_chunk_hash: str) -> bool:
        sql = text("""
            SELECT EXISTS (
                SELECT 1
                FROM agent_rag.knowledge_chunks
                WHERE fa_chunk_hash = :fa_chunk_hash
            )
        """)
        result = await self.db.execute(
            sql,
            {"chunk_hash": fa_chunk_hash},
        )
        return result.scalar_one()

    #插入子段
    async def insert_chunk(
            self,
            *,
            chunk_hash: str,
            doc_hash: str,
            fa_chunk_hash: str,
            content: str,
            embedding: str,
    ):
        sql = text("""
                   INSERT INTO agent_rag.knowledge_chunks (chunk_hash,
                                                           doc_hash,
                                                           fa_chunk_hash,
                                                           content,
                                                           embedding)
                   VALUES (:chunk_hash,
                           :doc_hash,
                           :fa_chunk_hash,
                           :content,
                           :embedding,)
                       ON CONFLICT (chunk_hash) DO NOTHING;
                   """)

        await self.db.execute(
            sql,
            {
                "chunk_hash": chunk_hash,
                "doc_hash": doc_hash,
                "fa_chunk_hash": fa_chunk_hash,
                "content": content,
                "embedding": embedding,
            },
        )

    #根据向量检索子段
    async def search_by_vector(self,embedding_str:str,top_n:int):
        sql = text("""
                   SELECT fa_chunk_hash,
                          1 - (embedding <=> CAST(:query_embedding AS vector)) AS similarity
                   FROM agent_rag.knowledge_chunks
                   ORDER BY embedding <=> CAST(:query_embedding AS vector)
                LIMIT :top_n;
                   """)

        result = await self.db.execute(
            sql,
            {
                "query_embedding": embedding_str,
                "top_n": top_n,
            },
        )

        rows = result.mappings().all()

        return [
            {
                "fa_chunk_hash": row["fa_chunk_hash"],
                "similarity": float(row["similarity"]),
            }
            for row in rows
        ]

    #插入父段
    async def insert_fa_chunk(
            self,
            *,
            fa_chunk_hash: str,
            content: str,
            title: str | None,
            metadata: dict,
    ):
        sql = text("""
                   INSERT INTO agent_rag.knowledge_fa_chunks (fa_chunk_hash,
                                                              content,
                                                              title,
                                                              metadata)
                   VALUES (:fa_chunk_hash,
                           :content,
                           :title,
                           CAST(:metadata AS jsonb)) ON CONFLICT (fa_chunk_hash) DO NOTHING;
                   """)

        await self.db.execute(
            sql,
            {
                "fa_chunk_hash": fa_chunk_hash,
                "content": content,
                "title": title,
                "metadata": json.dumps(metadata, ensure_ascii=False),
            },
        )

    #查询父段
    async def get_fa_chunk_by_hash(
            self,
            fa_chunk_hash: str,
    ):
        sql = text("""
                   SELECT content,
                          title,
                          metadata,
                   FROM agent_rag.knowledge_fa_chunks
                   WHERE fa_chunk_hash = :fa_chunk_hash LIMIT 1;
                   """)

        result = await self.db.execute(
            sql,
            {
                "fa_chunk_hash": fa_chunk_hash,
            },
        )

        return result.mappings().first()