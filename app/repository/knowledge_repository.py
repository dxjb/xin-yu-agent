import json

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from starlette import status
from datetime import datetime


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
            {"fa_chunk_hash": fa_chunk_hash},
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
                           :embedding)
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
                   SELECT 
                          content,
                          title,
                          metadata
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

    #插入es任务表
    async def insert_es_task(self,fa_chunk_hash: str,document: dict,):
        document = json.dumps(document, ensure_ascii=False)

        sql=text("""
            INSERT INTO agent_rag.es_fa_chunk_index_tasks (
                fa_chunk_hash,
                document,
                status,
                attempt_count,
                error_message,
                update_time,
                last_attempt_time
            )
            VALUES (
                :fa_chunk_hash,
                CAST(:document AS jsonb),
                'pending',
                0,
                NULL,
                now(),
                NULL
            )
            ON CONFLICT (fa_chunk_hash)
            DO UPDATE SET
                document = EXCLUDED.document,
                status = 'pending',
                attempt_count = 0,
                error_message = NULL,
                update_time = now(),
                last_attempt_time = NULL;
        """)
        await self.db.execute(
            sql,
            {
                "fa_chunk_hash": fa_chunk_hash,
                "document": document,
            }
        )

    #查询es任务并更新状态
    async def get_es_task(self,limit:int):
        sql = text("""
            WITH picked AS (
                SELECT fa_chunk_hash
                FROM agent_rag.es_fa_chunk_index_tasks
                WHERE status = 'pending'
                ORDER BY update_time ASC
                LIMIT :limit
                FOR UPDATE SKIP LOCKED
            )
            UPDATE agent_rag.es_fa_chunk_index_tasks t
            SET
                status = 'processing',
                attempt_count = t.attempt_count + 1,
                last_attempt_time = now()
            FROM picked
            WHERE t.fa_chunk_hash = picked.fa_chunk_hash
            RETURNING
                t.fa_chunk_hash,
                t.document,
                t.attempt_count;
        """)

        result = await self.db.execute(
            sql,
            {
                "limit": limit,
            },
        )

        rows = result.mappings().all()

        tasks = dict()
        for row in rows:
            tasks[row["fa_chunk_hash"]] = {
                "document": row["document"],
                "attempt_count": row["attempt_count"]
            }
        return tasks

    #批量修改任务状态
    async def update_es_task(self,fa_chunk_hashes:list[str],status:str,error_message:str,):
        sql = text("""
            UPDATE agent_rag.es_fa_chunk_index_tasks
            SET
                status = :status,
                error_message = :error_message
            WHERE fa_chunk_hash = ANY(:fa_chunk_hashes);
        """)
        await self.db.execute(
            sql,
            {
                "fa_chunk_hashes": fa_chunk_hashes,
                "status": status,
                "error_message": error_message,
            }
        )

    #恢复超时任务
    async def reset_timeout_es_task(self,timeout:datetime):
        sql = text("""
            UPDATE agent_rag.es_fa_chunk_index_tasks
            SET
                status = 'pending'
            WHERE status = 'processing' and last_attempt_time < :timeout
        """)
        await self.db.execute(
            sql,
            {
                "timeout": timeout,
            }
        )


    #批量删除es任务
    async def delete_es_tasks(self,status:str):
        sql = text("""
        DELETE FROM agent_rag.es_fa_chunk_index_tasks
        WHERE status = :status
        """)
        await self.db.execute(
            sql,
            {
                "status": status,
            }
        )