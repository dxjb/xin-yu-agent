import hashlib
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession
from app.repository.knowledge_repository import KnowledgeRepository


class KnowledgeService:
    def __init__(self, db: AsyncSession):
        self.knowledge_repository = KnowledgeRepository(db)

    @staticmethod
    def get_hash(byte_string: bytes)-> str:
        return hashlib.sha256(byte_string).hexdigest()

    async def check_doc_hash(self,hash: str) -> bool:
        exist = await self.knowledge_repository.exists_by_doc_hash(hash)
        return exist

    async def check_chunk_hash(self,hash: str) -> bool:
        exist = await self.knowledge_repository.exists_by_chunk_hash(hash)
        return exist

    async def check_fa_chunk_hash(self,hash: str) -> bool:
        exist = await self.knowledge_repository.exists_by_fa_chunk_hash(hash)
        return exist

    async def insert_chunk(
            self,
            *,
            chunk_hash: str,
            doc_hash: str,
            fa_chunk_hash: str,
            content: str,
            embedding: list[float],
    ):
        embedding_value = "[" + ",".join(map(str, embedding)) + "]"
        await self.knowledge_repository.insert_chunk(
            chunk_hash=chunk_hash,
            doc_hash=doc_hash,
            fa_chunk_hash=fa_chunk_hash,
            content=content,
            embedding=embedding_value,
        )

    async def search_by_vector(self,query_embedding:list[float],top_n:int):
        embedding_str = "[" + ",".join(map(str, query_embedding)) + "]"
        result_list = await self.knowledge_repository.search_by_vector(embedding_str,top_n)
        return result_list

    async def insert_fa_chunk(
            self,
            *,
            fa_chunk_hash: str,
            content: str,
            title: str | None,
            metadata: dict,
    ):
        await self.knowledge_repository.insert_fa_chunk(
                fa_chunk_hash=fa_chunk_hash,
                content=content,
                title=title,
                metadata=metadata
        )

    async def get_fa_chunk_by_hash(self,fa_chunk_hash: str,):
        return await self.knowledge_repository.get_fa_chunk_by_hash(fa_chunk_hash)

    async def insert_es_task(self,fa_chunk_hash: str,document: dict,):
        await self.knowledge_repository.insert_es_task(fa_chunk_hash,document)

    async def get_es_task(self, limit: int):
        tasks = await self.knowledge_repository.get_es_task(limit)
        return tasks

    async def update_es_task(self, fa_chunk_hashes:list[str], status: str, error_message: str, ):
        await self.knowledge_repository.update_es_task(fa_chunk_hashes, status, error_message)

    async def reset_timeout_es_task(self, timeout: datetime):
        await self.knowledge_repository.reset_timeout_es_task(timeout)

    async def delete_es_tasks(self, status: str):
        await self.knowledge_repository.delete_es_tasks(status)