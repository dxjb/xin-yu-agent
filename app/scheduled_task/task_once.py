from datetime import timedelta

from app.core.config import settings
from app.postgres.session import AsyncSessionLocal
from app.repository.elasticsearch_repository import ElasticsearchRepository
from app.service.knowledge_service import KnowledgeService


async def run_es_index_task_once():
    # 1. 恢复超时 processing 任务
    async with AsyncSessionLocal() as db:
        knowledge_service = KnowledgeService(db)
        from datetime import datetime
        timeout = datetime.now() - timedelta(minutes=5)
        await knowledge_service.reset_timeout_es_task(timeout)
        await db.commit()

    # 2. 领取 pending 任务
    async with AsyncSessionLocal() as db:
        knowledge_service = KnowledgeService(db)
        tasks = await knowledge_service.get_es_task(limit=100)
        await db.commit()

    if not tasks:
        return

    # 3. bulk 写 ES
    async with ElasticsearchRepository() as es:
        success_count, errors = await es.insert_docs(index_name=settings.ALIAS_NAME,tasks=tasks)
    failed_items = {}
    for error in errors:
        action_result = next(iter(error.values()))
        fa_chunk_hash = action_result["_id"]
        error_info = action_result.get("error", {})
        failed_items[fa_chunk_hash] = str(error_info)
    all_hashes = set(tasks.keys())
    failed_hashes = set(failed_items.keys())
    success_hashes = all_hashes - failed_hashes
    # 4. 更新成功任务
    async with AsyncSessionLocal() as db:
        knowledge_service = KnowledgeService(db)
        if success_hashes:
            await knowledge_service.update_es_task(
                fa_chunk_hashes=list(success_hashes),
                status="success",
                error_message=None,
            )

        # 5. 更新失败任务
        for fa_chunk_hash, error_message in failed_items.items():
            attempt_count = tasks[fa_chunk_hash]["attempt_count"]

            next_status = "failed" if attempt_count >= 3 else "pending"

            await knowledge_service.update_es_task(
                fa_chunk_hashes=[fa_chunk_hash],
                status=next_status,
                error_message=error_message,
            )

        await db.commit()
