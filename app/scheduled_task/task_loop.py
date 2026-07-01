import asyncio

from app.scheduled_task.task_once import run_es_index_task_once


async def run_es_index_task_loop():
    while True:
        try:
            await run_es_index_task_once()
        except Exception as e:
            print("ES 索引同步任务异常:", e)

        await asyncio.sleep(10)