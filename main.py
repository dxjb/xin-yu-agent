import asyncio

from app.api.rag_upload_api import router as rag_upload_router
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.agent.graph import init_agent_graph, close_agent_graph
from app.api.chat_api import router as chat_router
from app.scheduled_task.task_loop import run_es_index_task_loop

es_index_task_runner = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global es_index_task_runner

    # print(">>> 启动 ES 索引同步定时任务")
    # es_index_task_runner = asyncio.create_task(run_es_index_task_loop())

    print(">>> 开始初始化 agent_graph")

    await init_agent_graph()

    print(">>> agent_graph 初始化完成")

    yield

    print(">>> 开始关闭 agent_graph")

    await close_agent_graph()

    print(">>> 关闭 ES 索引同步定时任务")
    es_index_task_runner.cancel()

    try:
        await es_index_task_runner
    except asyncio.CancelledError:
        pass


app = FastAPI(lifespan=lifespan)
app.include_router(chat_router, prefix="/api")
app.include_router(rag_upload_router, prefix="/api")