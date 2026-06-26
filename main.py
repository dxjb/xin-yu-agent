from app.api.rag_upload_api import router as rag_upload_router
from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.agent.graph import init_agent_graph, close_agent_graph
from app.api.chat_api import router as chat_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    print(">>> 开始初始化 agent_graph")

    await init_agent_graph()

    print(">>> agent_graph 初始化完成")

    yield

    print(">>> 开始关闭 agent_graph")

    await close_agent_graph()


app = FastAPI(lifespan=lifespan)
app.include_router(chat_router, prefix="/api")
app.include_router(rag_upload_router, prefix="/api")