from fastapi import APIRouter
from app.schemas.chat_schema import ChatRequest, ChatResponse
from app.agent.graph import run_agent

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    answer = await run_agent(request.message,request.user_id)
    return ChatResponse(answer=answer)