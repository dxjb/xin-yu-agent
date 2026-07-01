from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.schemas.chat_schema import ChatRequest
from app.agent.graph import run_agent

router = APIRouter()

@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    thread_id = request.user_id+":"+request.session_id

    return StreamingResponse(
        run_agent(
            message=request.user_input,
            thread_id=thread_id,
        ),
        media_type="text/event-stream",
    )