from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from app.models.request import AgentRequest
from app.services.llm_service import chat_stream

router = APIRouter()

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


@router.post("/api/agent/stream")
async def agent_stream(request: AgentRequest):
    session_id = request.session_id or "default"
    return StreamingResponse(
        chat_stream(request.message, session_id),
        media_type="text/event-stream; charset=utf-8",
        headers=SSE_HEADERS,
    )
