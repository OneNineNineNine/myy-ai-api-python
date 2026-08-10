from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from app.models.request import AgentRequest
from app.services.llm_service import chat_stream

router = APIRouter()


@router.post("/api/agent/stream")
async def agent_stream(request: AgentRequest):
    # 从请求中获取 session_id，如果没有提供，则使用默认值
    session_id = getattr(request, "session_id", "default")
    return StreamingResponse(
        chat_stream(request.message, session_id),
        media_type="text/event-stream"
    )
