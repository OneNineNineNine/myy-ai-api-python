from pydantic import BaseModel


class AgentRequest(BaseModel):
    message: str
    session_id: str | None = None  # session_id 可选，如果不提供则为 None
