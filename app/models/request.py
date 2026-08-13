from typing import Optional
from pydantic import BaseModel


class AgentRequest(BaseModel):
    message: str
    session_id: Optional[str] = None  # 可选，如果不提供则为 None
