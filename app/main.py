from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.agent import router as agent_router
from app.api.knowledge import router as knowledge_router

app = FastAPI()

# Safari / 微信内核不允许 Access-Control-Allow-Origin: * 搭配 credentials。
# 用正则回显实际 Origin，手机端跨域才能通过。
app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_origin_regex=r"https?://.*",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

app.include_router(agent_router)
app.include_router(knowledge_router)


@app.get("/")
def root():
    return {"message": "美羊羊AI Python 版"}


@app.get("/health")
def health():
    return {"status": "ok"}
