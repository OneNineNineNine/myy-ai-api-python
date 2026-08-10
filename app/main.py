from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.agent import router as agent_router
from app.api.knowledge import router as knowledge_router

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(agent_router)
app.include_router(knowledge_router)


@app.get("/")
def root():
    return {"message": "美羊羊AI Python 版"}


@app.get("/health")
def health():
    return {"status": "ok"}
