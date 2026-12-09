from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent.rag_agent import TenbitflowAgent, get_available_modules

app = FastAPI(title="Tenbitflow Assistant API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Lock this down to your website domain(s) in production
    allow_credentials=False,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)

agent = TenbitflowAgent(top_k=4, max_distance=1.45)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    module: str = Field(default="All Modules")


class ChatResponse(BaseModel):
    answer: str
    route: str
    module_used: str

@app.get("/")
def root() -> dict:
    return {
        "service": "Tenbitflow Assistant API",
        "status": "ok",
        "endpoints": ["/health", "/chat", "/docs"],
    }

@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "indexed_chunks": agent.retriever.collection.count(),
        "modules": get_available_modules(),
    }


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    result = agent.run(payload.message, selected_module=payload.module)
    return ChatResponse(
        answer=result["answer"],
        route=result["route"],
        module_used=result["module_used"],
    )