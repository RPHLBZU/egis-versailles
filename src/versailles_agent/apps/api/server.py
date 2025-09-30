import os
import logging
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv

from versailles_agent.rag.agentic_rag import AgenticRAGSystem
from versailles_agent.agents.manager_agent import ManagerAgent
from versailles_agent.agents.specialized_agents import (
    TicketsAgent,
    ExpositionsAgent,
    GuidedVisitsAgent,
    SpecialEventsAgent,
    WeatherAgent,
    LunchAccommodationAgent,
)
from langchain_mistralai import ChatMistralAI


load_dotenv()

# Configure logging level from env
_log_level = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=getattr(logging, _log_level, logging.INFO))

app = FastAPI(title="Versailles Agent API", version="0.1.0")


class ChatRequest(BaseModel):
    question: str
    user_id: str | None = None
    session_id: str | None = None


class ChatResponse(BaseModel):
    answer: str


rag_system: AgenticRAGSystem | None = None
manager: ManagerAgent | None = None


def _bootstrap_system() -> None:
    global rag_system, manager
    if rag_system and manager:
        return

    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise RuntimeError("Missing MISTRAL_API_KEY in environment")

    rag_system = AgenticRAGSystem(index_path="data/index/faiss_enhanced", api_key=api_key)

    chat_model = os.getenv("MISTRAL_CHAT_MODEL", "mistral-large-latest")
    # Default to a low temperature for more consistent, single-message evaluation answers
    try:
        temperature = float(os.getenv("MISTRAL_TEMPERATURE", "0.2"))
    except ValueError:
        temperature = 0.2
    llm = ChatMistralAI(model=chat_model, api_key=api_key, temperature=temperature)

    agents = [
        TicketsAgent(llm, rag_system),
        ExpositionsAgent(llm, rag_system),
        GuidedVisitsAgent(llm, rag_system),
        SpecialEventsAgent(llm, rag_system),
        WeatherAgent(llm, rag_system),
        LunchAccommodationAgent(llm, rag_system),
    ]

    manager_local = ManagerAgent(llm, rag_system, agents)
    manager = manager_local


@app.on_event("startup")
def on_startup() -> None:
    _bootstrap_system()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    _bootstrap_system()
    assert manager is not None

    context = {}
    if req.user_id:
        context["user_id"] = req.user_id
    if req.session_id:
        context["session_id"] = req.session_id

    result = manager.process_query(req.question, context=context)

    return ChatResponse(answer=result.content)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("versailles_agent.apps.api.server:app", host="0.0.0.0", port=8000, reload=True)


