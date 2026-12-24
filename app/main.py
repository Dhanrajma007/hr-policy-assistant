"""HTTP API: uvicorn app.main:app"""
import logging
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

import groq
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, SecretStr, StringConstraints

from app import store
from app.config import Settings, load_settings
from app.history import ChatHistory
from app.logging_setup import setup_logging
from app.secret_store import load_groq_key

logger = logging.getLogger("app.api")

LLM_TIMEOUT_SECONDS = 30
LLM_RETRIES = 2


@dataclass
class Services:
    assistant: object
    documents: list[dict]


def build_services(settings: Settings, key: SecretStr) -> Services:
    from langchain_groq import ChatGroq

    from app.agents import build_agents
    from app.embeddings import Embedder
    from app.orchestrator import Orchestrator, RouteDecision

    library = store.PolicyLibrary(store.check_ready(settings), Embedder(settings.embed_model))
    # Some networks advertise IPv6 but stall on it for about 40 seconds per new connection.
    transport = httpx.HTTPTransport(local_address="0.0.0.0") if settings.force_ipv4 else None
    http_client = httpx.Client(transport=transport, timeout=LLM_TIMEOUT_SECONDS)

    def chat_model(name: str) -> ChatGroq:
        return ChatGroq(model=name, api_key=key, temperature=0, reasoning_effort="low",
                        request_timeout=LLM_TIMEOUT_SECONDS, max_retries=LLM_RETRIES,
                        http_client=http_client)

    # Routing and combining can use a smaller model, which has its own Groq rate limit.
    light = chat_model(settings.groq_router_model)
    retry = {"retry_if_exception_type": (groq.RateLimitError,), "stop_after_attempt": 3,
             "exponential_jitter_params": {"initial": 15, "max": 30}}
    orchestrator = Orchestrator(light.with_structured_output(RouteDecision).with_retry(**retry),
                                build_agents(chat_model(settings.groq_model), library),
                                light.with_retry(**retry))
    return Services(orchestrator, [vars(d) for d in library.documents.values()])


class ChatRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    session_id: uuid.UUID | None = None


class CitationOut(BaseModel):
    file: str
    page: int


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    domains: list[str]
    session_id: uuid.UUID
    request_id: str


def create_app(settings: Settings | None = None, services_factory=build_services) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config = settings or load_settings()
        setup_logging(config.log_dir)
        key = load_groq_key(config.secrets_file)
        app.state.settings = config
        app.state.history = ChatHistory(config.data_dir / "chat.db")
        app.state.services = None
        app.state.not_ready = None
        try:
            app.state.services = services_factory(config, key)
        except store.IndexNotReadyError as error:
            app.state.not_ready = str(error)
            logger.error("startup_not_ready error=%s", type(error).__name__)
        del key
        logger.info("startup ready=%s model=%s", app.state.services is not None, config.groq_model)
        yield

    app = FastAPI(title="HR Policy Assistant", lifespan=lifespan)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex
        started = time.monotonic()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        logger.info("request id=%s method=%s path=%s status=%d ms=%.0f",
                    request.state.request_id, request.method, request.url.path,
                    response.status_code, (time.monotonic() - started) * 1000)
        return response

    def error(request: Request, status: int, message: str, exc: Exception) -> JSONResponse:
        logger.error("request_failed id=%s status=%d error=%s",
                     request.state.request_id, status, type(exc).__name__)
        return JSONResponse(status_code=status,
                            content={"detail": message, "request_id": request.state.request_id})

    @app.exception_handler(groq.RateLimitError)
    async def rate_limited(request: Request, exc: Exception):
        return error(request, 429, "The language model is busy. Please try again shortly.", exc)

    @app.exception_handler(groq.APITimeoutError)
    async def timed_out(request: Request, exc: Exception):
        return error(request, 504, "The language model did not respond in time. Please try again.", exc)

    @app.exception_handler(groq.APIError)
    async def llm_failed(request: Request, exc: Exception):
        return error(request, 502, "The language model request failed. Please try again later.", exc)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        return error(request, 500, "Something went wrong. Quote the request_id when reporting it.", exc)

    def services(request: Request) -> Services:
        if request.app.state.services is None:
            raise HTTPException(503, request.app.state.not_ready)
        return request.app.state.services

    @app.get("/health")
    def health(request: Request):
        ready, detail = request.app.state.services is not None, "ok"
        if not ready:
            detail = request.app.state.not_ready
        else:
            try:
                store.check_ready(request.app.state.settings)
            except store.IndexNotReadyError as exc:
                ready, detail = False, str(exc)
        return {"status": "ready" if ready else "not_ready", "index": detail,
                "models": [request.app.state.settings.groq_model,
                           request.app.state.settings.groq_router_model]}

    @app.get("/documents")
    def documents(request: Request):
        return services(request).documents

    @app.post("/chat", response_model=ChatResponse)
    def chat(body: ChatRequest, request: Request):
        assistant = services(request).assistant
        session_id = body.session_id or uuid.uuid4()
        history: ChatHistory = request.app.state.history
        reply = assistant.ask(body.question, history.recent(str(session_id)))
        history.add_turn(str(session_id), body.question, reply.answer)
        logger.info("chat id=%s domains=%s citations=%d", request.state.request_id,
                    reply.domains, len(reply.citations))
        return ChatResponse(
            answer=reply.answer,
            citations=[CitationOut(file=c.file, page=c.page) for c in reply.citations],
            domains=reply.domains,
            session_id=session_id,
            request_id=request.state.request_id,
        )

    return app


app = create_app()
