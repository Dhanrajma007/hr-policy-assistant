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
from app.history import AnswerCache, ChatHistory
from app.logging_setup import setup_logging
from app.secret_store import load_groq_key

logger = logging.getLogger("app.api")


@dataclass
class Services:
    assistant: object
    documents: list[dict]
    index_stamp: str = ""


def build_services(settings: Settings, key: SecretStr) -> Services:
    from app import llm
    from app.agents import build_agents
    from app.embeddings import Embedder
    from app.orchestrator import Orchestrator, RouteDecision

    directory = store.check_ready(settings)
    library = store.PolicyLibrary(directory, Embedder(settings.embed_model))
    # Some networks advertise IPv6 but stall on it for about 40 seconds per new connection.
    transport = httpx.HTTPTransport(local_address="0.0.0.0") if settings.force_ipv4 else None
    http_client = httpx.Client(transport=transport, timeout=llm.TIMEOUT_SECONDS)

    def models(first: str) -> list:
        names = [first, *(name for name in settings.groq_fallback_models if name != first)]
        return [llm.chat_model(name, key, http_client) for name in names]

    agent_model, *agent_fallbacks = models(settings.groq_model)
    router_models = models(settings.groq_router_model)
    orchestrator = Orchestrator(
        llm.ResilientModel([m.with_structured_output(RouteDecision) for m in router_models]),
        build_agents(agent_model, library, [llm.FallbackMiddleware(agent_fallbacks)]),
        llm.ResilientModel(router_models),
    )
    return Services(orchestrator, [vars(d) for d in library.documents.values()],
                    store.stored_fingerprint(directory) or "")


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
        app.state.cache = AnswerCache(config.data_dir / "chat.db", config.cache_hours * 3600)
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
        from app.llm import is_daily_limit

        if is_daily_limit(exc):
            message = ("The Groq daily request limit has been reached for every configured model. "
                       "It resets within 24 hours; a paid Groq tier or another API key removes this limit.")
        else:
            message = "The language model is busy (per-minute limit). Please try again in a minute."
        return error(request, 429, message, exc)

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
                           *request.app.state.settings.groq_fallback_models]}

    @app.get("/documents")
    def documents(request: Request):
        return services(request).documents

    @app.post("/chat", response_model=ChatResponse)
    def chat(body: ChatRequest, request: Request):
        current = services(request)
        session_id = body.session_id or uuid.uuid4()
        history: ChatHistory = request.app.state.history
        cache: AnswerCache = request.app.state.cache
        recent = history.recent(str(session_id))
        # Only opening questions are cached; follow-ups depend on the conversation.
        cache_key = cache.key(current.index_stamp, body.question) if not recent else None
        reply = cache.get(cache_key) if cache_key else None
        cached = reply is not None
        if not cached:
            reply = current.assistant.ask(body.question, recent)
            if cache_key and reply.complete:
                cache.put(cache_key, reply)
        history.add_turn(str(session_id), body.question, reply.answer)
        logger.info("chat id=%s domains=%s citations=%d cached=%s", request.state.request_id,
                    reply.domains, len(reply.citations), cached)
        return ChatResponse(
            answer=reply.answer,
            citations=[CitationOut(file=c.file, page=c.page) for c in reply.citations],
            domains=reply.domains,
            session_id=session_id,
            request_id=request.state.request_id,
        )

    return app


app = create_app()
