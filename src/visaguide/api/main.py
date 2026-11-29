"""FastAPI app: POST /ask, POST /ask/stream, GET /health, and the web UI at /.

Run locally:   uvicorn visaguide.api.main:app --port 8080
Interactive API docs (generated from the Pydantic models): http://localhost:8080/docs

create_app() takes its collaborators (pipeline, limiter, budget, logger) as
arguments, so the tests can inject fakes: no models, no API key, no network.
"""

import json
import os
import queue
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from visaguide.api.querylog import QueryLogger, hash_ip
from visaguide.api.ratelimit import DailyBudget, RateLimiter
from visaguide.config import ROOT, Config, Secrets, load_config

STATIC = Path(__file__).parent / "static"
DISCLAIMER = ("VisaGuide is not legal advice. Answers come only from official public pages "
              "retrieved on the date shown; rules change, so confirm with the responsible "
              "authority before you act.")


class CitationOut(BaseModel):
    source: str
    title: str
    url: str
    quote: str
    quote_verified: bool = Field(description="quote found verbatim in the cited source")
    retrieved_at: str


class AskResponse(BaseModel):
    request_id: str
    answer: str
    coverage: str = Field(description="full | partial | none")
    citations: list[CitationOut]
    latency_ms: float
    disclaimer: str = DISCLAIMER


def client_ip(request: Request, trust_forwarded_for: bool) -> str:
    """Behind Cloud Run's front end the TCP peer is Google's proxy, not the user.
    The proxy appends the real client IP to X-Forwarded-For. A client can put
    anything at the *start* of that header, so we take the rightmost value: the
    one added by the trusted proxy, which the client can't forge."""
    if trust_forwarded_for:
        xff = request.headers.get("x-forwarded-for", "")
        if xff.strip():
            return xff.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def create_app(cfg: Config | None = None, pipeline=None, limiter: RateLimiter | None = None,
               budget: DailyBudget | None = None, logger: QueryLogger | None = None) -> FastAPI:
    cfg = cfg or load_config()
    salt = Secrets().ip_hash_salt
    limiter = limiter or RateLimiter(cfg.api.rate_limit_per_minute, cfg.api.rate_limit_per_day)
    budget = budget or DailyBudget(cfg.api.daily_budget_usd)
    log_path = cfg.api.log_path if cfg.api.log_path.is_absolute() else ROOT / cfg.api.log_path
    logger = logger or QueryLogger(log_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the embedding model, reranker and index ONCE, at startup.
        if pipeline is None:
            from visaguide.generation.answer import RAGPipeline
            app.state.pipeline = RAGPipeline.from_config(cfg)
        else:
            app.state.pipeline = pipeline
        yield

    app = FastAPI(title="VisaGuide", version=os.environ.get("GIT_COMMIT", "dev"),
                  description="Cited answers about study visas and residence permits "
                              "(Germany, Türkiye) from official sources.",
                  lifespan=lifespan)

    class AskRequest(BaseModel):
        question: str = Field(min_length=3, max_length=cfg.api.max_question_chars,
                              examples=["How much money do I need in my blocked account?"])

        @field_validator("question")
        @classmethod
        def strip(cls, v: str) -> str:
            v = " ".join(v.split())
            if len(v) < 3:
                raise ValueError("question is too short")
            return v

    @app.get("/health")
    def health() -> dict:
        p = app.state.pipeline
        return {
            "status": "ok",
            "version": app.version,
            "generation_model": cfg.generation.model,
            "retrieval": f"{cfg.retrieval.default_chunking}/{getattr(p, 'mode', '?')}"
                         f"/top{getattr(p, 'top_k', '?')}",
            "index_chunks": len(getattr(getattr(p, "retriever", None), "chunks", []) or []),
            "budget": budget.status(),
        }

    def admit(ip: str, base: dict) -> None:
        """Rate limit and budget checks, shared by /ask and /ask/stream."""
        allowed, retry_after = limiter.check(ip)
        if not allowed:
            logger.log({**base, "status": 429})
            raise HTTPException(429, "Too many questions from you right now. "
                                     "Please try again later.",
                                headers={"Retry-After": str(retry_after)})
        if not budget.available():
            logger.log({**base, "status": 503, "budget": budget.status()})
            raise HTTPException(503, "The demo has reached today's usage budget. "
                                     "Please try again tomorrow.")

    def log_failure(base: dict, e: Exception, t0: float) -> None:
        logger.log({**base, "status": 502, "error": f"{type(e).__name__}: {e}",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})

    def finish(res, base: dict, t0: float) -> AskResponse:
        """Charge the budget, log the query, and build the response."""
        budget.add(res.cost_usd)
        latency = round((time.perf_counter() - t0) * 1000, 1)
        logger.log({
            **base, "status": 200, "coverage": res.coverage, "model": res.model,
            "retrieved": [{"chunk_id": r["chunk_id"], "score": r["score"]} for r in res.retrieved],
            "citations": [{"source": c.source, "chunk_id": c.chunk_id,
                           "quote_verified": c.quote_verified} for c in res.citations],
            "timings_ms": {**res.timings_ms, "endpoint_total": latency},
            "usage": asdict(res.usage), "cost_usd": res.cost_usd,
            "stop_reason": res.stop_reason,
            "error": res.error, "llm_request_id": res.request_id,
        })
        retrieved_at = getattr(app.state.pipeline, "retrieved_at", {})
        return AskResponse(
            request_id=base["request_id"], answer=res.answer, coverage=res.coverage,
            latency_ms=latency,
            citations=[CitationOut(source=c.source, title=c.title, url=c.url, quote=c.quote,
                                   quote_verified=c.quote_verified,
                                   retrieved_at=retrieved_at.get(
                                       c.chunk_id.split("#")[0], "")[:10])
                       for c in res.citations if c.chunk_id],  # drop citations to unknown ids
        )

    def start(body, request: Request, event: str) -> tuple[dict, float]:
        ip = client_ip(request, cfg.api.trust_forwarded_for)
        base = {"event": event, "request_id": uuid.uuid4().hex[:12],
                "client": hash_ip(ip, salt), "question": body.question}
        admit(ip, base)
        return base, time.perf_counter()

    # A plain `def` (not async): the pipeline is blocking (torch + HTTP), so FastAPI
    # runs it in a thread pool and the event loop stays free for other requests.
    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request) -> AskResponse:
        base, t0 = start(body, request, "ask")
        try:
            res = app.state.pipeline.answer(body.question)
        except Exception as e:  # upstream API outage, timeout, etc.
            log_failure(base, e, t0)
            raise HTTPException(502, "The answer service is temporarily unavailable.") from e
        return finish(res, base, t0)

    @app.post("/ask/stream", responses={200: {"content": {"text/event-stream": {}}}})
    def ask_stream(body: AskRequest, request: Request) -> StreamingResponse:
        """Same as /ask, as Server-Sent Events: `delta` events carry draft answer text
        while it is written (~6 s of generation otherwise shows nothing), then one
        `done` event carries the full checked AskResponse, which replaces the draft.
        On failure a single `error` event is sent. Rate-limit and budget refusals
        happen before the stream opens, as normal 429/503 responses."""
        base, t0 = start(body, request, "ask_stream")
        events: queue.Queue = queue.Queue()

        def work() -> None:
            try:
                res = app.state.pipeline.answer(
                    body.question, on_text=lambda t: events.put(("delta", {"text": t})))
                events.put(("done", finish(res, base, t0).model_dump()))
            except Exception as e:
                log_failure(base, e, t0)
                events.put(("error", {"status": 502, "detail": "The answer service is "
                                                               "temporarily unavailable."}))
            finally:
                events.put(None)

        # The worker runs to completion even if the client disconnects, so the cost
        # is still charged to the budget and logged.
        threading.Thread(target=work, daemon=True).start()

        def sse():
            while (item := events.get()) is not None:
                name, data = item
                yield f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app


def __getattr__(name: str):
    # `uvicorn visaguide.api.main:app` builds the real app on first access, so that
    # importing this module (e.g. in tests) doesn't load models or need an API key.
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
