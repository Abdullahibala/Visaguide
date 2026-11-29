"""FastAPI app: POST /ask, POST /ask/stream, GET /health, and the web UI at /.

Run locally:   uvicorn visaguide.api.main:app --port 8080
Interactive API docs (generated from the Pydantic models): http://localhost:8080/docs

create_app() takes its collaborators (pipeline, limiter, budget, logger) as
arguments, so the tests can inject fakes: no models, no API key, no network.
"""

import base64
import hashlib
import json
import os
import queue
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from visaguide.api.querylog import QueryLogger, hash_ip
from visaguide.api.ratelimit import DailyBudget, RateLimiter, rate_key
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


DEFAULT_SALT = "dev-only-salt-change-me"


def client_ip(request: Request, proxy_hops: int) -> str:
    """The client's address, for rate limiting and the (hashed) log.

    Each trusted proxy appends the address it received the request from to
    X-Forwarded-For; anything to the left of those entries was written by the client
    and can be forged. With `proxy_hops` trusted proxies, the real client is therefore
    the `proxy_hops`-th entry from the right. With 0, the header is ignored and the TCP
    peer is used: trusting it without a proxy would let any client pick its own
    rate-limit key."""
    peer = request.client.host if request.client else "unknown"
    if proxy_hops <= 0:
        return peer
    parts = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",")
             if p.strip()]
    return parts[-proxy_hops] if len(parts) >= proxy_hops else peer


def page_csp(html: str) -> str:
    """A strict Content-Security-Policy for the single-file UI: only its own inline
    script and stylesheet (by hash), requests to this origin, no framing."""
    def hashes(tag: str) -> str:
        return " ".join(
            "'sha256-" + base64.b64encode(hashlib.sha256(m.encode()).digest()).decode() + "'"
            for m in re.findall(rf"<{tag}>(.*?)</{tag}>", html, re.S))
    return ("default-src 'none'; "
            f"script-src {hashes('script')}; style-src {hashes('style')}; "
            "img-src 'self' data:; connect-src 'self'; base-uri 'none'; "
            "form-action 'none'; frame-ancestors 'none'")


def create_app(cfg: Config | None = None, pipeline=None, limiter: RateLimiter | None = None,
               budget: DailyBudget | None = None, logger: QueryLogger | None = None) -> FastAPI:
    cfg = cfg or load_config()
    salt = Secrets().ip_hash_salt
    if os.environ.get("K_SERVICE") or os.environ.get("VISAGUIDE_ENV") == "production":
        # Cloud Run sets K_SERVICE. With the public default salt, logged IPv4 hashes
        # could be reversed by brute force, so refuse to start instead.
        if salt == DEFAULT_SALT or len(salt) < 16:
            raise RuntimeError("Set IP_HASH_SALT to a long random secret in production.")
    proxy_hops = int(os.environ.get("TRUSTED_PROXY_HOPS", cfg.api.trusted_proxy_hops))
    # Worst-case generation cost of one request, reserved from the budget up front:
    # the largest allowed prompt and output at the most expensive configured price.
    prices = list(cfg.pricing_usd_per_mtok.values())
    worst_usd = (cfg.api.worst_case_input_tokens * max((p.input for p in prices), default=0)
                 + cfg.generation.max_tokens * max((p.output for p in prices), default=0)
                 ) / 1_000_000
    slots = threading.BoundedSemaphore(cfg.api.max_concurrent_answers)
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    csp = page_csp(html)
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

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path == "/":
            response.headers["Content-Security-Policy"] = csp
        return response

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

    class Held:
        """An admitted request: one concurrency slot plus a budget reservation.
        `settle` releases both exactly once, charging the actual cost (worst case if
        unknown); call it on every exit path."""

        def __init__(self):
            self.lock, self.done, self.charged = threading.Lock(), False, None

        def settle(self, cost_usd: float | None) -> float | None:
            with self.lock:
                if not self.done:
                    self.done = True
                    self.charged = budget.settle(worst_usd, cost_usd)
                    slots.release()
            return self.charged

    def admit(ip: str, base: dict) -> Held:
        """Rate limit, concurrency and budget checks, shared by /ask and /ask/stream."""
        allowed, retry_after = limiter.check(rate_key(ip))
        if not allowed:
            logger.log({**base, "status": 429})
            raise HTTPException(429, "Too many questions from you right now. "
                                     "Please try again later.",
                                headers={"Retry-After": str(retry_after)})
        if not slots.acquire(blocking=False):
            logger.log({**base, "status": 503, "reason": "busy"})
            raise HTTPException(503, "VisaGuide is busy answering other questions. "
                                     "Please try again in a moment.",
                                headers={"Retry-After": "10"})
        if not budget.reserve(worst_usd):
            slots.release()
            logger.log({**base, "status": 503, "reason": "budget", "budget": budget.status()})
            raise HTTPException(503, "The demo has reached today's usage budget. "
                                     "Please try again tomorrow.")
        return Held()

    def log_failure(base: dict, e: Exception, t0: float, charged: float | None) -> None:
        logger.log({**base, "status": 502, "error": f"{type(e).__name__}: {e}",
                    "charged_usd": charged,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})

    def finish(res, base: dict, t0: float, charged: float | None) -> AskResponse:
        """Log the query and build the response (the budget is already settled)."""
        latency = round((time.perf_counter() - t0) * 1000, 1)
        logger.log({
            **base, "status": 200, "coverage": res.coverage, "model": res.model,
            "retrieved": [{"chunk_id": r["chunk_id"], "score": r["score"]} for r in res.retrieved],
            "citations": [{"source": c.source, "chunk_id": c.chunk_id,
                           "quote_verified": c.quote_verified} for c in res.citations],
            "timings_ms": {**res.timings_ms, "endpoint_total": latency},
            "usage": asdict(res.usage), "cost_usd": res.cost_usd, "charged_usd": charged,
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

    def start(body, request: Request, event: str) -> tuple[dict, float, Held]:
        ip = client_ip(request, proxy_hops)
        base = {"event": event, "request_id": uuid.uuid4().hex[:12],
                "client": hash_ip(rate_key(ip), salt), "question": body.question}
        held = admit(ip, base)
        return base, time.perf_counter(), held

    # A plain `def` (not async): the pipeline is blocking (torch + HTTP), so FastAPI
    # runs it in a thread pool and the event loop stays free for other requests.
    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest, request: Request) -> AskResponse:
        base, t0, held = start(body, request, "ask")
        try:
            res = app.state.pipeline.answer(body.question)
        except Exception as e:  # upstream API outage, timeout, etc.
            log_failure(base, e, t0, held.settle(None))
            raise HTTPException(502, "The answer service is temporarily unavailable.") from e
        return finish(res, base, t0, held.settle(res.cost_usd))

    @app.post("/ask/stream", responses={200: {"content": {"text/event-stream": {}}}})
    def ask_stream(body: AskRequest, request: Request) -> StreamingResponse:
        """Same as /ask, as Server-Sent Events: `delta` events carry draft answer text
        while it is written (~6 s of generation otherwise shows nothing), then one
        `done` event carries the full checked AskResponse, which replaces the draft.
        On failure a single `error` event is sent. Rate-limit and budget refusals
        happen before the stream opens, as normal 429/503 responses."""
        base, t0, held = start(body, request, "ask_stream")
        events: queue.Queue = queue.Queue()

        def work() -> None:
            try:
                res = app.state.pipeline.answer(
                    body.question, on_text=lambda t: events.put(("delta", {"text": t})))
                charged = held.settle(res.cost_usd)
                events.put(("done", finish(res, base, t0, charged).model_dump()))
            except Exception as e:
                # A stream that fails midway may already have been billed, so an
                # unknown cost is charged at the reserved worst case.
                log_failure(base, e, t0, held.settle(None))
                events.put(("error", {"status": 502, "detail": "The answer service is "
                                                               "temporarily unavailable."}))
            finally:
                held.settle(None)
                events.put(None)

        # The worker runs to completion even if the client disconnects, so the cost
        # is still charged to the budget and logged. It holds one of the
        # max_concurrent_answers slots, so the number of workers is bounded.
        try:
            threading.Thread(target=work, daemon=True).start()
        except Exception:
            held.settle(0.0)
            raise

        def sse():
            while (item := events.get()) is not None:
                name, data = item
                yield f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    @app.get("/", include_in_schema=False)
    def index() -> HTMLResponse:
        return HTMLResponse(html)   # read once at startup; the CSP hashes match it

    return app


def __getattr__(name: str):
    # `uvicorn visaguide.api.main:app` builds the real app on first access, so that
    # importing this module (e.g. in tests) doesn't load models or need an API key.
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
