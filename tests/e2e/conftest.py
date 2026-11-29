"""Fixtures for the browser end-to-end tests of the web UI.

The real FastAPI app (create_app) is served by uvicorn on a free port in a
background thread, with a scripted fake pipeline instead of RAGPipeline: no
models, no API key, no network, no spend. Each test picks a scenario
(`app_server.pipeline.use(...)`) that decides how the fake streams and answers.

Opt-in: `pytest -m e2e` (needs `pip install -e ".[e2e]"` and
`python -m playwright install chromium`). Without Playwright installed these
files are not even collected, so plain `pytest -q` (and CI) is unaffected.
"""

import io
import threading
import time
from dataclasses import dataclass, field

import pytest

from visaguide.api.querylog import QueryLogger
from visaguide.api.ratelimit import DailyBudget
from visaguide.config import load_config

try:
    import playwright  # noqa: F401
except ImportError:  # e2e extra not installed: skip collecting this folder
    collect_ignore_glob = ["test_*.py"]


class ScriptedPipeline:
    """Stands in for RAGPipeline. `script(question, on_text, pipe)` returns an
    AnswerResult or raises; `gate` lets a test hold an answer mid-stream."""

    mode, top_k = "fake", 8
    retrieved_at = {"d1": "2026-11-18T10:00:00+00:00", "d2": "2026-11-20T09:00:00+00:00"}

    class retriever:
        chunks = []

    def __init__(self):
        self.gate = threading.Event()
        self.reset()

    def reset(self):
        self.gate.set()            # free any answer still blocked from a previous test
        self.gate = threading.Event()
        self.questions: list[str] = []
        self.script = None

    def use(self, script):
        self.script = script

    def answer(self, question, on_text=None):
        self.questions.append(question)
        return self.script(question, on_text, self)


class ScriptedLimiter:
    """Allows everything unless a test queues refusals (retry-after seconds)."""

    def __init__(self):
        self.refusals: list[int] = []

    def check(self, ip):
        if self.refusals:
            return False, self.refusals.pop(0)
        return True, 0


class ScriptedBudget(DailyBudget):
    def __init__(self):
        super().__init__(1000.0)
        self.exhausted = False

    def available(self) -> bool:
        return not self.exhausted and super().available()

    def reserve(self, usd: float) -> bool:   # the API admits by reserving the worst case
        return not self.exhausted and super().reserve(usd)


@dataclass
class Server:
    url: str
    pipeline: ScriptedPipeline
    limiter: ScriptedLimiter
    budget: ScriptedBudget
    log: io.StringIO = field(default_factory=io.StringIO)


@pytest.fixture(scope="session")
def app_server(tmp_path_factory):
    import uvicorn

    from visaguide.api.main import create_app

    pipeline, limiter, budget = ScriptedPipeline(), ScriptedLimiter(), ScriptedBudget()
    log = io.StringIO()
    app = create_app(cfg=load_config(), pipeline=pipeline, limiter=limiter, budget=budget,
                     logger=QueryLogger(tmp_path_factory.mktemp("e2e") / "q.jsonl", stream=log))
    # port=0: the OS picks a free port, read back once the socket is bound.
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning",
                                           lifespan="on"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("uvicorn did not start")
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    yield Server(f"http://127.0.0.1:{port}", pipeline, limiter, budget, log)
    pipeline.gate.set()
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture
def server(app_server):
    app_server.pipeline.reset()
    app_server.limiter.refusals.clear()
    app_server.budget.exhausted = False
    yield app_server
    app_server.pipeline.gate.set()


@pytest.fixture(scope="session")
def browser_context_args(browser_context_args):
    # Clipboard access for the "Copy answer" test; a fixed desktop viewport.
    return {**browser_context_args, "permissions": ["clipboard-read", "clipboard-write"],
            "viewport": {"width": 1280, "height": 900}}


@pytest.fixture
def app(page, server):
    """The app's page, freshly loaded, with a fail-on-console-error hook."""
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(server.url + "/")
    yield page
    assert not errors, f"uncaught page errors: {errors}"

