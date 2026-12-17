"""API tests with a fake pipeline: no models, no API key, no network, fast."""

import io
import json
import re
import threading

import pytest
from fastapi.testclient import TestClient

from visaguide.api.main import client_ip, create_app
from visaguide.api.querylog import QueryLogger, hash_ip
from visaguide.api.ratelimit import DailyBudget, RateLimiter, rate_key
from visaguide.config import Secrets, load_config
from visaguide.generation.answer import AnswerResult, Citation
from visaguide.generation.llm import Usage


class FakePipeline:
    mode, top_k = "dense_rerank", 8
    retrieved_at = {"d1": "2026-11-18T10:00:00+00:00"}

    class retriever:
        chunks = [object()] * 3

    def __init__(self, cost=0.03, fail=False):
        self.cost, self.fail, self.questions = cost, fail, []

    def answer(self, question, on_text=None):
        self.questions.append(question)
        if self.fail:
            raise TimeoutError("upstream timed out")
        if on_text:
            for piece in ("You need ", "€11,904 ", "[S1]."):
                on_text(piece)
        return AnswerResult(
            question=question, answer="You need €11,904 [S1].", refused=False, coverage="full",
            citations=[
                Citation("S1", "d1#s0001", "https://x/d1", "Student visa", "11,904 euros", True),
                Citation("S9", "", "", "", "made up", False),     # unknown id: must be dropped
            ],
            retrieved=[{"chunk_id": "d1#s0001", "doc_id": "d1", "start": 0, "end": 10,
                        "title": "Student visa", "url": "https://x/d1", "score": 0.9}],
            model="claude-opus-5-5", stop_reason="end_turn",
            usage=Usage(input_tokens=1000, output_tokens=100), cost_usd=self.cost,
            timings_ms={"retrieval": 5.0, "generation": 50.0, "total": 55.0})


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def make_client(tmp_path):
    def make(pipeline=None, per_minute=5, per_day=40, budget_usd=2.0, clock=None,
             proxy_hops=1, **api):
        # The tests act as clients behind one trusted proxy, so X-Forwarded-For
        # identifies them (the default config trusts no proxy).
        cfg = load_config().model_copy(deep=True)
        cfg.api.trusted_proxy_hops = proxy_hops
        for k, v in api.items():
            setattr(cfg.api, k, v)
        stream = io.StringIO()
        app = create_app(
            cfg=cfg, pipeline=pipeline or FakePipeline(),
            limiter=RateLimiter(per_minute, per_day, clock=clock or Clock()),
            budget=DailyBudget(budget_usd), logger=QueryLogger(tmp_path / "q.jsonl", stream=stream))
        client = TestClient(app)
        client.__enter__()  # runs the lifespan (startup)
        client.log_stream, client.log_file = stream, tmp_path / "q.jsonl"
        return client
    return make


def ask(client, q="How much money do I need?", ip="203.0.113.7"):
    return client.post("/ask", json={"question": q}, headers={"X-Forwarded-For": ip})


def test_health(make_client):
    r = make_client().get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["index_chunks"] == 3
    assert body["retrieval"].endswith("dense_rerank/top8")
    assert body["budget"]["limit_usd"] == 2.0


def test_ask_returns_answer_and_only_known_citations(make_client):
    r = ask(make_client())
    assert r.status_code == 200
    body = r.json()
    assert body["coverage"] == "full" and "11,904" in body["answer"]
    assert [c["source"] for c in body["citations"]] == ["S1"]
    assert body["citations"][0]["retrieved_at"] == "2026-11-18"
    assert "not legal advice" in body["disclaimer"]


@pytest.mark.parametrize("question", ["", "  ", "hi", "x" * 501])
def test_ask_rejects_invalid_questions(make_client, question):
    assert ask(make_client(), q=question).status_code == 422


def test_question_whitespace_is_normalised(make_client):
    pipe = FakePipeline()
    ask(make_client(pipeline=pipe), q="  How   much\n money?  ")
    assert pipe.questions == ["How much money?"]


def test_rate_limit_per_minute_then_recovers(make_client):
    clock = Clock()
    client = make_client(per_minute=2, clock=clock)
    assert ask(client).status_code == 200
    assert ask(client).status_code == 200
    r = ask(client)
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0
    assert ask(client, ip="198.51.100.1").status_code == 200   # other clients unaffected
    clock.t += 61
    assert ask(client).status_code == 200                      # window has passed


def test_rate_limit_per_day(make_client):
    clock = Clock()
    client = make_client(per_minute=100, per_day=3, clock=clock)
    for _ in range(3):
        assert ask(client).status_code == 200
        clock.t += 120
    assert ask(client).status_code == 429


def worst_case_usd():
    cfg = load_config()
    prices = cfg.pricing_usd_per_mtok.values()
    return (cfg.api.worst_case_input_tokens * max(p.input for p in prices)
            + cfg.generation.max_tokens * max(p.output for p in prices)) / 1_000_000


def test_budget_reserves_worst_case_so_it_cannot_be_overshot(make_client):
    w = worst_case_usd()
    client = make_client(pipeline=FakePipeline(cost=w), budget_usd=1.5 * w)
    assert ask(client, ip="1.1.1.1").status_code == 200   # spent w
    r = ask(client, ip="2.2.2.2")                         # w + w > 1.5w: refused up front
    assert r.status_code == 503 and "budget" in r.json()["detail"]


def test_budget_charges_the_actual_cost(make_client):
    w = worst_case_usd()
    client = make_client(pipeline=FakePipeline(cost=0.03), budget_usd=w + 0.05)
    assert ask(client, ip="1.1.1.1").status_code == 200   # reserve w, charge 0.03
    assert ask(client, ip="2.2.2.2").status_code == 200   # 0.03 + w fits; charge 0.03
    assert ask(client, ip="3.3.3.3").status_code == 503   # 0.06 + w doesn't
    status = client.get("/health").json()["budget"]
    assert status["spent_usd"] == 0.06 and status["reserved_usd"] == 0.0


def test_failed_or_unpriced_answers_are_charged_the_worst_case(make_client):
    w = worst_case_usd()
    client = make_client(pipeline=FakePipeline(fail=True))
    assert ask(client).status_code == 502
    assert client.get("/health").json()["budget"]["spent_usd"] == round(w, 4)
    client = make_client(pipeline=FakePipeline(cost=None))   # model missing from pricing
    assert ask(client).status_code == 200
    assert client.get("/health").json()["budget"]["spent_usd"] == round(w, 4)


class BlockingPipeline(FakePipeline):
    def __init__(self):
        super().__init__()
        self.entered, self.release = threading.Event(), threading.Event()

    def answer(self, question, on_text=None):
        self.entered.set()
        self.release.wait(5)
        return super().answer(question, on_text)


def test_concurrent_answers_are_capped(make_client):
    pipe = BlockingPipeline()
    client = make_client(pipeline=pipe, max_concurrent_answers=1)
    first = threading.Thread(target=ask, args=(client,), kwargs={"ip": "1.1.1.1"})
    first.start()
    assert pipe.entered.wait(5)
    r = ask(client, ip="2.2.2.2")                         # the only slot is taken
    assert r.status_code == 503 and "busy" in r.json()["detail"] and r.headers["Retry-After"]
    pipe.release.set()
    first.join(5)
    assert ask(client, ip="2.2.2.2").status_code == 200   # slot and reservation released
    assert client.get("/health").json()["budget"]["reserved_usd"] == 0.0


def test_budget_resets_on_a_new_day():
    day = {"d": "2026-11-19"}
    b = DailyBudget(0.05, today=lambda: day["d"])
    b.add(0.06)
    assert not b.available()
    day["d"] = "2026-11-20"
    assert b.available() and b.status()["spent_usd"] == 0.0


def test_upstream_failure_returns_502_and_is_logged(make_client):
    client = make_client(pipeline=FakePipeline(fail=True))
    r = ask(client)
    assert r.status_code == 502 and "temporarily unavailable" in r.json()["detail"]
    rec = json.loads(client.log_file.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["status"] == 502 and "TimeoutError" in rec["error"]


def test_query_log_has_retrieval_latency_cost_and_no_raw_ip(make_client):
    client = make_client()
    ask(client, ip="203.0.113.7")
    rec = json.loads(client.log_file.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["status"] == 200 and rec["cost_usd"] == 0.03
    assert rec["retrieved"][0]["chunk_id"] == "d1#s0001"
    assert rec["timings_ms"]["generation"] == 50.0 and "endpoint_total" in rec["timings_ms"]
    assert rec["usage"]["input_tokens"] == 1000
    assert "203.0.113.7" not in client.log_file.read_text(encoding="utf-8")
    assert "203.0.113.7" not in client.log_stream.getvalue()   # stdout copy too
    assert rec["client"] == hash_ip("203.0.113.7", Secrets().ip_hash_salt)


def test_client_ip_counts_trusted_proxy_hops_from_the_right():
    class Req:
        # 6.6.6.6 was written by the client (forgeable); 203.0.113.7 was appended by
        # the first proxy, 10.1.1.1 by a load balancer in front of it.
        headers = {"x-forwarded-for": "6.6.6.6, 203.0.113.7, 10.1.1.1"}
        client = type("C", (), {"host": "10.0.0.1"})
    assert client_ip(Req, proxy_hops=0) == "10.0.0.1"         # header ignored by default
    assert client_ip(Req, proxy_hops=1) == "10.1.1.1"
    assert client_ip(Req, proxy_hops=2) == "203.0.113.7"
    assert client_ip(Req, proxy_hops=5) == "10.0.0.1"         # fewer entries than hops


def test_forged_forwarded_for_is_ignored_without_a_trusted_proxy(make_client):
    client = make_client(proxy_hops=0, per_minute=1)
    assert ask(client, ip="1.1.1.1").status_code == 200
    assert ask(client, ip="2.2.2.2").status_code == 429       # same real client, new header


def test_ipv6_clients_are_limited_per_64_block():
    assert rate_key("2001:db8:1:2::1") == rate_key("2001:db8:1:2:ffff::9") == "2001:db8:1:2::/64"
    assert rate_key("2001:db8:1:3::1") != rate_key("2001:db8:1:2::1")
    assert rate_key("::ffff:203.0.113.7") == "203.0.113.7" == rate_key("203.0.113.7")
    assert rate_key("testclient") == "testclient"


def test_page_has_security_headers_and_a_strict_csp(make_client):
    r = make_client().get("/")
    csp = r.headers["content-security-policy"]
    assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp
    assert "unsafe-inline" not in csp
    assert len(re.findall(r"'sha256-[A-Za-z0-9+/=]+'", csp)) == 2   # the inline script + style
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
    assert make_client().get("/health").headers["x-content-type-options"] == "nosniff"


def test_production_refuses_the_default_salt(monkeypatch):
    monkeypatch.setenv("K_SERVICE", "visaguide")
    monkeypatch.setenv("IP_HASH_SALT", "dev-only-salt-change-me")
    with pytest.raises(RuntimeError, match="IP_HASH_SALT"):
        create_app(cfg=load_config(), pipeline=FakePipeline())
    monkeypatch.setenv("IP_HASH_SALT", "a-long-random-production-secret")
    create_app(cfg=load_config(), pipeline=FakePipeline())


def test_index_page_served(make_client):
    r = make_client().get("/")
    assert r.status_code == 200 and "VisaGuide" in r.text and "textContent" in r.text


def sse_events(text):
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def ask_stream(client, q="How much money do I need?", ip="203.0.113.7"):
    return client.post("/ask/stream", json={"question": q}, headers={"X-Forwarded-For": ip})


def test_stream_sends_deltas_then_checked_answer(make_client):
    client = make_client()
    r = ask_stream(client)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = sse_events(r.text)
    deltas = "".join(d["text"] for name, d in events if name == "delta")
    assert deltas == "You need €11,904 [S1]."
    name, done = events[-1]
    assert name == "done" and done["coverage"] == "full"
    assert [c["source"] for c in done["citations"]] == ["S1"]      # unknown id dropped
    rec = json.loads(client.log_file.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["event"] == "ask_stream" and rec["status"] == 200 and rec["cost_usd"] == 0.03


def test_stream_shares_rate_limit_and_budget_with_ask(make_client):
    client = make_client(per_minute=1)
    assert ask(client).status_code == 200
    r = ask_stream(client)
    assert r.status_code == 429 and "Retry-After" in r.headers     # before the stream opens
    w = worst_case_usd()
    client = make_client(pipeline=FakePipeline(cost=w), budget_usd=1.5 * w)
    assert ask_stream(client, ip="1.1.1.1").status_code == 200
    assert ask_stream(client, ip="2.2.2.2").status_code == 503


def test_stream_upstream_failure_sends_error_event(make_client):
    client = make_client(pipeline=FakePipeline(fail=True))
    events = sse_events(ask_stream(client).text)
    assert events == [("error", {"status": 502,
                                 "detail": "The answer service is temporarily unavailable."})]
    rec = json.loads(client.log_file.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["status"] == 502 and "TimeoutError" in rec["error"]


# ---- cold start: the app serves pages while the models load ----
def slow_app(tmp_path, load):
    log = QueryLogger(tmp_path / "q.jsonl", stream=io.StringIO())
    return TestClient(create_app(cfg=load_config(), logger=log, load=load))


def test_page_is_served_while_models_load_and_questions_wait(tmp_path):
    gate = threading.Event()

    def load():
        gate.wait(10)
        return FakePipeline()

    with slow_app(tmp_path, load) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").json()["status"] == "loading"
        threading.Timer(0.3, gate.set).start()
        assert ask(client).status_code == 200      # waited for the load
        assert client.get("/ready").json() == {"status": "ok"}
        assert client.get("/health").json()["status"] == "ok"


def test_failed_model_load_is_reported_and_costs_nothing(tmp_path):
    def load():
        raise RuntimeError("no index")

    with slow_app(tmp_path, load) as client:
        assert client.get("/ready").status_code == 503
        assert client.get("/").status_code == 200
        assert ask(client).status_code == 502
        health = client.get("/health").json()
        assert health["status"] == "error"
        assert health["budget"]["spent_usd"] == 0
