"""Streaming tests: the incremental JSON answer extractor and the parse of streamed replies."""

import json
import random

import pytest

from visaguide.generation.answer import RAGPipeline
from visaguide.generation.llm import LLMResponse, Usage, parse_json_text
from visaguide.generation.streaming import AnswerStreamer


def stream_all(raw: str, sizes) -> str:
    got = []
    s = AnswerStreamer(got.append)
    i = 0
    for n in sizes:
        s.feed(raw[i:i + n])
        i += n
    s.feed(raw[i:])
    return "".join(got)


ANSWERS = [
    "You need 11,904 euros [S1].",
    'Quotes "inside", a backslash \\ and a tab\there.\nNew line.',
    "Türkiye, Ömer, ışık, €, 日本 and an emoji 🎓 (surrogate pair).",
    "",
]


@pytest.mark.parametrize("answer", ANSWERS)
@pytest.mark.parametrize("ensure_ascii", [True, False])
def test_streamed_text_equals_parsed_answer_for_any_chunking(answer, ensure_ascii):
    reply = {"answer": answer,
             "citations": [{"source": "S1", "quote": 'the "answer": is here'}],
             "coverage": "full"}
    raw = json.dumps(reply, ensure_ascii=ensure_ascii)
    rng = random.Random(0)
    for _ in range(30):
        sizes = [rng.randint(1, 7) for _ in range(len(raw))]
        assert stream_all(raw, sizes) == answer
    assert stream_all(raw, [1] * len(raw)) == answer       # one char at a time


def test_only_the_top_level_answer_key_is_streamed():
    raw = json.dumps({"citations": [{"source": "S1", "answer": "nested, not this"}],
                      "coverage": "partial", "answer": "this one"})
    assert stream_all(raw, [3] * len(raw)) == "this one"


def test_garbage_never_raises():
    for raw in ["", "not json", '{"answer": "unterminated', '}}]]"answer":"x"', '{"answer": 5}']:
        stream_all(raw, [2] * len(raw))


def test_parse_json_text_joins_blocks_after_a_mid_stream_fallback():
    # Declined partial, then the fallback model's continuation of it.
    data, err = parse_json_text(['{"answer": "You ne', 'ed 11,904 euros", "coverage": "full"}'])
    assert err == "" and data["answer"] == "You need 11,904 euros"
    # A fallback that restarted the reply: the last block alone is the JSON.
    data, err = parse_json_text(['{"answer": "You ne', '{"answer": "Restarted"}'])
    assert data == {"answer": "Restarted"}
    assert parse_json_text([])[0] is None
    assert parse_json_text(["{broken"])[1].startswith("invalid JSON")


class StreamingFakeLLM:
    """Streams its JSON reply in small pieces when asked, like the real client."""

    def __init__(self, data):
        self.data = data

    def generate_json(self, system, user, schema, on_text=None):
        raw = json.dumps(self.data)
        if on_text:
            for i in range(0, len(raw), 5):
                on_text(raw[i:i + 5])
        return LLMResponse(data=self.data, model="claude-opus-5-5", stop_reason="end_turn",
                           usage=Usage(input_tokens=10, output_tokens=10), latency_ms=1)


def test_pipeline_streams_answer_text_and_returns_checked_result(tmp_path):
    from test_generation import Cfg, FakeRetriever  # shared fakes (tests/ is on sys.path)
    m = tmp_path / "manifest.csv"
    m.write_text("doc_id,retrieved_at\nd1,2026-11-18\nd2,2026-11-17\n", encoding="utf-8")
    Cfg.paths.manifest = m
    data = {"answer": "You need 11,904 euros [S1].", "coverage": "full",
            "citations": [{"source": "S1", "quote": "11,904 euros"}]}
    pipe = RAGPipeline(Cfg, FakeRetriever(), llm=StreamingFakeLLM(data))
    pieces = []
    res = pipe.answer("How much?", on_text=pieces.append)
    assert "".join(pieces) == data["answer"] and len(pieces) > 1
    assert res.answer == data["answer"] and res.citations[0].quote_verified
