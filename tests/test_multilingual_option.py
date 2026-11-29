"""Opt-in multilingual retrieval: layered configs, passage prefixes, index/config checks.

No model downloads: the encoder is tested with a stub model, the retriever with a
fake encoder.
"""

import json

import numpy as np
import pytest

from visaguide.config import ROOT, deep_merge, load_config, read_config_yaml
from visaguide.retrieval.dense import DenseRetriever, SentenceTransformerEncoder
from visaguide.retrieval.retriever import Retriever

# ---------------- layered config ----------------


def test_deep_merge_overrides_leaves_and_keeps_siblings():
    base = {"a": 1, "r": {"model": "x", "k": 5}, "l": [1, 2]}
    out = deep_merge(base, {"r": {"model": "y"}, "l": [3]})
    assert out == {"a": 1, "r": {"model": "y", "k": 5}, "l": [3]}
    assert base["r"]["model"] == "x"  # input not mutated


def test_read_config_yaml_follows_base_relative_to_file(tmp_path):
    (tmp_path / "base.yaml").write_text("retrieval:\n  model: a\n  k: 5\nother: 1\n",
                                        encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "child.yaml").write_text(
        "base: ../base.yaml\nretrieval:\n  model: b\n", encoding="utf-8")
    raw = read_config_yaml(tmp_path / "sub" / "child.yaml")
    assert raw == {"retrieval": {"model": "b", "k": 5}, "other": 1}


def test_multilingual_config_is_opt_in_and_layers_on_default():
    default = load_config()
    ml = load_config("configs/multilingual.yaml")
    # The default stays English and keeps the index the server uses.
    assert default.retrieval.embedding_model == "BAAI/bge-small-en-v1.5"
    assert default.retrieval.passage_prefix == ""
    assert default.paths.index_dir == ROOT / "data" / "index"
    # The variant changes the retriever and writes to its own index folder ...
    assert ml.retrieval.embedding_model.startswith("intfloat/multilingual-e5")
    assert ml.retrieval.query_prefix == "query: "
    assert ml.retrieval.passage_prefix == "passage: "
    assert ml.paths.index_dir != default.paths.index_dir
    # ... and inherits everything else from the default.
    assert ml.generation == default.generation
    assert ml.retrieval.top_k == default.retrieval.top_k


def test_env_var_selects_config(monkeypatch):
    load_config.cache_clear()
    try:
        monkeypatch.setenv("VISAGUIDE_CONFIG", "configs/multilingual.yaml")
        assert load_config().retrieval.passage_prefix == "passage: "
    finally:
        monkeypatch.delenv("VISAGUIDE_CONFIG", raising=False)
        load_config.cache_clear()
    assert load_config().retrieval.passage_prefix == ""


# ---------------- encoder prefixes ----------------


class StubModel:
    def __init__(self):
        self.seen = []

    def encode(self, texts, **kw):
        self.seen.extend(texts)
        return np.ones((len(texts), 4), dtype=np.float32) / 2


def make_encoder(query_prefix, passage_prefix):
    enc = SentenceTransformerEncoder.__new__(SentenceTransformerEncoder)  # skip model load
    enc.model, enc.query_prefix, enc.passage_prefix = StubModel(), query_prefix, passage_prefix
    return enc


def test_e5_style_prefixes_applied_to_each_side():
    enc = make_encoder("query: ", "passage: ")
    enc.encode_passages(["Anmeldung innerhalb von 14 Tagen"])
    enc.encode_queries(["How long do I have to register?"])
    assert enc.model.seen == ["passage: Anmeldung innerhalb von 14 Tagen",
                              "query: How long do I have to register?"]


def test_default_has_no_passage_prefix():
    enc = make_encoder("Represent: ", "")
    enc.encode_passages(["text"])
    assert enc.model.seen == ["text"]


# ---------------- index / config consistency ----------------


class FakeEncoder:
    def encode_passages(self, texts):
        return np.eye(len(texts), 8, dtype=np.float32)

    encode_queries = encode_passages


def write_index(tmp_path, meta_extra):
    chunk = {"chunk_id": "d#0", "doc_id": "d", "start": 0, "end": 4, "text": "text",
             "heading": "", "title": "T", "url": "u", "country": "germany"}
    (tmp_path / "chunks.jsonl").write_text(json.dumps(chunk) + "\n", encoding="utf-8")
    DenseRetriever.build(FakeEncoder(), ["text"]).save(tmp_path / "dense.faiss")
    meta = {"embedding_model": "m", **meta_extra}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def cfg_with(passage_prefix):
    cfg = load_config().retrieval.model_copy()
    cfg.embedding_model, cfg.passage_prefix = "m", passage_prefix
    return cfg


def test_load_rejects_passage_prefix_mismatch(tmp_path):
    write_index(tmp_path, {"passage_prefix": "passage: "})
    with pytest.raises(ValueError, match="passage_prefix"):
        Retriever.load(tmp_path, cfg_with(""), encoder=FakeEncoder())


def test_load_accepts_old_index_without_prefix_key(tmp_path):
    write_index(tmp_path, {})  # indexes built before the option existed
    r = Retriever.load(tmp_path, cfg_with(""), encoder=FakeEncoder())
    assert len(r.chunks) == 1
    with pytest.raises(ValueError, match="passage_prefix"):
        Retriever.load(tmp_path, cfg_with("passage: "), encoder=FakeEncoder())
