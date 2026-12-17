"""ONNX Runtime versions of the two retrieval models, used for serving.

Same weights as the sentence-transformers classes in dense.py and rerank.py (both
model repos publish an official fp32 ONNX export), without importing torch and
sentence-transformers. Those imports dominated the Cloud Run cold start.
scripts/compare_backends.py checks that both backends return the same chunks.
"""

import json
import os
from pathlib import Path

import numpy as np

MAX_TOKENS = 512    # input limit of both models
BATCH = 32


def _load(model_name: str, extra: tuple[str, ...] = ()):
    """(session, tokenizer, folder) from the Hugging Face cache, downloading if needed."""
    import onnxruntime as ort
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    folder = Path(snapshot_download(
        model_name, allow_patterns=["onnx/model.onnx", "tokenizer.json", "config.json", *extra]))
    opts = ort.SessionOptions()
    # Use the CPUs this process may run on; ONNX Runtime can otherwise count the host's.
    affinity = getattr(os, "sched_getaffinity", None)
    opts.intra_op_num_threads = len(affinity(0)) if affinity else (os.cpu_count() or 1)
    session = ort.InferenceSession(str(folder / "onnx" / "model.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.enable_truncation(MAX_TOKENS)   # pairs: trims the longer text first
    pad_id = json.loads((folder / "config.json").read_text(encoding="utf-8")).get(
        "pad_token_id", 0)
    tok.enable_padding(pad_id=pad_id)
    return session, tok, folder


def _run(session, tok, batch: list) -> np.ndarray:
    enc = tok.encode_batch(batch)
    feeds = {"input_ids": [e.ids for e in enc],
             "attention_mask": [e.attention_mask for e in enc],
             "token_type_ids": [e.type_ids for e in enc]}
    wanted = {i.name for i in session.get_inputs()}
    return session.run(None, {k: np.array(v, dtype=np.int64)
                              for k, v in feeds.items() if k in wanted})[0]


def _by_length(texts: list) -> list[int]:
    """Batch texts of similar length together, so short ones aren't padded to long ones."""
    return sorted(range(len(texts)),
                  key=lambda i: len(texts[i]) if isinstance(texts[i], str)
                  else sum(map(len, texts[i])))


class OnnxEncoder:
    """Bi-encoder with CLS pooling and L2 normalisation (what bge uses)."""

    def __init__(self, model_name: str, query_prefix: str = "", passage_prefix: str = ""):
        self.session, self.tok, folder = _load(model_name, ("1_Pooling/config.json",))
        pooling = json.loads((folder / "1_Pooling" / "config.json").read_text(encoding="utf-8"))
        if not pooling.get("pooling_mode_cls_token"):
            raise ValueError(f"{model_name} doesn't use CLS pooling: set model_backend: torch")
        self.query_prefix, self.passage_prefix = query_prefix, passage_prefix

    def _encode(self, texts: list[str]) -> np.ndarray:
        order, rows = _by_length(texts), [None] * len(texts)
        for s in range(0, len(order), BATCH):
            ids = order[s:s + BATCH]
            cls = _run(self.session, self.tok, [texts[i] for i in ids])[:, 0]
            cls = cls / np.linalg.norm(cls, axis=1, keepdims=True)
            for i, row in zip(ids, cls, strict=True):
                rows[i] = row
        return np.stack(rows).astype(np.float32)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.passage_prefix + t for t in texts])

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([self.query_prefix + t for t in texts])


class OnnxReranker:
    """Cross-encoder; the score is the raw logit, as in rerank.Reranker."""

    def __init__(self, model_name: str):
        self.session, self.tok, _ = _load(model_name)

    def rerank(self, query: str, ids: list[int], texts: list[str],
               k: int) -> list[tuple[int, float]]:
        if not ids:
            return []
        pairs = [(query, texts[i]) for i in ids]
        order, scores = _by_length(pairs), [0.0] * len(pairs)
        for s in range(0, len(order), BATCH):
            part = order[s:s + BATCH]
            logits = _run(self.session, self.tok, [pairs[i] for i in part])[:, 0]
            for i, v in zip(part, logits, strict=True):
                scores[i] = float(v)
        ranked = sorted(zip(ids, scores, strict=True), key=lambda p: -p[1])
        return [(int(i), s) for i, s in ranked[:k]]
