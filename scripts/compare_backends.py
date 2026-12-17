"""Check that the ONNX serving backend retrieves the same chunks as the torch one.

Usage (needs the `torch` extra and a built index):
    python scripts/compare_backends.py

Runs every question in eval/testset.jsonl and eval/stress.jsonl through dense_rerank
with both backends, against the same index. No LLM calls, no spend.
"""

import json
import sys
import time

import numpy as np

from visaguide.config import ROOT, load_config
from visaguide.retrieval.retriever import Retriever


def main() -> None:
    cfg = load_config()
    r = cfg.retrieval
    questions = [json.loads(line)["question"]
                 for name in ("testset.jsonl", "stress.jsonl")
                 for line in (ROOT / "eval" / name).open(encoding="utf-8")]
    index = cfg.paths.index_dir / r.default_chunking
    runs, secs, vectors = {}, {}, {}
    for backend in ("torch", "onnx"):
        ret = Retriever.load(index, r.model_copy(update={"model_backend": backend}))
        ret.search(questions[0], "dense_rerank", r.top_k)    # warm up
        vectors[backend] = ret.dense.encoder.encode_passages([c.embed_text() for c in ret.chunks])
        t0 = time.perf_counter()
        runs[backend] = [ret.search(q, "dense_rerank", r.top_k) for q in questions]
        secs[backend] = (time.perf_counter() - t0) / len(questions)

    a, b = runs["torch"], runs["onnx"]
    ids = [([h.chunk.chunk_id for h in x], [h.chunk.chunk_id for h in y])
           for x, y in zip(a, b, strict=True)]
    same_order = sum(x == y for x, y in ids)
    same_set = sum(set(x) == set(y) for x, y in ids)
    drift = max(abs(h.score - g.score) for x, y in zip(a, b, strict=True)
                for h, g in zip(x, y, strict=True))
    cos = (vectors["torch"] * vectors["onnx"]).sum(axis=1)
    print(f"questions: {len(ids)}   top-{r.top_k} same chunks: {same_set}   "
          f"same order: {same_order}")
    print(f"max score difference: {drift:.2e}")
    print(f"passage embeddings ({len(cos)}): min cosine torch vs onnx {np.min(cos):.6f}")
    print("retrieval per question: " + ", ".join(f"{k} {v * 1000:.0f} ms" for k, v in secs.items()))
    sys.exit(same_order != len(ids))


if __name__ == "__main__":
    main()
