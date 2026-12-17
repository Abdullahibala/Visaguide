"""Configuration: non-secret settings from YAML, secrets from environment / .env.

Why split them? The YAML is committed so every experiment is reproducible from git;
secrets must never be committed, so they only come from the environment.
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
# Put .env values into os.environ (where SDKs look for keys). override=False: real
# environment variables win, which is how secrets arrive in Docker / Cloud Run.
load_dotenv(ROOT / ".env", override=False)


class Paths(BaseModel):
    sources: Path
    raw_dir: Path
    processed: Path
    manifest: Path
    index_dir: Path

    def resolve(self) -> "Paths":
        return Paths(**{k: ROOT / v for k, v in self.model_dump().items()})


class IngestCfg(BaseModel):
    user_agent: str
    timeout_s: float = 30
    delay_per_domain_s: float = 2.0
    min_chars: int = 400


class FixedChunkCfg(BaseModel):
    size_words: int = 200
    overlap_words: int = 40


class StructureChunkCfg(BaseModel):
    max_words: int = 200
    min_words: int = 40


class ChunkingCfg(BaseModel):
    fixed: FixedChunkCfg = FixedChunkCfg()
    structure: StructureChunkCfg = StructureChunkCfg()


class RetrievalCfg(BaseModel):
    embedding_model: str
    query_prefix: str = ""
    # Some models (e5) are trained with a prefix on passages too ("passage: ").
    # It is applied when the index is built, so build and query must agree.
    passage_prefix: str = ""
    reranker_model: str
    # onnx: ONNX Runtime, starts fast (serving). torch: sentence-transformers.
    model_backend: Literal["onnx", "torch"] = "torch"
    candidates: int = 50
    rrf_k: int = 60
    rrf_weights: list[float] = [1.0, 1.0]  # [dense, bm25]
    rerank_top_n: int = 30
    default_chunking: str = "structure"
    default_mode: str = "dense_rerank"
    top_k: int = 5


class LLMCfg(BaseModel):
    provider: str = "anthropic"
    model: str
    effort: str = "medium"
    max_tokens: int = 16000
    fallbacks: bool = True


class Price(BaseModel):
    input: float
    output: float
    cache_read: float = 0.0
    cache_write: float = 0.0


class ApiCfg(BaseModel):
    max_question_chars: int = 500
    rate_limit_per_minute: int = 5
    rate_limit_per_day: int = 40
    daily_budget_usd: float = 2.0
    log_path: Path = Path("logs/queries.jsonl")
    # How many trusted proxies append to X-Forwarded-For in front of the app. 0 = use
    # the TCP peer address and ignore the header (any client can write it). Cloud Run
    # without a load balancer: 1. Behind a Google external Application Load Balancer:
    # 2. Overridden by the TRUSTED_PROXY_HOPS environment variable.
    trusted_proxy_hops: int = 0
    # Answers generated at once; more get 503 "busy". Bounds threads, memory and the
    # money that can be in flight.
    max_concurrent_answers: int = 4
    # Upper bound on prompt size, for the worst-case cost reserved per request
    # (largest prompt seen in evaluation: 4,816 tokens).
    worst_case_input_tokens: int = 6000


class Config(BaseModel):
    paths: Paths
    ingest: IngestCfg
    chunking: ChunkingCfg
    retrieval: RetrievalCfg
    generation: LLMCfg
    judge: LLMCfg
    api: ApiCfg = ApiCfg()
    pricing_usd_per_mtok: dict[str, Price] = {}


class Secrets(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")
    anthropic_api_key: str = ""
    # Salt for hashing client IPs in logs. Without a secret salt, the hash of an IPv4
    # address can be reversed by brute force (there are only 2^32 addresses).
    ip_hash_salt: str = "dev-only-salt-change-me"


DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base` (override wins; dicts merge)."""
    out = dict(base)
    for k, v in override.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(
            out.get(k), dict) else v
    return out


def read_config_yaml(path: Path) -> dict:
    """Read a config YAML. A top-level `base:` key names another YAML (relative to this
    file) that is loaded first; this file then overrides only the keys it sets. That
    lets an opt-in variant (e.g. configs/multilingual.yaml) change a few settings
    without copying the whole default config."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    base = raw.pop("base", None)
    if base:
        raw = deep_merge(read_config_yaml(Path(path).parent / base), raw)
    return raw


@lru_cache
def load_config(path: str | Path | None = None) -> Config:
    """Load the config. Without `path`, the VISAGUIDE_CONFIG environment variable (if
    set) names the file, else configs/default.yaml. Relative paths resolve from ROOT."""
    path = Path(path or os.environ.get("VISAGUIDE_CONFIG") or DEFAULT_CONFIG)
    if not path.is_absolute():
        path = ROOT / path
    cfg = Config(**read_config_yaml(path))
    cfg.paths = cfg.paths.resolve()
    return cfg
