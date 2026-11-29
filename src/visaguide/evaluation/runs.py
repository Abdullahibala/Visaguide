"""Which questions file a results folder was scored against.

A run folder records its questions file in run_config.json: the path (runs since
2026-11-29) and always its SHA-256 prefix. Re-scoring a folder against a different
file silently changes what the numbers mean (e.g. test labels v1 vs v2), so this
resolves the file from the record and refuses a mismatch instead of guessing.
"""

import hashlib
import json
from pathlib import Path

from visaguide.config import ROOT


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def run_config(run_dir: Path) -> dict:
    path = run_dir / "run_config.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def resolve_questions_file(run_dir: Path, cli_path: Path | None = None,
                           search_dir: Path = ROOT / "eval") -> Path:
    """The questions file for `run_dir`: the CLI path if given, else the recorded path,
    else the file in `search_dir` whose hash matches the recorded one. Raises
    ValueError if the chosen file doesn't match the recorded hash, or if nothing
    identifies the file."""
    rc = run_config(run_dir)
    sha, recorded = rc.get("testset_sha256"), rc.get("testset")
    if cli_path is not None:
        path = cli_path if cli_path.is_absolute() else ROOT / cli_path
    elif recorded:
        path = ROOT / Path(recorded.replace("\\", "/"))
    elif sha:
        matches = [p for p in sorted(search_dir.glob("*.jsonl")) if file_sha(p) == sha]
        if not matches:
            raise ValueError(f"{run_dir.name}: no file in {search_dir} matches the recorded "
                             f"questions hash {sha}; pass --testset explicitly")
        path = matches[0]
    else:
        raise ValueError(f"{run_dir.name}: run_config.json doesn't identify its questions "
                         "file; pass --testset explicitly")
    if sha and file_sha(path) != sha:
        raise ValueError(f"{run_dir.name} was scored against questions with hash {sha}, but "
                         f"{path.name} has hash {file_sha(path)}. Use the matching file "
                         "(e.g. eval/testset_v1.jsonl for runs before the v2 labels).")
    return path
