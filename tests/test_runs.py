"""Which questions file a results folder is re-scored against."""

import json

import pytest

from visaguide.evaluation.runs import file_sha, resolve_questions_file


def make_run(tmp_path, **config):
    run = tmp_path / "run"
    run.mkdir()
    (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    return run


@pytest.fixture
def files(tmp_path):
    d = tmp_path / "eval"
    d.mkdir()
    v1, v2 = d / "testset_v1.jsonl", d / "testset.jsonl"
    v1.write_text('{"id": "q1", "answerable": false}\n', encoding="utf-8")
    v2.write_text('{"id": "q1", "answerable": true}\n', encoding="utf-8")
    return d, v1, v2


def test_old_run_without_path_is_matched_by_hash(tmp_path, files):
    d, v1, _ = files
    run = make_run(tmp_path, testset_sha256=file_sha(v1))
    assert resolve_questions_file(run, search_dir=d) == v1


def test_wrong_file_on_the_command_line_is_refused(tmp_path, files):
    d, v1, v2 = files
    run = make_run(tmp_path, testset_sha256=file_sha(v1))
    with pytest.raises(ValueError, match="hash"):
        resolve_questions_file(run, cli_path=v2, search_dir=d)
    assert resolve_questions_file(run, cli_path=v1, search_dir=d) == v1


def test_recorded_path_wins_and_is_checked(tmp_path, files):
    d, _, v2 = files
    run = make_run(tmp_path, testset=str(v2), testset_sha256=file_sha(v2))
    assert resolve_questions_file(run, search_dir=d) == v2
    v2.write_text('{"id": "q1", "answerable": "edited"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        resolve_questions_file(run, search_dir=d)


def test_unidentifiable_run_asks_for_testset(tmp_path, files):
    d, _, _ = files
    with pytest.raises(ValueError, match="--testset"):    # hash matches no file
        resolve_questions_file(make_run(tmp_path, testset_sha256="000000000000"), search_dir=d)
    (tmp_path / "other").mkdir()
    with pytest.raises(ValueError, match="--testset"):    # nothing recorded at all
        resolve_questions_file(make_run(tmp_path / "other"), search_dir=d)
