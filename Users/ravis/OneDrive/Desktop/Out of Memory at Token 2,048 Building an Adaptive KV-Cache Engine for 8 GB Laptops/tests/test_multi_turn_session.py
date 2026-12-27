"""Tests for the multi-turn session harness in ``evals/multi_turn_session.py``.

The harness is driven with the mock backend so the tests never need a model;
they exercise the turns-file parsing, the per-turn accounting and the CLI.
"""

from __future__ import annotations

import json

import pytest

from evals.multi_turn_session import _print_records, load_turns, main, run_session
from src.monitor import BudgetConfig


def _write_turns(tmp_path, payload) -> str:
    path = tmp_path / "turns.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def _run(tmp_path, payload, **kwargs):
    turns = load_turns(_write_turns(tmp_path, payload))
    return run_session(turns, BudgetConfig(max_ram_mb=2400), **kwargs)


def test_load_turns_accepts_json_list_of_strings(tmp_path):
    path = _write_turns(tmp_path, ["first", "second"])
    assert load_turns(path) == [{"prompt": "first"}, {"prompt": "second"}]


def test_load_turns_accepts_object_with_turns_key(tmp_path):
    path = _write_turns(tmp_path, {"turns": [{"prompt": "hi", "expect": "yo"}]})
    assert load_turns(path) == [{"prompt": "hi", "expect": "yo"}]


def test_load_turns_accepts_text_lines_and_comments(tmp_path):
    path = tmp_path / "turns.txt"
    path.write_text(
        "# a comment\n\nhello\n\nworld\n",
        encoding="utf-8",
    )
    assert [t["prompt"] for t in load_turns(path)] == ["hello", "world"]


def test_load_turns_rejects_empty_or_bad_payload(tmp_path):
    with pytest.raises(ValueError):
        load_turns(_write_turns(tmp_path, []))
    with pytest.raises(ValueError):
        load_turns(_write_turns(tmp_path, [{"nope": 1}]))


def test_run_session_accounts_every_turn(tmp_path):
    records, totals = _run(
        tmp_path,
        [{"prompt": "alpha"}, {"prompt": "beta"}, {"prompt": "gamma"}],
        max_tokens=8,
    )
    assert [r.index for r in records] == [1, 2, 3]
    assert totals["turns"] == 3
    assert totals["prompt_tokens"] == sum(r.prompt_tokens for r in records)
    assert totals["completion_tokens"] == sum(r.completion_tokens for r in records)
    assert totals["tokens_retained"] == totals["prompt_tokens"] + totals["completion_tokens"]
    assert totals["blocks"] == 1  # short turn 1/2/3 share a single 256-token block
    # The mock backend records no TTFT.
    assert all(r.ttft_ms is None for r in records)


def test_run_session_counts_rehydrations_for_cold_blocks(tmp_path):
    # A tiny KV budget forces the engine to spill early blocks to disk; the
    # harness must still produce one record per turn and a consistent total.
    records, totals = _run(
        tmp_path,
        [{"prompt": f"prompt number {i} " + "word " * 40} for i in range(6)],
        max_tokens=8,
        kv_bytes_per_token=200_000,
    )
    assert len(records) == 6
    assert totals["rehydrations"] == sum(r.rehydrations for r in records)
    assert totals["blocks"] < 6
    assert totals["dropped_blocks"] == 0


def test_print_records_shows_totals(capsys, tmp_path):
    turns = load_turns(_write_turns(tmp_path, [{"prompt": "alpha"}, {"prompt": "beta"}]))
    records, totals = run_session(turns, BudgetConfig(max_ram_mb=2400), max_tokens=8)
    assert _print_records(records, totals) is None
    captured = capsys.readouterr().out
    assert "Adaptive-KV multi-turn session" in captured
    assert "engine work" in captured


def test_cli_returns_zero_without_expectations(tmp_path, capsys):
    path = _write_turns(tmp_path, ["one", "two"])
    assert main(["--turns-file", path, "--max-tokens", "8"]) == 0
    assert "Adaptive-KV multi-turn session" in capsys.readouterr().out


def test_cli_writes_json_output(tmp_path):
    path = _write_turns(tmp_path, ["one", "two"])
    out = tmp_path / "session.json"
    assert main(["--turns-file", path, "--max-tokens", "8", "--out", str(out)]) == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["totals"]["turns"] == 2
    assert len(payload["turns"]) == 2
    assert "answer" in payload["turns"][0]