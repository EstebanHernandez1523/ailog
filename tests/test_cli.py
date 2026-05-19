"""Integration tests for the ailog CLI commands."""

import json
import os
import subprocess
import sys
from pathlib import Path

from ailog.cli import _format_entry, main
from ailog.storage import load_entries


def _load_json(result):
    """Parse the JSON document from a command's output, tolerating any
    stderr progress lines the test runner mixes in ahead of it."""
    out = result.output
    start = next((i for i, c in enumerate(out) if c in "[{"), None)
    assert start is not None, f"no JSON found in output: {out!r}"
    return json.loads(out[start:])


# ---------------------------------------------------------------------------
# add
# ---------------------------------------------------------------------------

def test_add_inline_mode_keeps_embedding(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"  # no ailog.toml -> inline mode
    result = runner.invoke(main, ["add", "Inline entry", "-a", "pytest", "-t", "x", "--log", str(log)])
    assert result.exit_code == 0, result.output
    [entry] = load_entries(log)
    assert entry["msg"] == "Inline entry"
    assert entry["agent"] == "pytest"
    assert entry["tags"] == ["x"]
    assert len(entry["embedding"]) == 1024
    assert not (tmp_path / ".ailog.cache").exists()


def test_add_cache_mode_omits_embedding(runner, mock_voyage, cache_repo):
    log = cache_repo / ".ailog"
    result = runner.invoke(main, ["add", "Cache entry", "--log", str(log)])
    assert result.exit_code == 0, result.output
    [entry] = load_entries(log)
    assert "embedding" not in entry
    assert (cache_repo / ".ailog.cache" / "index.db").exists()


def test_add_json_output(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    result = runner.invoke(main, ["add", "Entry", "--json", "--log", str(log)])
    assert result.exit_code == 0
    payload = _load_json(result)
    assert payload["id"] == load_entries(log)[0]["id"]


def test_add_rejects_empty_message(runner, tmp_path):
    log = tmp_path / ".ailog"
    result = runner.invoke(main, ["add", "   ", "--log", str(log)])
    assert result.exit_code == 1
    assert "empty" in result.stderr


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------

def test_search_ranks_best_match_first(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    for msg in ["alpha subject", "beta subject", "gamma subject"]:
        runner.invoke(main, ["add", msg, "--log", str(log)])
    result = runner.invoke(main, ["search", "beta subject", "--json", "--log", str(log)])
    assert result.exit_code == 0, result.output
    data = _load_json(result)
    assert data[0]["msg"] == "beta subject"
    assert data[0]["score"] > data[1]["score"]


def test_search_json_shape(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    runner.invoke(main, ["add", "hello world", "-t", "greet", "--log", str(log)])
    result = runner.invoke(main, ["search", "hello world", "--json", "--log", str(log)])
    data = _load_json(result)
    assert len(data) == 1
    assert set(data[0]) >= {"id", "ts", "agent", "tags", "msg", "score"}


def test_search_cache_mode(runner, mock_voyage, cache_repo):
    log = cache_repo / ".ailog"
    runner.invoke(main, ["add", "auth refactor", "--log", str(log)])
    result = runner.invoke(main, ["search", "auth refactor", "--log", str(log)])
    assert result.exit_code == 0
    assert "auth refactor" in result.output
    assert "score=" in result.output


def test_search_lazy_rebuild_after_cache_deleted(runner, mock_voyage, cache_repo):
    """Simulates a fresh clone: .ailog committed, .ailog.cache/ gone."""
    log = cache_repo / ".ailog"
    runner.invoke(main, ["add", "fresh clone entry", "--log", str(log)])
    import shutil

    shutil.rmtree(cache_repo / ".ailog.cache")
    result = runner.invoke(main, ["search", "fresh clone entry", "--json", "--log", str(log)])
    assert result.exit_code == 0, result.output
    assert _load_json(result)[0]["msg"] == "fresh clone entry"


def test_search_empty_log_json(runner, tmp_path):
    log = tmp_path / ".ailog"
    result = runner.invoke(main, ["search", "anything", "--json", "--log", str(log)])
    assert result.exit_code == 0
    assert _load_json(result) == []


# ---------------------------------------------------------------------------
# reindex
# ---------------------------------------------------------------------------

def test_reindex_cache_mode(runner, mock_voyage, cache_repo):
    log = cache_repo / ".ailog"
    runner.invoke(main, ["add", "one", "--log", str(log)])
    runner.invoke(main, ["add", "two", "--log", str(log)])
    import shutil

    shutil.rmtree(cache_repo / ".ailog.cache")
    result = runner.invoke(main, ["reindex", "--log", str(log)])
    assert result.exit_code == 0
    assert "2 entries cached" in result.output


def test_reindex_inline_mode_is_noop(runner, tmp_path):
    log = tmp_path / ".ailog"
    log.write_text('{"id":"1","msg":"m"}\n')
    result = runner.invoke(main, ["reindex", "--log", str(log)])
    assert result.exit_code == 0
    assert "inline" in result.output


# ---------------------------------------------------------------------------
# log
# ---------------------------------------------------------------------------

def test_log_empty(runner, tmp_path):
    result = runner.invoke(main, ["log", "--log", str(tmp_path / ".ailog")])
    assert result.exit_code == 0
    assert "No entries" in result.output


def test_log_shows_entries(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    runner.invoke(main, ["add", "First entry", "--log", str(log)])
    runner.invoke(main, ["add", "Second entry", "--log", str(log)])
    result = runner.invoke(main, ["log", "--log", str(log)])
    assert "First entry" in result.output and "Second entry" in result.output


def test_log_tag_filter(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    runner.invoke(main, ["add", "Tagged", "-t", "keep", "--log", str(log)])
    runner.invoke(main, ["add", "Untagged", "--log", str(log)])
    result = runner.invoke(main, ["log", "-t", "keep", "--log", str(log)])
    assert "Tagged" in result.output and "Untagged" not in result.output


def test_log_agent_filter(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    runner.invoke(main, ["add", "Robotmsg", "-a", "claude", "--log", str(log)])
    runner.invoke(main, ["add", "Humanmsg", "-a", "human", "--log", str(log)])
    result = runner.invoke(main, ["log", "-a", "claude", "--log", str(log)])
    assert "Robotmsg" in result.output and "Humanmsg" not in result.output


def test_log_limit_and_json(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    for i in range(5):
        runner.invoke(main, ["add", f"entry number {i}", "--log", str(log)])
    result = runner.invoke(main, ["log", "--limit", "2", "--json", "--log", str(log)])
    data = _load_json(result)
    assert len(data) == 2
    assert data[0]["msg"] == "entry number 4"  # most recent first


def test_log_oneline(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    runner.invoke(main, ["add", "Oneline entry", "--log", str(log)])
    result = runner.invoke(main, ["log", "--oneline", "--log", str(log)])
    non_empty = [ln for ln in result.output.strip().splitlines() if ln.strip()]
    assert len(non_empty) == 2  # header + 1 entry


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------

def test_stats_text(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    runner.invoke(main, ["add", "a", "-a", "claude", "-t", "refactor", "--log", str(log)])
    runner.invoke(main, ["add", "b", "-a", "human", "--log", str(log)])
    result = runner.invoke(main, ["stats", "--log", str(log)])
    assert result.exit_code == 0
    assert "Entries:  2" in result.output
    assert "claude" in result.output and "human" in result.output


def test_stats_json_histograms(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    runner.invoke(main, ["add", "a", "-a", "claude", "-t", "refactor", "--log", str(log)])
    runner.invoke(main, ["add", "b", "-a", "claude", "-t", "refactor", "-t", "bug", "--log", str(log)])
    result = runner.invoke(main, ["stats", "--json", "--log", str(log)])
    data = _load_json(result)
    assert data["entries"] == 2
    assert data["agents"]["claude"] == 2
    assert data["tags"]["refactor"] == 2
    assert data["tags"]["bug"] == 1
    assert len(data["span"]["first"]) == 10


def test_stats_empty_json(runner, tmp_path):
    result = runner.invoke(main, ["stats", "--json", "--log", str(tmp_path / ".ailog")])
    assert _load_json(result) == {"entries": 0}


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------

def test_init_creates_config_log_and_gitignore(runner):
    with runner.isolated_filesystem():
        subprocess.run(["git", "init", "-q"], check=True)
        result = runner.invoke(main, ["init"])
        assert result.exit_code == 0, result.output
        assert Path(".ailog").exists()
        assert 'storage = "cache"' in Path("ailog.toml").read_text()
        assert ".ailog.cache/" in Path(".gitignore").read_text()


def test_init_is_idempotent(runner):
    with runner.isolated_filesystem():
        subprocess.run(["git", "init", "-q"], check=True)
        runner.invoke(main, ["init"])
        result = runner.invoke(main, ["init"])
        assert result.exit_code == 0
        # .gitignore gains the entry only once
        assert Path(".gitignore").read_text().count(".ailog.cache/") == 1


# ---------------------------------------------------------------------------
# install-hook
# ---------------------------------------------------------------------------

def test_install_hook_creates_hook(runner):
    with runner.isolated_filesystem():
        os.makedirs(".git/hooks")
        result = runner.invoke(main, ["install-hook"])
        assert result.exit_code == 0
        assert "installed" in result.output
        hook = Path(".git/hooks/post-commit")
        assert hook.exists()
        assert os.access(hook, os.X_OK)


def test_install_hook_idempotent(runner):
    with runner.isolated_filesystem():
        os.makedirs(".git/hooks")
        runner.invoke(main, ["install-hook"])
        before = Path(".git/hooks/post-commit").read_text()
        result = runner.invoke(main, ["install-hook"])
        assert "already installed" in result.output
        assert Path(".git/hooks/post-commit").read_text() == before


def test_install_hook_outside_git_repo(runner):
    with runner.isolated_filesystem():
        result = runner.invoke(main, ["install-hook"])
        assert result.exit_code == 1
        assert "not a git repository" in result.stderr


# ---------------------------------------------------------------------------
# error paths
# ---------------------------------------------------------------------------

def test_add_missing_api_key(runner, tmp_path, monkeypatch):
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    result = runner.invoke(main, ["add", "msg", "--log", str(tmp_path / ".ailog")])
    assert result.exit_code == 1
    assert "VOYAGE_API_KEY" in result.stderr


def test_add_missing_voyageai(runner, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "voyageai", None)
    result = runner.invoke(main, ["add", "msg", "--log", str(tmp_path / ".ailog")])
    assert result.exit_code == 1
    assert "voyageai" in result.stderr


def test_add_api_failure_is_handled(runner, mock_voyage, tmp_path):
    mock_voyage.embed.side_effect = RuntimeError("connection reset")
    result = runner.invoke(main, ["add", "msg", "--log", str(tmp_path / ".ailog")])
    assert result.exit_code == 1
    assert "Voyage embedding request failed" in result.stderr


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

def test_format_entry_includes_fields():
    entry = {
        "id": "abcdef0123456789",
        "ts": "2026-05-18T14:22:00+00:00",
        "agent": "claude",
        "tags": ["auth", "refactor"],
        "msg": "Did the thing",
    }
    rendered = _format_entry(entry, show_score=0.9421)
    assert "2026-05-18 14:22" in rendered
    assert "claude" in rendered
    assert "abcdef01" in rendered
    assert "[auth]" in rendered and "[refactor]" in rendered
    assert "score=0.942" in rendered
    assert "Did the thing" in rendered


def test_format_entry_handles_missing_timestamp():
    rendered = _format_entry({"id": "x", "msg": "m"})
    assert "unknown" in rendered
