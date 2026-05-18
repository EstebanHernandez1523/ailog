"""Tests for ailog core functionality."""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from ailog.cli import (
    _append_entry,
    _cosine_similarity,
    _load_entries,
    main,
)


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def test_cosine_similarity_identical():
    v = [1.0, 0.0, 0.5]
    assert _cosine_similarity(v, v) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal():
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert _cosine_similarity(a, b) == pytest.approx(0.0)


def test_cosine_similarity_zero_vector():
    a = [0.0, 0.0]
    b = [1.0, 0.5]
    assert _cosine_similarity(a, b) == 0.0


def test_load_entries_empty(tmp_path):
    log = tmp_path / ".ailog"
    assert _load_entries(log) == []


def test_append_and_load_entries(tmp_path):
    log = tmp_path / ".ailog"
    entry = {
        "id": str(uuid.uuid4()),
        "ts": datetime.now(timezone.utc).isoformat(),
        "agent": "test",
        "tags": ["a", "b"],
        "msg": "test message",
        "embedding": [0.1, 0.2, 0.3],
    }
    _append_entry(log, entry)
    loaded = _load_entries(log)
    assert len(loaded) == 1
    assert loaded[0]["msg"] == "test message"
    assert loaded[0]["tags"] == ["a", "b"]


def test_load_entries_skips_bad_lines(tmp_path):
    log = tmp_path / ".ailog"
    log.write_text('{"id":"abc","msg":"good"}\nnot-json\n{"id":"def","msg":"also good"}\n')
    entries = _load_entries(log)
    assert len(entries) == 2


# ---------------------------------------------------------------------------
# CLI tests (no Voyage API calls — mocked)
# ---------------------------------------------------------------------------

@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def mock_voyage(mocker):
    """Mock voyageai.Client so tests don't need a real API key."""
    mock_client = mocker.MagicMock()
    mock_result = mocker.MagicMock()
    mock_result.embeddings = [[0.1] * 1024]
    mock_client.embed.return_value = mock_result
    mocker.patch("ailog.cli._get_voyage_client", return_value=mock_client)
    return mock_client


def test_add_command(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    result = runner.invoke(main, [
        "add", "Test entry message",
        "--agent", "pytest",
        "--tag", "testing",
        "--log", str(log),
    ])
    assert result.exit_code == 0, result.output
    assert "logged" in result.output

    entries = _load_entries(log)
    assert len(entries) == 1
    assert entries[0]["msg"] == "Test entry message"
    assert entries[0]["agent"] == "pytest"
    assert entries[0]["tags"] == ["testing"]
    assert len(entries[0]["embedding"]) == 1024


def test_log_command_empty(runner, tmp_path):
    log = tmp_path / ".ailog"
    result = runner.invoke(main, ["log", "--log", str(log)])
    assert result.exit_code == 0
    assert "No entries" in result.output


def test_log_command_shows_entries(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    runner.invoke(main, ["add", "First entry", "--log", str(log)])
    runner.invoke(main, ["add", "Second entry", "--tag", "test", "--log", str(log)])
    result = runner.invoke(main, ["log", "--log", str(log)])
    assert result.exit_code == 0
    assert "First entry" in result.output
    assert "Second entry" in result.output


def test_log_command_tag_filter(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    runner.invoke(main, ["add", "Tagged entry", "--tag", "keep", "--log", str(log)])
    runner.invoke(main, ["add", "Untagged entry", "--log", str(log)])
    result = runner.invoke(main, ["log", "--tag", "keep", "--log", str(log)])
    assert "Tagged entry" in result.output
    assert "Untagged entry" not in result.output


def test_log_oneline(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    runner.invoke(main, ["add", "Short entry for oneline test", "--log", str(log)])
    result = runner.invoke(main, ["log", "--oneline", "--log", str(log)])
    assert result.exit_code == 0
    non_empty = [l for l in result.output.strip().splitlines() if l.strip()]
    assert len(non_empty) == 2  # header line + 1 entry line


def test_search_command(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    runner.invoke(main, ["add", "Auth refactor entry", "--tag", "auth", "--log", str(log)])
    result = runner.invoke(main, ["search", "auth changes", "--log", str(log)])
    assert result.exit_code == 0
    assert "Auth refactor entry" in result.output
    assert "score=" in result.output


def test_stats_command(runner, mock_voyage, tmp_path):
    log = tmp_path / ".ailog"
    runner.invoke(main, ["add", "Entry one", "--agent", "claude", "--tag", "refactor", "--log", str(log)])
    runner.invoke(main, ["add", "Entry two", "--agent", "human", "--log", str(log)])
    result = runner.invoke(main, ["stats", "--log", str(log)])
    assert result.exit_code == 0
    assert "Entries:  2" in result.output
    assert "claude" in result.output
    assert "human" in result.output
