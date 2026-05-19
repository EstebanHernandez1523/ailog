"""Tests for ailog.storage — discovery, JSONL read/append, locking."""

import threading
import uuid

import pytest

from ailog.storage import append_entry, find_log_path, load_entries


def test_load_entries_empty(tmp_path):
    assert load_entries(tmp_path / ".ailog") == []


def test_append_and_load_entries(tmp_path):
    log = tmp_path / ".ailog"
    entry = {"id": str(uuid.uuid4()), "msg": "hello", "tags": ["a", "b"]}
    append_entry(log, entry)
    loaded = load_entries(log)
    assert len(loaded) == 1
    assert loaded[0]["msg"] == "hello"
    assert loaded[0]["tags"] == ["a", "b"]


def test_load_entries_skips_bad_lines(tmp_path):
    log = tmp_path / ".ailog"
    log.write_text('{"id":"a","msg":"good"}\nnot-json\n{"id":"b","msg":"also good"}\n')
    assert len(load_entries(log)) == 2


def test_load_entries_strict_raises_on_bad_line(tmp_path):
    log = tmp_path / ".ailog"
    log.write_text('{"id":"a"}\nbroken\n')
    with pytest.raises(ValueError):
        load_entries(log, strict=True)


def test_load_entries_drops_embeddings(tmp_path):
    log = tmp_path / ".ailog"
    log.write_text('{"id":"a","msg":"m","embedding":[0.1,0.2]}\n')
    [entry] = load_entries(log, drop_embeddings=True)
    assert "embedding" not in entry
    assert entry["msg"] == "m"


def test_find_log_path_walks_up_from_subdir(tmp_path, monkeypatch):
    (tmp_path / ".ailog").write_text("")
    sub = tmp_path / "pkg" / "module"
    sub.mkdir(parents=True)
    monkeypatch.chdir(sub)
    assert find_log_path() == tmp_path / ".ailog"


def test_append_entry_concurrent_integrity(tmp_path):
    """Concurrent appends must not interleave — every line stays valid JSON."""
    log = tmp_path / ".ailog"
    log.touch()
    count = 40
    barrier = threading.Barrier(count)

    def worker(i):
        barrier.wait()
        append_entry(log, {"id": str(i), "msg": f"entry {i}" * 200})

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    entries = load_entries(log)
    assert len(entries) == count
    assert {e["id"] for e in entries} == {str(i) for i in range(count)}
