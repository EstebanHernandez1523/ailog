"""Tests for ailog.index — the regenerable SQLite embedding cache."""

from ailog.index import cache_dir, content_hash, ensure_index, upsert_one

MODEL = "voyage-code-3"


def test_ensure_index_embeds_and_caches(tmp_path, mock_voyage):
    log = tmp_path / ".ailog"
    entries = [{"id": "1", "msg": "one"}, {"id": "2", "msg": "two"}]
    vectors, newly = ensure_index(log, entries, mock_voyage, MODEL)
    assert newly == 2
    assert set(vectors) == {"1", "2"}
    assert cache_dir(log).exists()


def test_ensure_index_skips_already_cached(tmp_path, mock_voyage):
    log = tmp_path / ".ailog"
    entries = [{"id": "1", "msg": "one"}]
    ensure_index(log, entries, mock_voyage, MODEL)
    _, newly = ensure_index(log, entries, mock_voyage, MODEL)
    assert newly == 0


def test_ensure_index_prunes_removed_entries(tmp_path, mock_voyage):
    log = tmp_path / ".ailog"
    ensure_index(log, [{"id": "1", "msg": "one"}, {"id": "2", "msg": "two"}], mock_voyage, MODEL)
    vectors, _ = ensure_index(log, [{"id": "1", "msg": "one"}], mock_voyage, MODEL)
    assert set(vectors) == {"1"}


def test_ensure_index_reembeds_edited_entry(tmp_path, mock_voyage):
    log = tmp_path / ".ailog"
    ensure_index(log, [{"id": "1", "msg": "original"}], mock_voyage, MODEL)
    _, newly = ensure_index(log, [{"id": "1", "msg": "edited text"}], mock_voyage, MODEL)
    assert newly == 1


def test_upsert_one_then_ensure_index_is_clean(tmp_path, mock_voyage):
    log = tmp_path / ".ailog"
    upsert_one(log, "1", "hello", MODEL, [0.1] * 8)
    _, newly = ensure_index(log, [{"id": "1", "msg": "hello"}], mock_voyage, MODEL)
    assert newly == 0


def test_content_hash_changes_with_text_and_model():
    assert content_hash("a", MODEL) != content_hash("b", MODEL)
    assert content_hash("a", MODEL) != content_hash("a", "other-model")
