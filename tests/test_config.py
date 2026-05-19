"""Tests for ailog.config — per-repo ailog.toml."""

from ailog.config import Config, load_config, write_config


def test_load_config_defaults_when_absent(tmp_path):
    cfg = load_config(tmp_path)
    assert cfg.storage == "inline"
    assert cfg.model == "voyage-code-3"


def test_write_then_load_roundtrip(tmp_path):
    write_config(tmp_path, Config(storage="cache", model="custom-model", dimensions=512))
    cfg = load_config(tmp_path)
    assert cfg.storage == "cache"
    assert cfg.model == "custom-model"
    assert cfg.dimensions == 512


def test_invalid_storage_falls_back_to_inline(tmp_path):
    (tmp_path / "ailog.toml").write_text('[ailog]\nstorage = "nonsense"\n')
    assert load_config(tmp_path).storage == "inline"
