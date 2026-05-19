"""Shared pytest fixtures for the ailog test suite."""

import hashlib

import numpy as np
import pytest
from click.testing import CliRunner


def vector_for(text: str) -> list[float]:
    """A deterministic 1024-dim vector for a string: identical text yields an
    identical vector, so search ranking is reproducible in tests."""
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
    rng = np.random.default_rng(seed)
    return rng.standard_normal(1024).astype(float).tolist()


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def mock_voyage(mocker):
    """Patch get_voyage_client with a deterministic mock and return the mock
    client. `client.embed` maps each input string to a stable vector."""

    def fake_embed(texts, model=None, input_type=None):
        result = mocker.MagicMock()
        result.embeddings = [vector_for(t) for t in texts]
        return result

    mock_client = mocker.MagicMock()
    mock_client.embed.side_effect = fake_embed
    mocker.patch("ailog.cli.get_voyage_client", return_value=mock_client)
    return mock_client


@pytest.fixture
def cache_repo(tmp_path):
    """A directory configured for 'cache' storage mode."""
    (tmp_path / "ailog.toml").write_text('[ailog]\nstorage = "cache"\n')
    return tmp_path
