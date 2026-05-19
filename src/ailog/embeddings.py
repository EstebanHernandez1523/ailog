"""Voyage AI embedding client and helpers for ailog."""

import os
import sys

import click

VOYAGE_MODEL = "voyage-code-3"
BATCH_SIZE = 128


def get_voyage_client():
    """Create a Voyage AI client, exiting with a helpful message on failure."""
    try:
        import voyageai
    except ImportError:
        click.echo(
            "Error: voyageai is not installed. Run: pip install voyageai",
            err=True,
        )
        sys.exit(1)

    api_key = os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        click.echo(
            "Error: VOYAGE_API_KEY environment variable is not set.\n"
            "Get a key at https://www.voyageai.com",
            err=True,
        )
        sys.exit(1)

    return voyageai.Client(api_key=api_key)


def _embed_call(client, texts: list[str], model: str, input_type: str) -> list[list[float]]:
    """Single Voyage embed request; converts API/network failures into a
    friendly stderr message and a non-zero exit instead of a traceback."""
    try:
        result = client.embed(texts, model=model, input_type=input_type)
        return result.embeddings
    except Exception as exc:  # noqa: BLE001 - API boundary; never crash the CLI
        click.echo(
            f"Error: Voyage embedding request failed ({type(exc).__name__}): {exc}\n"
            "Check your network connection, VOYAGE_API_KEY, and rate limits.",
            err=True,
        )
        sys.exit(1)


def embed(client, text: str, model: str = VOYAGE_MODEL) -> list[float]:
    """Embed a single document string."""
    return _embed_call(client, [text], model, "document")[0]


def embed_query(client, text: str, model: str = VOYAGE_MODEL) -> list[float]:
    """Embed a single search query string."""
    return _embed_call(client, [text], model, "query")[0]


def embed_batch(
    client,
    texts: list[str],
    model: str = VOYAGE_MODEL,
    input_type: str = "document",
) -> list[list[float]]:
    """Embed many strings, chunking to the Voyage per-request batch limit."""
    out: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        chunk = texts[i : i + BATCH_SIZE]
        out.extend(_embed_call(client, chunk, model, input_type))
    return out
