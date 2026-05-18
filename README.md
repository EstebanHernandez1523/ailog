# ailog

A file-based AI work log with semantic search. Think `git log`, but for _why_ AI agents made changes — searchable by meaning, not just keywords.

AI tools append entries describing their reasoning. You (or another agent) can later search those entries semantically to understand the codebase.

```
$ ailog search "why did we change the auth flow"

Top 3 results for: why did we change the auth flow

2026-05-18 14:22  claude  abc12345 [auth] [refactor]  score=0.941
Extracted JWT validation into shared middleware because three routes were
duplicating the same token-expiry logic. Silent 401s are now propagated correctly.

2026-05-17 09:11  claude  def67890 [auth]  score=0.812
Switched from session cookies to JWTs to support the mobile client, which
can't use httpOnly cookies cross-origin.
```

## Installation

```bash
# pip
pip install ailog

# uv (recommended)
uv tool install ailog
```

Requires Python 3.11+.

## Setup

Get a free API key from [Voyage AI](https://www.voyageai.com) (200M tokens/month free tier), then:

```bash
export VOYAGE_API_KEY="your-key-here"
```

Add this to your shell profile (`~/.zshrc`, `~/.bashrc`) to make it permanent.

## Usage

### Adding entries

AI agents call `ailog add` after completing a task:

```bash
ailog add "Refactored the pricing engine because three services were computing
discounts independently with different rounding logic. Consolidated into
PricingService.calculate() with a shared RoundingMode enum."

# With tags and agent name
ailog add "Fixed race condition in order processor" \
  --agent claude \
  --tag bugfix \
  --tag async
```

### Searching

```bash
# Semantic proximity search
ailog search "why did we change the payment flow"

# Return more results
ailog search "database connection handling" --top 10

# Filter by tag before searching
ailog search "auth changes" --tag security
```

### Browsing the log

```bash
# Full chronological log (most recent first)
ailog log

# Compact one-liner per entry
ailog log --oneline

# Filter by tag or agent
ailog log --tag refactor
ailog log --agent claude --limit 20
```

### Stats

```bash
ailog stats
```

```
ailog stats
  File:     /your/repo/.ailog
  Entries:  47  (47 with embeddings)
  Span:     2026-04-01 → 2026-05-18

  Agents:
    claude: 38
    human: 9

  Tags:
    refactor: 14
    bugfix: 11
    auth: 6
```

### Git hook

Link commits to the log entry that motivated them:

```bash
ailog install-hook
```

This installs a `post-commit` hook that appends an `Ailog-Entry: <id>` trailer to each commit message, so you can trace from `git log` directly to the reasoning behind a change.

## How it works

- Entries are stored as append-only JSONL in `.ailog` at the repo root
- Each entry includes the message text and its embedding vector (stored inline)
- Search embeds the query with the same model and ranks entries by cosine similarity
- No external database — everything lives in the file, which you can commit

### Entry format

```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "ts": "2026-05-18T14:22:00+00:00",
  "agent": "claude",
  "tags": ["auth", "refactor"],
  "msg": "Extracted JWT validation into middleware...",
  "embedding": [0.021, -0.043, ...]
}
```

## Embedding model

Uses Voyage AI's `voyage-code-3` model, which is purpose-built for code and mixed code/text retrieval. Anthropic recommends Voyage AI for RAG use cases (they acquired the company).

## .gitignore recommendation

The `.ailog` file is meant to be committed — that's the point. But if your entries contain sensitive information, add it to `.gitignore`.

If you want to exclude the embeddings from diffs (they're large float arrays), you can add `.ailog` to `.gitattributes` with a diff driver that strips the embedding field for display.

## License

MIT

## Development

### Running tests

Install dev dependencies:

```bash
uv sync --extra dev
```

Then run the test suite:

```bash
uv run pytest
```

For more verbose output:

```bash
uv run pytest -v
```

To run a specific test file:

```bash
uv run pytest tests/test_ailog.py
```

Tests are configured to run from the `tests/` directory using pytest.
