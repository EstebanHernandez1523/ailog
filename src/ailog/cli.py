"""ailog — AI work log with semantic search.

A file-based RAG tool for AI agents to log work entries describing why they
made changes, searchable later for codebase context.
"""

import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import click
import numpy as np

AILOG_FILE = ".ailog"
VOYAGE_MODEL = "voyage-code-3"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_log_path() -> Path:
    """Walk up from cwd to find .ailog, or default to cwd."""
    cwd = Path.cwd()
    for parent in [cwd, *cwd.parents]:
        candidate = parent / AILOG_FILE
        if candidate.exists():
            return candidate
    return cwd / AILOG_FILE


def _load_entries(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    entries = []
    with log_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return entries


def _append_entry(log_path: Path, entry: dict) -> None:
    with log_path.open("a") as f:
        f.write(json.dumps(entry) + "\n")


def _get_voyage_client():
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


def _embed(client, text: str) -> list[float]:
    result = client.embed([text], model=VOYAGE_MODEL, input_type="document")
    return result.embeddings[0]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _format_entry(entry: dict, show_score: Optional[float] = None) -> str:
    ts = entry.get("ts", "")
    try:
        dt = datetime.fromisoformat(ts)
        ts_fmt = dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        ts_fmt = ts[:16] if ts else "unknown"

    agent = entry.get("agent", "unknown")
    tags = entry.get("tags", [])
    msg = entry.get("msg", "")
    entry_id = entry.get("id", "")[:8]

    tag_str = ""
    if tags:
        tag_str = " " + " ".join(f"[{t}]" for t in tags)

    score_str = ""
    if show_score is not None:
        score_str = f"  score={show_score:.3f}"

    header = click.style(f"{ts_fmt}  {agent}  {entry_id}{tag_str}{score_str}", fg="cyan")
    return f"{header}\n{msg}"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.group()
@click.version_option()
def main():
    """ailog — AI work log with semantic search.

    A file-based devlog for AI agents. Log why you made changes,
    then search entries later for codebase context.

    Requires VOYAGE_API_KEY environment variable for embedding generation.
    See https://www.voyageai.com to get a key.
    """


@main.command()
@click.argument("message")
@click.option("--agent", "-a", default="ai", show_default=True, help="Agent name (e.g. claude, gpt, human)")
@click.option("--tag", "-t", multiple=True, help="Tag(s) for this entry (repeatable: -t refactor -t auth)")
@click.option("--log", "log_path_str", default=None, help="Path to .ailog file (default: auto-detect)")
def add(message: str, agent: str, tag: tuple, log_path_str: Optional[str]):
    """Append a new log entry with an embedded vector.

    \b
    Examples:
      ailog add "Extracted JWT logic into middleware to remove duplication"
      ailog add "Fixed race condition in order processor" -a claude -t bugfix -t async
    """
    log_path = Path(log_path_str) if log_path_str else _find_log_path()

    client = _get_voyage_client()

    click.echo(f"Embedding entry with {VOYAGE_MODEL}...", err=True)
    embedding = _embed(client, message)

    entry = {
        "id": str(uuid.uuid4()),
        "ts": datetime.now(timezone.utc).isoformat(),
        "agent": agent,
        "tags": list(tag),
        "msg": message,
        "embedding": embedding,
    }

    _append_entry(log_path, entry)

    entry_id = entry["id"][:8]
    click.echo(click.style(f"✓ logged {entry_id}", fg="green"))


@main.command()
@click.argument("query")
@click.option("--top", "-k", default=5, show_default=True, help="Number of results to return")
@click.option("--tag", "-t", multiple=True, help="Filter results to entries with this tag")
@click.option("--log", "log_path_str", default=None, help="Path to .ailog file")
def search(query: str, top: int, tag: tuple, log_path_str: Optional[str]):
    """Search log entries by semantic similarity.

    \b
    Examples:
      ailog search "why did we change the auth flow"
      ailog search "database connection handling" --top 10
      ailog search "refactor" --tag cleanup
    """
    log_path = Path(log_path_str) if log_path_str else _find_log_path()
    entries = _load_entries(log_path)

    if not entries:
        click.echo("No entries found. Use `ailog add` to log your first entry.")
        return

    # Filter entries that have embeddings
    embedded = [e for e in entries if e.get("embedding")]
    if not embedded:
        click.echo("No entries with embeddings found.", err=True)
        return

    # Apply tag filter
    if tag:
        tag_set = set(tag)
        embedded = [e for e in embedded if tag_set.intersection(e.get("tags", []))]
        if not embedded:
            click.echo(f"No entries found with tag(s): {', '.join(tag)}")
            return

    client = _get_voyage_client()
    click.echo(f"Embedding query with {VOYAGE_MODEL}...", err=True)

    result = client.embed([query], model=VOYAGE_MODEL, input_type="query")
    query_vec = result.embeddings[0]

    scored = [
        (e, _cosine_similarity(query_vec, e["embedding"]))
        for e in embedded
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    top_results = scored[:top]

    click.echo(f"\n{click.style(f'Top {len(top_results)} results for:', bold=True)} {query}\n")
    for entry, score in top_results:
        click.echo(_format_entry(entry, show_score=score))
        click.echo()


@main.command("log")
@click.option("--tag", "-t", multiple=True, help="Filter by tag")
@click.option("--agent", "-a", default=None, help="Filter by agent name")
@click.option("--limit", "-n", default=None, type=int, help="Limit number of entries shown")
@click.option("--oneline", is_flag=True, help="Compact one-line output per entry")
@click.option("--log", "log_path_str", default=None, help="Path to .ailog file")
def log_cmd(tag: tuple, agent: Optional[str], limit: Optional[int], oneline: bool, log_path_str: Optional[str]):
    """Show a chronological list of log entries.

    \b
    Examples:
      ailog log
      ailog log --tag refactor
      ailog log --agent claude --limit 20
      ailog log --oneline
    """
    log_path = Path(log_path_str) if log_path_str else _find_log_path()
    entries = _load_entries(log_path)

    if not entries:
        click.echo("No entries found. Use `ailog add` to log your first entry.")
        return

    # Filters
    if tag:
        tag_set = set(tag)
        entries = [e for e in entries if tag_set.intersection(e.get("tags", []))]
    if agent:
        entries = [e for e in entries if e.get("agent") == agent]

    # Most recent first
    entries = list(reversed(entries))

    if limit:
        entries = entries[:limit]

    if not entries:
        click.echo("No entries match the given filters.")
        return

    click.echo(f"{click.style(str(len(entries)), bold=True)} entries\n")

    for entry in entries:
        if oneline:
            ts = entry.get("ts", "")[:10]
            agent_name = entry.get("agent", "?")
            entry_id = entry.get("id", "")[:8]
            tags = entry.get("tags", [])
            tag_str = " " + " ".join(f"[{t}]" for t in tags) if tags else ""
            msg_preview = entry.get("msg", "")[:72]
            if len(entry.get("msg", "")) > 72:
                msg_preview += "…"
            click.echo(
                click.style(f"{ts} {agent_name} {entry_id}", fg="cyan")
                + tag_str
                + f"  {msg_preview}"
            )
        else:
            click.echo(_format_entry(entry))
            click.echo()


@main.command()
@click.option("--log", "log_path_str", default=None, help="Path to .ailog file")
def stats(log_path_str: Optional[str]):
    """Show summary statistics for the log."""
    log_path = Path(log_path_str) if log_path_str else _find_log_path()
    entries = _load_entries(log_path)

    if not entries:
        click.echo("No entries found.")
        return

    agents: dict[str, int] = {}
    all_tags: dict[str, int] = {}
    embedded_count = 0

    for e in entries:
        a = e.get("agent", "unknown")
        agents[a] = agents.get(a, 0) + 1
        for t in e.get("tags", []):
            all_tags[t] = all_tags.get(t, 0) + 1
        if e.get("embedding"):
            embedded_count += 1

    first_ts = entries[0].get("ts", "")[:10]
    last_ts = entries[-1].get("ts", "")[:10]

    click.echo(f"\n{click.style('ailog stats', bold=True)}")
    click.echo(f"  File:     {log_path}")
    click.echo(f"  Entries:  {len(entries)}  ({embedded_count} with embeddings)")
    click.echo(f"  Span:     {first_ts} → {last_ts}")

    click.echo(f"\n  {click.style('Agents:', bold=True)}")
    for a, count in sorted(agents.items(), key=lambda x: -x[1]):
        click.echo(f"    {a}: {count}")

    if all_tags:
        click.echo(f"\n  {click.style('Tags:', bold=True)}")
        for t, count in sorted(all_tags.items(), key=lambda x: -x[1]):
            click.echo(f"    {t}: {count}")

    click.echo()


@main.command()
@click.option("--log", "log_path_str", default=None, help="Path to .ailog file")
def install_hook(log_path_str: Optional[str]):
    """Install a git post-commit hook that links commits to ailog entries.

    The hook reads the most recent .ailog entry and appends its ID to the
    commit message as a trailer: Ailog-Entry: <id>
    """
    hook_path = Path(".git/hooks/post-commit")
    if not Path(".git").exists():
        click.echo("Error: not a git repository (no .git directory found).", err=True)
        sys.exit(1)

    hook_content = """#!/usr/bin/env bash
# ailog post-commit hook — links commits to ailog work log entries
AILOG_FILE=".ailog"
if [ ! -f "$AILOG_FILE" ]; then exit 0; fi

LAST_ID=$(tail -1 "$AILOG_FILE" | python3 -c "import sys,json; e=json.load(sys.stdin); print(e.get('id',''))" 2>/dev/null)
if [ -z "$LAST_ID" ]; then exit 0; fi

git interpret-trailers --if-exists addIfDifferent --trailer "Ailog-Entry: $LAST_ID" --in-place "$(git rev-parse --git-dir)/COMMIT_EDITMSG"
"""

    if hook_path.exists():
        click.echo(f"Warning: {hook_path} already exists. Appending ailog hook...")
        with hook_path.open("a") as f:
            f.write("\n" + hook_content)
    else:
        hook_path.write_text(hook_content)
        hook_path.chmod(0o755)

    click.echo(click.style("✓ post-commit hook installed", fg="green"))
    click.echo("  Each commit will now include an Ailog-Entry trailer referencing the last log entry.")
