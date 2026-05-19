"""ailog — AI work log with semantic search.

A file-based RAG tool for AI agents to log work entries describing why they
made changes, searchable later for codebase context.
"""

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import click

from ailog.config import Config, config_path, load_config, write_config
from ailog.embeddings import embed, embed_query, get_voyage_client
from ailog.index import ensure_index, upsert_one
from ailog.search import rank
from ailog.storage import AILOG_FILE, append_entry, find_log_path, find_repo_root, load_entries

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve(log_path_str: str | None) -> tuple[Path, Config]:
    """Resolve the .ailog path and its per-repo config."""
    log_path = Path(log_path_str) if log_path_str else find_log_path()
    return log_path, load_config(log_path.parent)


def _ensure_gitignore_entry(repo_root: Path, entry: str) -> bool:
    """Append `entry` to repo_root/.gitignore if not already present."""
    gitignore = repo_root / ".gitignore"
    lines = gitignore.read_text().splitlines() if gitignore.exists() else []
    if entry in (line.strip() for line in lines):
        return False
    with gitignore.open("a") as f:
        if lines and lines[-1].strip():
            f.write("\n")
        f.write(entry + "\n")
    return True


def _format_entry(entry: dict, show_score: float | None = None) -> str:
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
def init():
    """Initialize ailog in the current git repository.

    Creates an empty .ailog log, an ailog.toml config (storage = "cache"),
    and gitignores the regenerable embedding cache.
    """
    repo_root = find_repo_root() or Path.cwd()
    log_path = repo_root / AILOG_FILE

    created_log = not log_path.exists()
    if created_log:
        log_path.touch()

    cfg_path = config_path(repo_root)
    created_cfg = not cfg_path.exists()
    if created_cfg:
        write_config(repo_root, Config(storage="cache"))

    ignored = _ensure_gitignore_entry(repo_root, ".ailog.cache/")

    click.echo(click.style("✓ ailog initialized", fg="green"))
    click.echo(f"  Log:     {log_path}{'  (created)' if created_log else '  (exists)'}")
    click.echo(f"  Config:  {cfg_path}{'  (created)' if created_cfg else '  (exists)'}")
    if ignored:
        click.echo("  Added .ailog.cache/ to .gitignore")


@main.command()
@click.argument("message")
@click.option("--agent", "-a", default="ai", show_default=True, help="Agent name (e.g. claude, gpt, human)")
@click.option("--tag", "-t", multiple=True, help="Tag(s) for this entry (repeatable: -t refactor -t auth)")
@click.option("--log", "log_path_str", default=None, help="Path to .ailog file (default: auto-detect)")
@click.option("--json", "output_json", is_flag=True, help="Emit machine-readable JSON")
def add(message: str, agent: str, tag: tuple, log_path_str: str | None, output_json: bool):
    """Append a new log entry with an embedded vector.

    \b
    Examples:
      ailog add "Extracted JWT logic into middleware to remove duplication"
      ailog add "Fixed race condition in order processor" -a claude -t bugfix -t async
    """
    if not message.strip():
        click.echo("Error: entry message is empty.", err=True)
        raise SystemExit(1)

    log_path, config = _resolve(log_path_str)

    client = get_voyage_client()

    click.echo(f"Embedding entry with {config.model}...", err=True)
    embedding = embed(client, message, model=config.model)

    entry_id = str(uuid.uuid4())
    entry: dict = {
        "id": entry_id,
        "ts": datetime.now(UTC).isoformat(),
        "agent": agent,
        "tags": list(tag),
        "msg": message,
    }
    if config.storage == "inline":
        entry["embedding"] = embedding

    append_entry(log_path, entry)

    if config.storage == "cache":
        upsert_one(log_path, entry_id, message, config.model, embedding)

    if output_json:
        click.echo(json.dumps({"id": entry_id}))
    else:
        click.echo(click.style(f"✓ logged {entry_id[:8]}", fg="green"))


@main.command()
@click.argument("query")
@click.option("--top", "-k", default=5, show_default=True, help="Number of results to return")
@click.option("--tag", "-t", multiple=True, help="Filter results to entries with this tag")
@click.option("--log", "log_path_str", default=None, help="Path to .ailog file")
@click.option("--json", "output_json", is_flag=True, help="Emit machine-readable JSON")
def search(query: str, top: int, tag: tuple, log_path_str: str | None, output_json: bool):
    """Search log entries by semantic similarity.

    \b
    Examples:
      ailog search "why did we change the auth flow"
      ailog search "database connection handling" --top 10
      ailog search "refactor" --tag cleanup
    """
    log_path, config = _resolve(log_path_str)
    entries = load_entries(log_path)

    if not entries:
        click.echo("[]" if output_json else "No entries found. Use `ailog add` to log your first entry.")
        return

    if tag:
        tag_set = set(tag)
        entries = [e for e in entries if tag_set.intersection(e.get("tags", []))]
        if not entries:
            click.echo("[]" if output_json else f"No entries found with tag(s): {', '.join(tag)}")
            return

    client = get_voyage_client()
    click.echo(f"Embedding query with {config.model}...", err=True)
    query_vec = embed_query(client, query, model=config.model)

    if config.storage == "inline":
        vectors = {e["id"]: e["embedding"] for e in entries if e.get("id") and e.get("embedding")}
    else:
        vectors, _ = ensure_index(log_path, entries, client, config.model)

    by_id = {e["id"]: e for e in entries if e.get("id") in vectors}
    if not by_id:
        if output_json:
            click.echo("[]")
        else:
            click.echo("No entries with embeddings found.", err=True)
        return

    ranked = rank(query_vec, [(eid, vectors[eid]) for eid in by_id])
    top_results = ranked[:top]

    if output_json:
        payload = [
            {
                "id": by_id[eid].get("id"),
                "ts": by_id[eid].get("ts"),
                "agent": by_id[eid].get("agent"),
                "tags": by_id[eid].get("tags", []),
                "msg": by_id[eid].get("msg"),
                "score": round(score, 6),
            }
            for eid, score in top_results
        ]
        click.echo(json.dumps(payload, indent=2))
        return

    click.echo(f"\n{click.style(f'Top {len(top_results)} results for:', bold=True)} {query}\n")
    for entry_id, score in top_results:
        click.echo(_format_entry(by_id[entry_id], show_score=score))
        click.echo()


@main.command()
@click.option("--log", "log_path_str", default=None, help="Path to .ailog file")
def reindex(log_path_str: str | None):
    """Rebuild the local embedding cache from .ailog.

    Run this after cloning a repo onto a new machine (cache storage mode).
    """
    log_path, config = _resolve(log_path_str)

    if config.storage != "cache":
        click.echo("Storage mode is 'inline' — embeddings live in .ailog, nothing to reindex.")
        return

    entries = load_entries(log_path)
    if not entries:
        click.echo("No entries found.")
        return

    client = get_voyage_client()
    click.echo(f"Reindexing {len(entries)} entries with {config.model}...", err=True)
    vectors, newly_embedded = ensure_index(log_path, entries, client, config.model)

    click.echo(
        click.style(
            f"✓ index rebuilt: {len(vectors)} entries cached ({newly_embedded} newly embedded)",
            fg="green",
        )
    )


@main.command("log")
@click.option("--tag", "-t", multiple=True, help="Filter by tag")
@click.option("--agent", "-a", default=None, help="Filter by agent name")
@click.option("--limit", "-n", default=None, type=int, help="Limit number of entries shown")
@click.option("--oneline", is_flag=True, help="Compact one-line output per entry")
@click.option("--log", "log_path_str", default=None, help="Path to .ailog file")
@click.option("--json", "output_json", is_flag=True, help="Emit machine-readable JSON")
def log_cmd(
    tag: tuple,
    agent: str | None,
    limit: int | None,
    oneline: bool,
    log_path_str: str | None,
    output_json: bool,
):
    """Show a chronological list of log entries.

    \b
    Examples:
      ailog log
      ailog log --tag refactor
      ailog log --agent claude --limit 20
      ailog log --oneline
    """
    log_path, _ = _resolve(log_path_str)
    entries = load_entries(log_path, drop_embeddings=True)

    if not entries:
        click.echo("[]" if output_json else "No entries found. Use `ailog add` to log your first entry.")
        return

    if tag:
        tag_set = set(tag)
        entries = [e for e in entries if tag_set.intersection(e.get("tags", []))]
    if agent:
        entries = [e for e in entries if e.get("agent") == agent]

    entries = list(reversed(entries))

    if limit:
        entries = entries[:limit]

    if not entries:
        click.echo("[]" if output_json else "No entries match the given filters.")
        return

    if output_json:
        click.echo(json.dumps(entries, indent=2))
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
@click.option("--json", "output_json", is_flag=True, help="Emit machine-readable JSON")
def stats(log_path_str: str | None, output_json: bool):
    """Show summary statistics for the log."""
    log_path, config = _resolve(log_path_str)
    entries = load_entries(log_path)

    if not entries:
        if output_json:
            click.echo(json.dumps({"entries": 0}))
        else:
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

    if output_json:
        click.echo(json.dumps({
            "file": str(log_path),
            "storage": config.storage,
            "entries": len(entries),
            "inline_embeddings": embedded_count,
            "span": {"first": first_ts, "last": last_ts},
            "agents": dict(sorted(agents.items(), key=lambda x: -x[1])),
            "tags": dict(sorted(all_tags.items(), key=lambda x: -x[1])),
        }, indent=2))
        return

    click.echo(f"\n{click.style('ailog stats', bold=True)}")
    click.echo(f"  File:     {log_path}")
    click.echo(f"  Storage:  {config.storage}")
    click.echo(f"  Entries:  {len(entries)}  ({embedded_count} with inline embeddings)")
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
def install_hook(log_path_str: str | None):
    """Install a git post-commit hook that links commits to ailog entries.

    The hook reads the most recent .ailog entry and appends its ID to the
    commit message as a trailer: Ailog-Entry: <id>
    """
    hook_path = Path(".git/hooks/post-commit")
    if not Path(".git").exists():
        click.echo("Error: not a git repository (no .git directory found).", err=True)
        raise SystemExit(1)

    hook_marker = "# ailog post-commit hook"
    hook_content = """#!/usr/bin/env bash
# ailog post-commit hook — links commits to ailog work log entries
AILOG_FILE=".ailog"
if [ ! -f "$AILOG_FILE" ]; then exit 0; fi

LAST_ID=$(tail -1 "$AILOG_FILE" | python3 -c "import sys,json; e=json.load(sys.stdin); print(e.get('id',''))" 2>/dev/null)
if [ -z "$LAST_ID" ]; then exit 0; fi

git interpret-trailers --if-exists addIfDifferent --trailer "Ailog-Entry: $LAST_ID" --in-place "$(git rev-parse --git-dir)/COMMIT_EDITMSG"
"""

    if hook_path.exists():
        if hook_marker in hook_path.read_text():
            click.echo("ailog post-commit hook already installed — nothing to do.")
            return
        click.echo(f"Warning: {hook_path} already exists. Appending ailog hook...")
        with hook_path.open("a") as f:
            f.write("\n" + hook_content)
        hook_path.chmod(0o755)
    else:
        hook_path.write_text(hook_content)
        hook_path.chmod(0o755)

    click.echo(click.style("✓ post-commit hook installed", fg="green"))
    click.echo("  Each commit will now include an Ailog-Entry trailer referencing the last log entry.")
