"""Log file discovery and JSONL read/append for ailog."""

import json
import subprocess
import sys
from pathlib import Path

try:
    import fcntl
except ImportError:  # non-POSIX platforms
    fcntl = None  # type: ignore[assignment]

AILOG_FILE = ".ailog"


def find_repo_root() -> Path | None:
    """Return the git repository root containing cwd, or None if not in a repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    root = result.stdout.strip()
    return Path(root) if root else None


def find_log_path() -> Path:
    """Walk up from cwd to find .ailog; otherwise default to the repo root
    (so `add` from a subdirectory never creates a stray .ailog), or cwd."""
    cwd = Path.cwd()
    for parent in [cwd, *cwd.parents]:
        candidate = parent / AILOG_FILE
        if candidate.exists():
            return candidate
    base = find_repo_root() or cwd
    return base / AILOG_FILE


def load_entries(
    log_path: Path,
    drop_embeddings: bool = False,
    strict: bool = False,
) -> list[dict]:
    """Read a JSONL .ailog file.

    Malformed lines trigger a stderr warning naming the line number; in
    `strict` mode they raise a ValueError instead. When `drop_embeddings` is
    set, the (potentially large) inline `embedding` field is discarded as each
    line is parsed — used by commands like `log` that never need the vectors.
    """
    if not log_path.exists():
        return []
    entries = []
    with log_path.open() as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                if strict:
                    raise ValueError(f"{log_path}:{lineno}: malformed JSON: {exc}") from exc
                print(f"ailog: warning: skipping malformed line {lineno} in {log_path}", file=sys.stderr)
                continue
            if drop_embeddings:
                obj.pop("embedding", None)
            entries.append(obj)
    return entries


def append_entry(log_path: Path, entry: dict) -> None:
    """Append a single entry as a JSON line under an exclusive advisory lock,
    so concurrent `ailog add` calls cannot interleave their writes."""
    line = json.dumps(entry) + "\n"
    with log_path.open("a") as f:
        if fcntl is not None:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(line)
            f.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
