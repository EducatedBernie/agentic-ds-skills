"""Append-only, hash-chained run ledger.

Every guarded action (split, CV, freeze, holdout, ...) is recorded here. Each
entry stores the SHA-256 of the previous entry, so editing or deleting a line
breaks the chain and `verify()` reports it. This is what makes the anti-reward-
hacking guarantees auditable after the fact instead of "trust me".
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str | None:
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _entry_hash(entry: dict) -> str:
    body = {k: entry[k] for k in ("seq", "ts", "event", "payload", "prev")}
    return sha256_text(json.dumps(body, sort_keys=True, default=str))


class Ledger:
    def __init__(self, path: Path):
        self.path = Path(path)

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    def append(self, event: str, **payload) -> dict:
        entries = self.entries()
        prev = entries[-1]["hash"] if entries else GENESIS
        entry = {
            "seq": len(entries),
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event": event,
            "payload": payload,
            "prev": prev,
        }
        entry["hash"] = _entry_hash(json.loads(json.dumps(entry, default=str)))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(entry, default=str) + "\n")
        return entry

    def events(self, name: str) -> list[dict]:
        return [e for e in self.entries() if e["event"] == name]

    def count(self, name: str) -> int:
        return len(self.events(name))

    def last(self, name: str) -> dict | None:
        ev = self.events(name)
        return ev[-1] if ev else None

    def verify(self) -> list[str]:
        """Return a list of integrity problems (empty list == chain intact)."""
        problems = []
        prev = GENESIS
        for i, e in enumerate(self.entries()):
            if e.get("seq") != i:
                problems.append(f"entry {i}: seq is {e.get('seq')}, expected {i}")
            if e.get("prev") != prev:
                problems.append(f"entry {i} ({e.get('event')}): prev-hash mismatch (line edited, removed or reordered)")
            if _entry_hash(e) != e.get("hash"):
                problems.append(f"entry {i} ({e.get('event')}): content hash mismatch (payload edited)")
            prev = e.get("hash")
        return problems
