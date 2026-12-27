"""Review queue in SQLite. Only redacted invoice text is stored."""
import json
import sqlite3
from pathlib import Path

from pydantic import BaseModel

from .chain import SYSTEM_PROMPT, Example
from .redact import redact, redact_entry
from .schema import JournalEntry
from .validate import validate


def to_chat(redacted_text: str, entry: JournalEntry) -> dict:
    """One fine-tuning example in the chat messages format."""
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": redacted_text},
        {"role": "assistant", "content": redact_entry(entry)},
    ]}


class Store:
    """TriageStore overrides these four for client messages."""
    table, schema = "entries", JournalEntry
    check, to_chat = staticmethod(validate), staticmethod(to_chat)

    def __init__(self, path: str):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute(
            f"CREATE TABLE IF NOT EXISTS {self.table} (id INTEGER PRIMARY KEY, source TEXT, text TEXT,"
            " entry TEXT, flags TEXT, status TEXT DEFAULT 'pending')"
        )

    def add(self, source: str, text: str, entry: BaseModel) -> tuple[int, list[str]]:
        text = redact(text)
        flags = self.check(entry, text)
        with self.db:
            cur = self.db.execute(
                f"INSERT INTO {self.table} (source, text, entry, flags) VALUES (?, ?, ?, ?)",
                (source, text, entry.model_dump_json(), json.dumps(flags)),
            )
        return cur.lastrowid, flags

    def rows(self, *statuses: str) -> list[sqlite3.Row]:
        marks = ",".join("?" * len(statuses))
        return self.db.execute(f"SELECT * FROM {self.table} WHERE status IN ({marks}) ORDER BY id", statuses).fetchall()

    def decide(self, entry_id: int, status: str, corrected: BaseModel | None = None, force: bool = False) -> None:
        row = self.db.execute(f"SELECT * FROM {self.table} WHERE id = ?", (entry_id,)).fetchone()
        if row is None:
            raise ValueError(f"no entry {entry_id}")
        if row["status"] != "pending":
            raise ValueError(f"entry {entry_id} is already {row['status']}")
        entry = corrected or self.schema.model_validate_json(row["entry"])
        flags = self.check(entry, row["text"])
        if flags and status != "rejected" and not force:
            raise ValueError(f"entry {entry_id} is flagged ({'; '.join(flags)}); correct it or use --force")
        with self.db:
            self.db.execute(
                f"UPDATE {self.table} SET entry = ?, flags = ?, status = ? WHERE id = ?",
                (entry.model_dump_json(), json.dumps(flags), status, entry_id),
            )

    def examples(self, count: int, exclude: set[str]) -> list[Example]:
        """Newest reviewed entries without flags, for the prompt. `exclude` holds redacted invoice texts.

        shortcut: newest first, not one per account; pick by account once the queue is large.
        """
        rows = [r for r in self.rows("approved", "corrected") if r["flags"] == "[]" and r["text"] not in exclude]
        return [(r["text"], JournalEntry.model_validate_json(r["entry"])) for r in rows[::-1][:count]]

    def export(self, path: str) -> int:
        rows = self.rows("approved", "corrected")
        with Path(path).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(self.to_chat(r["text"], self.schema.model_validate_json(r["entry"]))) + "\n")
        return len(rows)
