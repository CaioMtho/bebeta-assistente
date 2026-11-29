from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import datetime
from pathlib import Path
import sqlite3
from typing import Iterator

from pln_proj.utils import normalize_text


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class Note:
    note_id: int
    content: str
    completed: bool
    created_at: str
    updated_at: str


class Database:
    def __init__(self, database_path: Path | str) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _init_schema(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    completed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    intent TEXT,
                    confidence REAL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def migrate_legacy_txt(self, legacy_path: Path | str) -> int:
        path = Path(legacy_path)
        with self.connect() as connection:
            record = connection.execute(
                "SELECT value FROM metadata WHERE key = 'legacy_txt_migrated'"
            ).fetchone()
            if record is not None:
                return 0

            imported = 0
            if path.exists():
                timestamp = _utc_now_iso()
                lines = [
                    line.strip()
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                for line in lines:
                    connection.execute(
                        """
                        INSERT INTO notes (content, completed, created_at, updated_at)
                        VALUES (?, 0, ?, ?)
                        """,
                        (line, timestamp, timestamp),
                    )
                    imported += 1

            connection.execute(
                "INSERT INTO metadata (key, value) VALUES ('legacy_txt_migrated', '1')"
            )
            return imported


class NoteRepository:
    def __init__(self, database: Database) -> None:
        self.database = database

    @staticmethod
    def _record_to_note(record: sqlite3.Row) -> Note:
        return Note(
            note_id=int(record["id"]),
            content=str(record["content"]),
            completed=bool(record["completed"]),
            created_at=str(record["created_at"]),
            updated_at=str(record["updated_at"]),
        )

    def create(self, content: str) -> Note:
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("Note content cannot be empty.")
        timestamp = _utc_now_iso()
        with self.database.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO notes (content, completed, created_at, updated_at)
                VALUES (?, 0, ?, ?)
                """,
                (cleaned, timestamp, timestamp),
            )
            note_id = int(cursor.lastrowid)
        return Note(
            note_id=note_id,
            content=cleaned,
            completed=False,
            created_at=timestamp,
            updated_at=timestamp,
        )

    def get_by_id(self, note_id: int) -> Note | None:
        with self.database.connect() as connection:
            record = connection.execute(
                "SELECT * FROM notes WHERE id = ?", (note_id,)
            ).fetchone()
            return self._record_to_note(record) if record is not None else None

    def list_all(self, *, include_completed: bool = True) -> list[Note]:
        query_sql = "SELECT * FROM notes"
        if not include_completed:
            query_sql += " WHERE completed = 0"
        query_sql += " ORDER BY completed ASC, id ASC"

        with self.database.connect() as connection:
            records = connection.execute(query_sql).fetchall()
        return [self._record_to_note(record) for record in records]

    def find_matches(self, query: str) -> list[Note]:
        normalized_query = " ".join(normalize_text(query).split())
        if not normalized_query:
            return []

        normalized_notes = [
            (note, " ".join(normalize_text(note.content).split()))
            for note in self.list_all()
        ]
        exact_matches = [
            note
            for note, normalized_content in normalized_notes
            if normalized_query in normalized_content
        ]
        if exact_matches:
            return exact_matches

        tokens = [token for token in normalized_query.split() if len(token) > 2]
        if not tokens:
            return []

        scored: list[tuple[int, Note]] = []
        for note, normalized_content in normalized_notes:
            hits = sum(1 for token in tokens if token in normalized_content)
            if hits > 0:
                scored.append((hits, note))
        scored.sort(key=lambda scored_entry: (-scored_entry[0], scored_entry[1].note_id))
        return [scored_entry[1] for scored_entry in scored]

    def update(
        self,
        note_id: int,
        *,
        content: str | None = None,
        completed: bool | None = None,
    ) -> Note | None:
        with self.database.connect() as connection:
            record = connection.execute(
                "SELECT * FROM notes WHERE id = ?", (note_id,)
            ).fetchone()
            if record is None:
                return None

            existing = self._record_to_note(record)
            new_content = existing.content if content is None else content.strip()
            if not new_content:
                raise ValueError("Note content cannot be empty.")
            new_completed = existing.completed if completed is None else bool(completed)
            timestamp = _utc_now_iso()

            connection.execute(
                """
                UPDATE notes
                SET content = ?, completed = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_content, int(new_completed), timestamp, note_id),
            )
            return Note(
                note_id=existing.note_id,
                content=new_content,
                completed=new_completed,
                created_at=existing.created_at,
                updated_at=timestamp,
            )

    def delete(self, note_id: int) -> bool:
        with self.database.connect() as connection:
            cursor = connection.execute("DELETE FROM notes WHERE id = ?", (note_id,))
            return cursor.rowcount > 0

    def clear_all(self) -> int:
        with self.database.connect() as connection:
            cursor = connection.execute("DELETE FROM notes")
            return int(cursor.rowcount)


class ChatHistoryRepository:
    def __init__(self, database: Database) -> None:
        self.database = database

    def add(
        self,
        role: str,
        content: str,
        *,
        intent: str | None = None,
        confidence: float | None = None,
    ) -> None:
        timestamp = _utc_now_iso()
        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT INTO chat_history (role, content, intent, confidence, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (role, content, intent, confidence, timestamp),
            )
