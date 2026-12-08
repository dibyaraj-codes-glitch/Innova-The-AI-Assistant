"""Persistent SQLite conversation history and explicitly saved facts."""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from pathlib import Path
import re
import sqlite3
from typing import Generator

logger = logging.getLogger(__name__)
_SCHEMA_VERSION = 2
_DEFAULT_DEVELOPERS = ("Prashant", "Anushka", "Mohan")
_MAX_TRAINING_INSTRUCTIONS = 20
_MAX_TRAINING_INSTRUCTION_LENGTH = 2000
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_STOP_WORDS = {
    "a", "about", "an", "are", "do", "does", "did", "have", "has", "is",
    "me", "my", "of", "our", "remember", "the", "that", "to", "what",
    "when", "where", "who", "you",
}
_SENSITIVE_PATTERNS = (
    re.compile(
        r"\b(password|passcode|passphrase|secret|credential|api[\s_-]?key|"
        r"access[\s_-]?token|private[\s_-]?key|social security|ssn|credit card|"
        r"bank account|address|passport|driver.?s license|date of birth|"
        r"phone number|medical|diagnosis|medication|health record)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", re.IGNORECASE),
    re.compile(r"\b\d{3}-?\d{2}-?\d{4}\b"),
    re.compile(
        r"\b(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}\b"
    ),
)


class MemoryStoreError(Exception):
    """Raised when persistent memory cannot safely complete an operation."""


class SensitiveFactError(MemoryStoreError):
    """Raised when a requested fact appears to contain sensitive information."""


class FactNotFoundError(MemoryStoreError):
    """Raised when an update targets a fact that does not exist."""


@dataclass(frozen=True)
class StoredMessage:
    id: int
    timestamp: str
    role: str
    content: str


@dataclass(frozen=True)
class Fact:
    id: int
    timestamp: str
    key: str
    value: str


class MemoryStore:
    """SQLite-backed storage with versioned schema and corrupt-file recovery."""

    def __init__(self, app_data_dir: Path | str) -> None:
        self.app_data_dir = Path(app_data_dir).expanduser()
        self.database_path = self.app_data_dir / "innova.sqlite3"
        try:
            self.app_data_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            raise MemoryStoreError("Could not create the application data directory.") from None

        try:
            self._initialize_schema()
        except MemoryStoreError as exc:
            if not self._is_corruption(exc.__cause__):
                raise
            self._quarantine_corrupt_database()
            self._initialize_schema()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        try:
            connection = sqlite3.connect(self.database_path, timeout=5)
        except sqlite3.DatabaseError as exc:
            raise MemoryStoreError("Could not open the memory database.") from exc
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except sqlite3.DatabaseError as exc:
            connection.rollback()
            raise MemoryStoreError("Memory database operation failed.") from exc
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize_schema(self) -> None:
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > _SCHEMA_VERSION:
                raise MemoryStoreError(
                    "Memory database was created by a newer application version."
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    "key" TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    "value" TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS training_instructions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    instruction TEXT NOT NULL UNIQUE COLLATE NOCASE
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS developer_names (
                    position INTEGER PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE COLLATE NOCASE
                )
                """
            )
            developer_count = connection.execute(
                "SELECT COUNT(*) FROM developer_names"
            ).fetchone()[0]
            if developer_count == 0:
                connection.executemany(
                    "INSERT INTO developer_names (position, name) VALUES (?, ?)",
                    enumerate(_DEFAULT_DEVELOPERS),
                )
            if version < _SCHEMA_VERSION:
                connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            integrity = connection.execute("PRAGMA quick_check").fetchone()[0]
            if integrity != "ok":
                raise sqlite3.DatabaseError("database integrity check failed")

    @staticmethod
    def _is_corruption(error: BaseException | None) -> bool:
        if error is None:
            return False
        message = str(error).lower()
        return any(
            marker in message
            for marker in ("malformed", "not a database", "disk image")
        )

    def _quarantine_corrupt_database(self) -> None:
        if not self.database_path.exists():
            return
        suffix = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
        quarantine_path = self.database_path.with_name(
            f"{self.database_path.name}.corrupt-{suffix}"
        )
        try:
            self.database_path.rename(quarantine_path)
        except OSError:
            raise MemoryStoreError(
                "Corrupt memory database could not be moved aside."
            ) from None
        logger.warning(
            "Corrupt memory database moved aside as %s", quarantine_path.name
        )

    @staticmethod
    def contains_sensitive_information(text: str) -> bool:
        """Conservatively identify common secrets and sensitive personal data."""
        return any(pattern.search(text) for pattern in _SENSITIVE_PATTERNS)

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _validate_fact(key: str, value: str) -> tuple[str, str]:
        key, value = key.strip(), value.strip()
        if not key or not value:
            raise ValueError("Fact key and value must not be empty.")
        if MemoryStore.contains_sensitive_information(f"{key} {value}"):
            raise SensitiveFactError("Sensitive information is not stored.")
        return key, value

    def save_message(self, role: str, content: str) -> int:
        if role not in {"user", "assistant"}:
            raise ValueError("Message role must be 'user' or 'assistant'.")
        if not content.strip():
            raise ValueError("Message content must not be empty.")
        if self.contains_sensitive_information(content):
            raise SensitiveFactError("Sensitive information is not stored.")
        with self._connect() as connection:
            cursor = connection.execute(
                "INSERT INTO messages (timestamp, role, content) VALUES (?, ?, ?)",
                (self._timestamp(), role, content),
            )
            return int(cursor.lastrowid)

    def get_recent_messages(
        self,
        limit: int = 20,
        *,
        after_id: int = 0,
    ) -> list[StoredMessage]:
        if limit < 0:
            raise ValueError("Message limit must not be negative.")
        if isinstance(after_id, bool) or not isinstance(after_id, int) or after_id < 0:
            raise ValueError("Message cursor must be a non-negative integer.")
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, timestamp, role, content
                FROM (
                    SELECT id, timestamp, role, content
                    FROM messages
                    WHERE id > ?
                    ORDER BY id DESC LIMIT ?
                )
                ORDER BY id ASC
                """,
                (after_id, limit),
            ).fetchall()
        return [StoredMessage(**dict(row)) for row in rows]

    def latest_message_id(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT MAX(id) FROM messages").fetchone()
        return int(row[0] or 0)

    def remember_fact(self, key: str, value: str) -> Fact:
        key, value = self._validate_fact(key, value)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO facts (timestamp, "key", "value") VALUES (?, ?, ?)
                ON CONFLICT("key") DO UPDATE SET
                    timestamp = excluded.timestamp,
                    "value" = excluded."value"
                """,
                (self._timestamp(), key, value),
            )
            row = connection.execute(
                'SELECT id, timestamp, "key" AS key, "value" AS value '
                'FROM facts WHERE "key" = ? COLLATE NOCASE',
                (key,),
            ).fetchone()
        return Fact(**dict(row))

    def update_fact(self, key: str, value: str) -> Fact:
        key, value = self._validate_fact(key, value)
        with self._connect() as connection:
            cursor = connection.execute(
                'UPDATE facts SET timestamp = ?, "value" = ? '
                'WHERE "key" = ? COLLATE NOCASE',
                (self._timestamp(), value, key),
            )
            if cursor.rowcount == 0:
                raise FactNotFoundError("No remembered fact matches that key.")
            row = connection.execute(
                'SELECT id, timestamp, "key" AS key, "value" AS value '
                'FROM facts WHERE "key" = ? COLLATE NOCASE',
                (key,),
            ).fetchone()
        return Fact(**dict(row))

    def get_fact(self, key: str) -> Fact | None:
        with self._connect() as connection:
            row = connection.execute(
                'SELECT id, timestamp, "key" AS key, "value" AS value '
                'FROM facts WHERE "key" = ? COLLATE NOCASE',
                (key.strip(),),
            ).fetchone()
        return Fact(**dict(row)) if row else None

    def list_facts(self) -> list[Fact]:
        with self._connect() as connection:
            rows = connection.execute(
                'SELECT id, timestamp, "key" AS key, "value" AS value '
                'FROM facts ORDER BY "key" COLLATE NOCASE'
            ).fetchall()
        return [Fact(**dict(row)) for row in rows]

    def search_facts(self, query: str, limit: int = 10) -> list[Fact]:
        terms = self._query_terms(query)
        if not terms or limit <= 0:
            return []
        facts = self.list_facts()
        scored: list[tuple[int, Fact]] = []
        for fact in facts:
            key_terms = set(self._query_terms(fact.key))
            value_terms = set(self._query_terms(fact.value))
            score = 3 * len(terms & key_terms) + len(terms & value_terms)
            if score:
                scored.append((score, fact))
        scored.sort(key=lambda pair: (pair[0], pair[1].timestamp), reverse=True)
        return [fact for _, fact in scored[:limit]]

    def delete_fact(self, key: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                'DELETE FROM facts WHERE "key" = ? COLLATE NOCASE', (key.strip(),)
            )
            return cursor.rowcount > 0

    def add_training_instruction(self, instruction: str) -> bool:
        instruction = instruction.strip()
        if not instruction:
            raise ValueError("Training instruction must not be empty.")
        if len(instruction) > _MAX_TRAINING_INSTRUCTION_LENGTH:
            raise ValueError(
                "Training instruction must be at most "
                f"{_MAX_TRAINING_INSTRUCTION_LENGTH} characters."
            )
        if self.contains_sensitive_information(instruction):
            raise SensitiveFactError("Sensitive information is not stored.")
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT 1 FROM training_instructions "
                "WHERE instruction = ? COLLATE NOCASE",
                (instruction,),
            ).fetchone()
            if existing is not None:
                return False
            count = connection.execute(
                "SELECT COUNT(*) FROM training_instructions"
            ).fetchone()[0]
            if count >= _MAX_TRAINING_INSTRUCTIONS:
                raise MemoryStoreError(
                    f"Training is limited to {_MAX_TRAINING_INSTRUCTIONS} "
                    "instructions."
                )
            connection.execute(
                "INSERT INTO training_instructions (timestamp, instruction) "
                "VALUES (?, ?)",
                (self._timestamp(), instruction),
            )
        return True

    def list_training_instructions(self) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT instruction FROM training_instructions ORDER BY id"
            ).fetchall()
        return [str(row["instruction"]) for row in rows]

    def get_developer_names(self) -> list[str]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT name FROM developer_names ORDER BY position"
            ).fetchall()
        if not rows:
            raise MemoryStoreError("The developer identity is missing.")
        return [str(row["name"]) for row in rows]

    def set_developer_names(self, names: list[str] | tuple[str, ...]) -> None:
        cleaned_names = [name.strip() for name in names]
        if not 1 <= len(cleaned_names) <= 8:
            raise ValueError("Provide between one and eight developer names.")
        if any(not name or len(name) > 60 for name in cleaned_names):
            raise ValueError("Each developer name must contain 1 to 60 characters.")
        normalized_names = [name.casefold() for name in cleaned_names]
        if len(set(normalized_names)) != len(normalized_names):
            raise ValueError("Developer names must be unique.")
        if self.contains_sensitive_information(" ".join(cleaned_names)):
            raise SensitiveFactError("Sensitive information is not stored.")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("DELETE FROM developer_names")
            connection.executemany(
                "INSERT INTO developer_names (position, name) VALUES (?, ?)",
                enumerate(cleaned_names),
            )

    @staticmethod
    def _query_terms(text: str) -> set[str]:
        terms = set()
        for token in _TOKEN_PATTERN.findall(text.lower()):
            if token.endswith("ies") and len(token) > 4:
                token = token[:-3] + "y"
            elif token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
                token = token[:-1]
            if token not in _STOP_WORDS:
                terms.add(token)
        return terms
