import importlib.resources
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone

from app.models import Client, ClientCreate, Document, DocumentCreate

DOC_MIN_SCORE = 0.2


class Database:
    def __init__(self, path: str, embedding_dim: int):
        """Open SQLite with sqlite-vector and initialize schema. Requires SQLite load_extension support."""
        self._lock = threading.Lock()
        self._embedding_dim = embedding_dim
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")

        ext_path = importlib.resources.files("sqlite_vector.binaries") / "vector"
        self.conn.enable_load_extension(True)
        self.conn.load_extension(str(ext_path))
        self.conn.enable_load_extension(False)

        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS clients (
                id TEXT PRIMARY KEY,
                first_name TEXT NOT NULL,
                last_name TEXT NOT NULL,
                email TEXT NOT NULL,
                description TEXT,
                social_links TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT UNIQUE NOT NULL,
                client_id TEXT NOT NULL REFERENCES clients(id),
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                embedding BLOB NOT NULL
            );
            """
        )
        self.conn.execute(
            "SELECT vector_init('documents', 'embedding', ?)",
            (f"type=FLOAT32,dimension={self._embedding_dim},distance=COSINE",),
        )
        self.conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self.conn.close()

    def create_client(self, data: ClientCreate) -> Client:
        """Insert and return a new client. Duplicate emails are allowed."""
        client = Client(id=str(uuid.uuid4()), **data.model_dump())
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO clients (id, first_name, last_name, email, description, social_links)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    client.id,
                    client.first_name,
                    client.last_name,
                    client.email,
                    client.description,
                    json.dumps(client.social_links),
                ),
            )
            self.conn.commit()
        return client

    def client_exists(self, client_id: str) -> bool:
        """Return True if a client with client_id exists."""
        with self._lock:
            row = self.conn.execute("SELECT 1 FROM clients WHERE id = ?", (client_id,)).fetchone()
        return row is not None

    def create_document(
        self,
        client_id: str,
        data: DocumentCreate,
        embedding: bytes,
    ) -> Document:
        """Insert and return a client document. Raises sqlite3.IntegrityError if client_id does not exist."""
        doc = Document(
            id=str(uuid.uuid4()),
            client_id=client_id,
            title=data.title,
            content=data.content,
            created_at=datetime.now(timezone.utc),
        )
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO documents (id, client_id, title, content, created_at, embedding)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.id,
                    doc.client_id,
                    doc.title,
                    doc.content,
                    doc.created_at.isoformat(),
                    embedding,
                ),
            )
            self.conn.commit()
        return doc

    def get_document(self, document_id: str) -> Document | None:
        """Return a document by id, or None if it does not exist."""
        with self._lock:
            row = self.conn.execute(
                """
                SELECT id, client_id, title, content, created_at
                FROM documents
                WHERE id = ?
                """,
                (document_id,),
            ).fetchone()
        if row is None:
            return None
        return Document.model_validate(dict(row))

    def search_clients(self, query: str, limit: int = 20) -> list[tuple[float, Client]]:
        """Return up to limit (score, client) matches via case-insensitive full-string SQL search (no tokenization)."""
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT id, first_name, last_name, email, description, social_links, score
                FROM (
                    SELECT
                        id, first_name, last_name, email, description, social_links,
                        CASE
                            WHEN LOWER(email) = :q OR LOWER(first_name || ' ' || last_name) = :q THEN 1.0
                            WHEN INSTR(LOWER(email), :q) > 0 OR INSTR(LOWER(first_name || ' ' || last_name), :q) > 0 THEN 0.95
                            WHEN INSTR(LOWER(description), :q) > 0 THEN 0.85
                            ELSE 0.0
                        END AS score
                    FROM clients
                )
                WHERE score > 0
                ORDER BY score DESC
                LIMIT :limit
                """,
                {"q": query.lower(), "limit": limit},
            ).fetchall()
        results: list[tuple[float, Client]] = []
        for row in rows:
            data = dict(row)
            score = float(data.pop("score"))
            data["social_links"] = json.loads(data["social_links"])
            results.append((score, Client.model_validate(data)))
        return results

    def search_documents(
        self,
        query_embedding: bytes,
        limit: int = 20,
        min_score: float = DOC_MIN_SCORE,
    ) -> list[tuple[float, Document]]:
        """Return up to limit (score, document) cosine matches. Expects FLOAT32 bytes matching embedding_dim; fewer than limit may be returned after min_score filtering."""
        with self._lock:
            rows = self.conn.execute(
                """
                SELECT d.id, d.client_id, d.title, d.content, d.created_at,
                       ROUND(1.0 - v.distance, 4) AS score
                FROM vector_full_scan('documents', 'embedding', :embedding, :limit) AS v
                JOIN documents AS d ON d.rowid = v.rowid
                WHERE ROUND(1.0 - v.distance, 4) >= :min_score
                ORDER BY v.distance ASC
                """,
                {"embedding": query_embedding, "limit": limit, "min_score": min_score},
            ).fetchall()
        results: list[tuple[float, Document]] = []
        for row in rows:
            data = dict(row)
            score = float(data.pop("score"))
            results.append((score, Document.model_validate(data)))
        return results
