import sqlite3
import struct

import pytest

from app.db import Database
from app.models import ClientCreate, DocumentCreate


def _vec(*values: float) -> bytes:
    return struct.pack(f"{len(values)}f", *values)


@pytest.fixture()
def db(tmp_path):
    database = Database(str(tmp_path / "test.db"), embedding_dim=4)
    try:
        yield database
    finally:
        database.close()


def test_create_client(db: Database):
    client = db.create_client(
        ClientCreate(
            first_name="John",
            last_name="Doe",
            email="john@example.com",
            social_links=["https://example.com/john"],
        )
    )
    assert client.id
    assert client.email == "john@example.com"
    assert client.social_links == ["https://example.com/john"]


def test_create_document_requires_existing_client(db: Database):
    with pytest.raises(sqlite3.IntegrityError):
        db.create_document(
            "nonexistent",
            DocumentCreate(title="Doc", content="Body"),
            embedding=_vec(1.0, 0.0, 0.0, 0.0),
        )


def test_get_document(db: Database):
    assert db.get_document("missing") is None

    client = db.create_client(
        ClientCreate(first_name="Jane", last_name="Doe", email="jane@example.com")
    )
    created = db.create_document(
        client.id,
        DocumentCreate(title="Doc", content="Body"),
        embedding=_vec(1.0, 0.0, 0.0, 0.0),
    )
    assert db.get_document(created.id) == created


def test_search_clients_scoring_and_order(db: Database):
    exact = db.create_client(
        ClientCreate(first_name="Assignment", last_name="Admin", email="assignment@example.com")
    )
    substring = db.create_client(
        ClientCreate(first_name="John", last_name="Doe", email="john@assignmentcorp.com")
    )
    desc_only = db.create_client(
        ClientCreate(
            first_name="Alice",
            last_name="Smith",
            email="alice@other.org",
            description="Referred by Assignment partner",
        )
    )
    db.create_client(
        ClientCreate(first_name="Bob", last_name="Jones", email="bob@other.org")
    )

    hits = db.search_clients("assignment@example.com")
    assert [(score, c.id) for score, c in hits] == [(1.0, exact.id)]

    hits = db.search_clients("Assignment")
    assert [(score, c.id) for score, c in hits] == [
        (0.95, exact.id),
        (0.95, substring.id),
        (0.85, desc_only.id),
    ]


def test_search_clients_limit(db: Database):
    for i in range(5):
        db.create_client(
            ClientCreate(first_name="User", last_name=f"N{i}", email=f"user{i}@example.com")
        )
    assert len(db.search_clients("user", limit=2)) == 2


def test_search_documents_similarity_and_min_score(db: Database):
    client = db.create_client(
        ClientCreate(first_name="Jane", last_name="Doe", email="jane@example.com")
    )
    exact_doc = db.create_document(
        client.id,
        DocumentCreate(title="Exact", content="Exact match"),
        embedding=_vec(1.0, 0.0, 0.0, 0.0),
    )
    db.create_document(
        client.id,
        DocumentCreate(title="Orthogonal", content="Unrelated"),
        embedding=_vec(0.0, 1.0, 0.0, 0.0),
    )
    db.create_document(
        client.id,
        DocumentCreate(title="Opposite", content="Opposite"),
        embedding=_vec(-1.0, 0.0, 0.0, 0.0),
    )

    hits = db.search_documents(_vec(1.0, 0.0, 0.0, 0.0), min_score=0.5)
    assert [(score, doc.id) for score, doc in hits] == [(1.0, exact_doc.id)]


def test_search_documents_limit(db: Database):
    client = db.create_client(
        ClientCreate(first_name="Jane", last_name="Doe", email="jane@example.com")
    )
    emb = _vec(1.0, 0.0, 0.0, 0.0)
    for i in range(5):
        db.create_document(
            client.id,
            DocumentCreate(title=f"Doc {i}", content="Content"),
            embedding=emb,
        )

    assert len(db.search_documents(emb, limit=3, min_score=0.0)) == 3


def test_persistence_across_restarts(tmp_path):
    db_path = str(tmp_path / "persisted.db")
    emb = _vec(1.0, 0.0, 0.0, 0.0)

    db1 = Database(db_path, embedding_dim=4)
    try:
        created_client = db1.create_client(
            ClientCreate(
                first_name="John",
                last_name="Doe",
                email="john.doe@assignmentcorp.com",
                description="Wealth management client",
            )
        )
        created_doc = db1.create_document(
            created_client.id,
            DocumentCreate(title="Utility Bill", content="Proof of residential address"),
            embedding=emb,
        )
    finally:
        db1.close()

    db2 = Database(db_path, embedding_dim=4)
    try:
        client_hits = db2.search_clients("AssignmentCorp")
        assert len(client_hits) == 1
        assert client_hits[0][1] == created_client

        assert db2.get_document(created_doc.id) == created_doc

        doc_hits = db2.search_documents(emb, min_score=0.5)
        assert len(doc_hits) == 1
        assert doc_hits[0][1] == created_doc
    finally:
        db2.close()
