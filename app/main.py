import os
import sqlite3
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request, status
from pydantic import StringConstraints

from app import ml
from app.db import Database
from app.models import (
    Client,
    ClientCreate,
    ClientSearchResult,
    Document,
    DocumentCreate,
    DocumentSearchResult,
    DocumentSummary,
    SearchResult,
)


def create_app(db_path: str | None = None) -> FastAPI:
    """Build the FastAPI app. Uses db_path, falling back to DATABASE_PATH or 'assignment.db'."""
    path = db_path or os.getenv("DATABASE_PATH", "assignment.db")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ml.preload()
        app.state.db = Database(path, embedding_dim=ml.EMBEDDING_DIM)
        try:
            yield
        finally:
            app.state.db.close()

    app = FastAPI(title="Assignment Search API", version="1.0.0", lifespan=lifespan)

    @app.post("/clients", response_model=Client, status_code=status.HTTP_201_CREATED)
    def create_client(payload: ClientCreate, request: Request) -> Client:
        """Create a new client."""
        return request.app.state.db.create_client(payload)

    @app.post(
        "/clients/{id}/documents",
        response_model=Document,
        status_code=status.HTTP_201_CREATED,
    )
    def create_document(id: str, payload: DocumentCreate, request: Request) -> Document:
        """Upload a document for a client, generating its embedding. Returns 404 if the client does not exist."""
        db: Database = request.app.state.db
        embedding = ml.embed(f"{payload.title}\n{payload.content}")
        try:
            return db.create_document(id, payload, embedding=embedding)
        except sqlite3.IntegrityError as exc:
            if exc.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND, detail="Client not found"
                ) from exc
            raise

    @app.get("/documents/{id}/summary", response_model=DocumentSummary)
    def get_document_summary(id: str, request: Request) -> DocumentSummary:
        """Generate and return a summary of the document's content on the fly. Returns 404 if the document does not exist."""
        doc = request.app.state.db.get_document(id)
        if doc is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
        return DocumentSummary(document_id=doc.id, summary=ml.summarize(doc.content))

    @app.get("/search", response_model=list[SearchResult])
    def search(
        request: Request,
        q: Annotated[
            str,
            StringConstraints(strip_whitespace=True, min_length=1),
            Query(description="Search query for clients and documents"),
        ],
    ) -> list[SearchResult]:
        """Search clients (lexical, scored 0.85–1.0) and documents (semantic cosine similarity), returning up to 20 of each sorted by score."""
        db: Database = request.app.state.db
        client_hits = [
            ClientSearchResult(score=score, client=client)
            for score, client in db.search_clients(q, limit=20)
        ]
        doc_hits = [
            DocumentSearchResult(score=score, document=doc)
            for score, doc in db.search_documents(ml.embed(q), limit=20)
        ]
        results: list[SearchResult] = [*client_hits, *doc_hits]
        results.sort(key=lambda r: r.score, reverse=True)
        return results

    return app


app = create_app()
