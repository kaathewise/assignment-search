# Assignment Search API

Search API across **clients** and **documents**, built with FastAPI, SQLite + [`sqlite-vector`](https://github.com/sqliteai/sqlite-vector), `all-MiniLM-L6-v2` embeddings, and `t5-small` document summarization on CPU-only PyTorch.

## Key Design Choices

- **Quick summary of document content** optional goal is interpreted as "create an endpoint that returns quick summary of a particular document".
- **Added non-functional requirement**: Make the storage persistent across process restarts and avoid loading all documents in memory at once. Everything else is motivated, first, by simplicity of code and then by footprint size.
- **Storage & Vector Search**: Ordinary SQLite tables (`clients`, `documents`) with a `BLOB` `embedding` column indexed via `sqlite-vector` (`FLOAT32`, 384-dim, cosine distance).
- **Client Matching & Ranking**: Case-insensitive full-string matching in SQL across `first_name`, `last_name`, `email`, and `description`. Lexical client matches are scored in `0.85–1.0`, intentionally ranking above fuzzy semantic document matches (cosine similarity typically `0.2–0.7`). No hybrid/substring search for documents.
- **ML Models (CPU-only)**:
  - `sentence-transformers/all-MiniLM-L6-v2` for semantic document embeddings.
  - `t5-small` for summarization.

## Limitations

- **Concurrency**: Database access is serialized through a single SQLite connection guarded by a `threading.Lock`, and ML inference runs synchronously on CPU inside the API process. This is suited for single-instance, low-to-moderate traffic; scaling horizontally or handling high concurrent write/upload load would require a multi-writer database (e.g., PostgreSQL with `pgvector`) and async/offloaded ML workers.
- **Document Size (Embedding & Summarization)**:
  - `all-MiniLM-L6-v2` has a **256-token** input limit—longer documents are truncated when generating embeddings rather than chunked.
  - `t5-small` has a **512-token** input limit—longer documents are truncated to 512 tokens and summarized in a single pass without chunking, so very long documents may lose information beyond the prefix.
- **Memory Requirements**: Preloading PyTorch (CPU), `all-MiniLM-L6-v2`, and `t5-small` at startup requires roughly **500MB of RAM** per process, with additional transient memory used during summarization. Running multiple Uvicorn workers multiplies this footprint.
- **Search Scaling**: Document search uses `vector_full_scan` (linear scan over stored embeddings), so query latency grows linearly with document count. For larger corpus we can consider background `vector_quantize` and `vector_quantize_scan`, improving query latency, but sacrificing freshness (newly inserted documents won't be immediately searchable).
- **Performance**:
  - Summarization happens on-the-fly each time with no caching.
  - Embedding is calculated even for documents that won't be eventually inserted because of a missing client.

## Setup

### Docker Compose (Recommended)

```bash
docker compose up --build
```

The API will be available at `http://localhost:8000` (Swagger UI at `http://localhost:8000/docs`).  
ML models are preloaded into the image at build time; SQLite data persists in the `db_data` volume.

### Local Development

Requires Python 3.11–3.13 with SQLite `enable_load_extension` support (e.g. Homebrew Python on macOS or standard Linux Python) and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
uv run uvicorn app.main:app --reload
```

### Running Tests

```bash
uv run pytest -v
```

## API Overview

Interactive OpenAPI 3.1.0 / Swagger documentation is served at **`GET /docs`** (and raw schema at **`GET /openapi.json`**).

| Method | Path | Description |
| :--- | :--- | :--- |
| `POST` | `/clients` | Create a client (`201 Created`). |
| `POST` | `/clients/{id}/documents` | Upload a document for a client and generate its embedding (`201 Created`, `404` if client missing). |
| `GET` | `/documents/{id}/summary` | Generate and return a summary of the document's content on the fly (`200 OK`, `404` if document missing). |
| `GET` | `/search?q=...` | Search clients (lexical) and documents (semantic), returning ranked results (`200 OK`). |

## Example Queries & Responses

### 1. Create a Client

```bash
curl -X POST http://localhost:8000/clients \
  -H "Content-Type: application/json" \
  -d '{
    "first_name": "John",
    "last_name": "Doe",
    "email": "john.doe@assignmentcorp.com",
    "description": "Enterprise account client",
    "social_links": ["https://linkedin.com/in/johndoe"]
  }'
```

Response (`201 Created`):
```json
{
  "id": "b6d9f1a4-3c8e-4c9b-9b70-8a6b5f0c1d2e",
  "first_name": "John",
  "last_name": "Doe",
  "email": "john.doe@assignmentcorp.com",
  "description": "Enterprise account client",
  "social_links": ["https://linkedin.com/in/johndoe"]
}
```

### 2. Upload a Document

```bash
curl -X POST http://localhost:8000/clients/b6d9f1a4-3c8e-4c9b-9b70-8a6b5f0c1d2e/documents \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Monthly Utility Bill",
    "content": "This electricity and gas utility bill is issued by Thames Power Ltd for 123 Main Street, London, confirming residential service for John Doe for October 2025 with a total amount due of 142.50 GBP."
  }'
```

Response (`201 Created`):
```json
{
  "id": "4e1c2b3a-7f8d-4a5b-8c9d-1e2f3a4b5c6d",
  "client_id": "b6d9f1a4-3c8e-4c9b-9b70-8a6b5f0c1d2e",
  "title": "Monthly Utility Bill",
  "content": "This electricity and gas utility bill is issued by Thames Power Ltd for 123 Main Street, London, confirming residential service for John Doe for October 2025 with a total amount due of 142.50 GBP.",
  "created_at": "2026-12-22T15:38:00+00:00"
}
```

### 3. Search Clients (`"AssignmentCorp"` -> `"john.doe@assignmentcorp.com"`)

```bash
curl "http://localhost:8000/search?q=AssignmentCorp"
```

Response (`200 OK`):
```json
[
  {
    "type": "client",
    "score": 0.95,
    "client": {
      "id": "b6d9f1a4-3c8e-4c9b-9b70-8a6b5f0c1d2e",
      "first_name": "John",
      "last_name": "Doe",
      "email": "john.doe@assignmentcorp.com",
      "description": "Enterprise account client",
      "social_links": ["https://linkedin.com/in/johndoe"]
    }
  }
]
```

### 4. Semantic Document Search (`"address proof"` -> `"utility bill"`)

```bash
curl "http://localhost:8000/search?q=address%20proof"
```

Response (`200 OK`):
```json
[
  {
    "type": "document",
    "score": 0.2642,
    "document": {
      "id": "4e1c2b3a-7f8d-4a5b-8c9d-1e2f3a4b5c6d",
      "client_id": "b6d9f1a4-3c8e-4c9b-9b70-8a6b5f0c1d2e",
      "title": "Monthly Utility Bill",
      "content": "This electricity and gas utility bill is issued by Thames Power Ltd for 123 Main Street, London, confirming residential service for John Doe for October 2025 with a total amount due of 142.50 GBP.",
      "created_at": "2026-12-22T15:38:00+00:00"
    }
  }
]
```

### 5. Summarize a Document

```bash
curl "http://localhost:8000/documents/4e1c2b3a-7f8d-4a5b-8c9d-1e2f3a4b5c6d/summary"
```

Response (`200 OK`):
```json
{
  "document_id": "4e1c2b3a-7f8d-4a5b-8c9d-1e2f3a4b5c6d",
  "summary": "this electricity and gas utility bill is issued by Thames Power Ltd for 123 Main Street, London. it confirms residential service for John Doe for October 2025."
}
```
