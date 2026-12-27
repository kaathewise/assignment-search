import pytest
from fastapi.testclient import TestClient

from app import ml
from app.main import create_app
from app.models import DocumentCreate


@pytest.fixture()
def client(tmp_path):
    app = create_app(str(tmp_path / "test.db"))
    with TestClient(app) as tc:
        yield tc


def test_create_client(client: TestClient):
    res = client.post(
        "/clients",
        json={
            "first_name": "John",
            "last_name": "Doe",
            "email": "john.doe@assignmentcorp.com",
            "description": "Enterprise account client",
            "social_links": ["https://linkedin.com/in/johndoe"],
        },
    )
    assert res.status_code == 201
    body = res.json()
    assert body["id"]
    assert body["email"] == "john.doe@assignmentcorp.com"
    assert body["social_links"] == ["https://linkedin.com/in/johndoe"]


def test_create_client_invalid_email(client: TestClient):
    res = client.post(
        "/clients",
        json={"first_name": "Bad", "last_name": "Email", "email": "not-an-email"},
    )
    assert res.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {"last_name": "Doe", "email": "john@example.com"},
        {"first_name": "John", "email": "john@example.com"},
        {"first_name": "John", "last_name": "Doe"},
        {"first_name": "   ", "last_name": "Doe", "email": "john@example.com"},
        {"first_name": "John", "last_name": "   ", "email": "john@example.com"},
    ],
)
def test_create_client_validation_errors(client: TestClient, payload: dict):
    assert client.post("/clients", json=payload).status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {"content": "Some content"},
        {"title": "Title"},
        {"title": "   ", "content": "Some content"},
        {"title": "Title", "content": "   "},
    ],
)
def test_create_document_validation_errors(client: TestClient, payload: dict):
    c = client.post(
        "/clients",
        json={"first_name": "Jane", "last_name": "Smith", "email": "jane@example.com"},
    ).json()
    assert client.post(f"/clients/{c['id']}/documents", json=payload).status_code == 422


def test_create_document_missing_client(client: TestClient):
    res = client.post(
        "/clients/nonexistent/documents",
        json={"title": "Test", "content": "Some content"},
    )
    assert res.status_code == 404


def test_create_document(client: TestClient):
    c = client.post(
        "/clients",
        json={"first_name": "Jane", "last_name": "Smith", "email": "jane@example.com"},
    ).json()

    long_content = """
        This electricity and gas utility bill is issued by Thames Power Ltd for
        123 Main Street, London, confirming residential service for Jane Smith
        for the billing period of October 2025 with a total amount due of 142.50 GBP.
    """
    res = client.post(
        f"/clients/{c['id']}/documents",
        json={"title": "Monthly Utility Bill", "content": long_content},
    )
    assert res.status_code == 201
    doc = res.json()
    assert doc["client_id"] == c["id"]
    assert doc["created_at"]
    assert "summary" not in doc


def test_get_document_summary(client: TestClient):
    c = client.post(
        "/clients",
        json={"first_name": "Jane", "last_name": "Smith", "email": "jane@example.com"},
    ).json()

    long_content = """
        This electricity and gas utility bill is issued by Thames Power Ltd for
        123 Main Street, London, confirming residential service for Jane Smith
        for the billing period of October 2025 with a total amount due of 142.50 GBP.
    """
    doc = client.post(
        f"/clients/{c['id']}/documents",
        json={"title": "Monthly Utility Bill", "content": long_content},
    ).json()

    res = client.get(f"/documents/{doc['id']}/summary")
    assert res.status_code == 200
    body = res.json()
    assert body["document_id"] == doc["id"]
    assert body["summary"]
    assert len(body["summary"]) < len(long_content)


def test_get_document_summary_missing_document(client: TestClient):
    res = client.get("/documents/nonexistent/summary")
    assert res.status_code == 404


def test_search_clients_by_email_name_and_description(client: TestClient):
    client.post(
        "/clients",
        json={
            "first_name": "John",
            "last_name": "Doe",
            "email": "john.doe@assignmentcorp.com",
            "description": "UK pension transfer advisor",
        },
    )
    client.post(
        "/clients",
        json={
            "first_name": "Alice",
            "last_name": "Brown",
            "email": "alice@other.org",
            "description": "Estate planning",
        },
    )

    # Case-insensitive email domain match from assignment example
    res = client.get("/search", params={"q": "AssignmentCorp"})
    assert res.status_code == 200
    hits = res.json()
    assert len(hits) == 1
    assert hits[0]["type"] == "client"
    assert hits[0]["client"]["email"] == "john.doe@assignmentcorp.com"

    # Full name match
    res = client.get("/search", params={"q": "john doe"})
    hits = res.json()
    assert len(hits) == 1
    assert hits[0]["score"] == 1.0

    # Description match
    res = client.get("/search", params={"q": "estate"})
    hits = res.json()
    assert len(hits) == 1
    assert hits[0]["client"]["first_name"] == "Alice"


def test_search_documents_semantic_similarity(client: TestClient):
    c = client.post(
        "/clients",
        json={"first_name": "John", "last_name": "Doe", "email": "john.doe@assignmentcorp.com"},
    ).json()

    client.post(
        f"/clients/{c['id']}/documents",
        json={
            "title": "Monthly Utility Bill",
            "content": "Electricity and gas utility bill for 123 Main Street, London, issued to John Doe.",
        },
    )
    client.post(
        f"/clients/{c['id']}/documents",
        json={
            "title": "Portfolio Review",
            "content": "Quarterly equity allocation and bond performance summary for Q3.",
        },
    )

    # Assignment example: "address proof" should match "utility bill"
    res = client.get("/search", params={"q": "address proof"})
    assert res.status_code == 200
    hits = res.json()
    doc_titles = [h["document"]["title"] for h in hits if h["type"] == "document"]
    assert "Monthly Utility Bill" in doc_titles
    assert "Portfolio Review" not in doc_titles


def test_search_combined_clients_and_documents_ranking(client: TestClient):
    c = client.post(
        "/clients",
        json={
            "first_name": "Clara",
            "last_name": "Vance",
            "email": "clara@example.com",
            "description": "Specializes in utility bill verification",
        },
    ).json()

    client.post(
        f"/clients/{c['id']}/documents",
        json={
            "title": "Monthly Utility Bill",
            "content": "Electricity and gas utility bill for 123 Main Street, London.",
        },
    )

    res = client.get("/search", params={"q": "utility bill"})
    assert res.status_code == 200
    hits = res.json()
    types = [h["type"] for h in hits]
    assert types == ["client", "document"]
    assert hits[0]["score"] > hits[1]["score"]


def test_search_documents_limit(client: TestClient):
    c = client.post(
        "/clients",
        json={"first_name": "Bulk", "last_name": "User", "email": "bulk@example.com"},
    ).json()

    db = client.app.state.db
    emb = ml.embed("utility bill address verification")
    for i in range(25):
        db.create_document(
            c["id"],
            DocumentCreate(title=f"Bill {i}", content="Utility bill for residential address"),
            embedding=emb,
        )

    assert len(db.search_documents(emb, limit=5, min_score=0.0)) == 5
    assert len(db.search_documents(emb, limit=20, min_score=0.0)) == 20

    res = client.get("/search", params={"q": "utility bill address verification"})
    assert res.status_code == 200
    doc_hits = [h for h in res.json() if h["type"] == "document"]
    assert len(doc_hits) == 20


def test_search_empty_database(client: TestClient):
    assert client.get("/search", params={"q": "anything"}).json() == []


@pytest.mark.parametrize("params", [{"q": ""}, {"q": "   "}, {}])
def test_search_invalid_query_param(client: TestClient, params: dict):
    assert client.get("/search", params=params).status_code == 422
