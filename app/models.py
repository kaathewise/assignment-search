from datetime import datetime
from typing import Literal

from pydantic import BaseModel, EmailStr, Field


class ClientCreate(BaseModel):
    first_name: str = Field(min_length=1)
    last_name: str = Field(min_length=1)
    email: EmailStr
    description: str | None = None
    social_links: list[str] = Field(default_factory=list)


class Client(ClientCreate):
    id: str


class DocumentCreate(BaseModel):
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)


class Document(DocumentCreate):
    id: str
    client_id: str
    created_at: datetime


class DocumentSummary(BaseModel):
    document_id: str
    summary: str


class ClientSearchResult(BaseModel):
    type: Literal["client"] = "client"
    score: float
    client: Client


class DocumentSearchResult(BaseModel):
    type: Literal["document"] = "document"
    score: float
    document: Document


SearchResult = ClientSearchResult | DocumentSearchResult
