"""Pydantic schemas for the NYC 311 API.

Shapes match what the frontend renders: the client stays dumb and only
displays what the server returns.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class CategoryOut(BaseModel):
    category: str
    subcategories: list[str] = Field(default_factory=list)
    article_count: int = 0


class ArticleChild(BaseModel):
    ka_number: str
    title: str | None = None


class ArticleOut(BaseModel):
    ka_number: str | None = None
    title: str | None = None
    category: str | None = None
    subcategories: list[str] = Field(default_factory=list)
    agency: str
    help_text: str | None = None
    parent_ka: str | None = None
    parent_title: str | None = None
    children: list[ArticleChild] = Field(default_factory=list)
    url: str | None = None


class SearchHitOut(BaseModel):
    ka_number: str | None = None
    title: str | None = None
    category: str | None = None
    subcategories: list[str] = Field(default_factory=list)
    agency: str
    distance: float
    rank: int


class ClassificationEntry(BaseModel):
    category: str
    subcategory: str | None = None


class SearchResponse(BaseModel):
    query: str
    strategy: str
    hits: list[SearchHitOut]
    classification: list[ClassificationEntry] = Field(default_factory=list)


class TicketIn(BaseModel):
    ka_number: str | None = None
    query: str | None = None
    category: str | None = None
    borough: str | None = None


class TicketOut(BaseModel):
    ticket_number: str
    ka_number: str | None = None
    query: str | None = None
    category: str | None = None
    borough: str | None = None
    agency: str | None = None
    status: str
    created_at: datetime
    updated_at: datetime


class ErrorResponse(BaseModel):
    detail: str
    what_to_do: str | None = None