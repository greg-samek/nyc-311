from pgvector.sqlalchemy import Vector  # type: ignore[import]
from sqlalchemy import Column, Integer, Text, DateTime, Enum, String
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import declarative_base
from sqlalchemy.sql import func


EMBEDDING_DIM = 3072

Base = declarative_base()


class Article(Base):
    __tablename__ = "articles"

    pk = Column(Integer, primary_key=True)
    url = Column(Text, unique=True, nullable=False)
    ka_number = Column(Text, index=True)
    title = Column(Text)
    category = Column(Text)
    subcategories = Column(JSONB)
    help_text = Column(Text)
    parent_ka = Column(Text, index=True)
    embedding: Column = Column(Vector(EMBEDDING_DIM))
    search_vector = Column(TSVECTOR)
    embedded_at = Column(DateTime(timezone=True))
    scraped_at = Column(DateTime(timezone=True), server_default=func.now())


TICKET_STATUSES = ("filed", "in_progress", "resolved")
TICKET_STATUS_ENUM = Enum(*TICKET_STATUSES, name="ticket_status")


class Ticket(Base):
    __tablename__ = "tickets"

    pk = Column(Integer, primary_key=True)
    ticket_number = Column(String(16), unique=True, nullable=False, index=True)
    ka_number = Column(Text, index=True)
    query = Column(Text)
    category = Column(Text)
    borough = Column(Text)
    agency = Column(Text)
    status = Column(TICKET_STATUS_ENUM, nullable=False, default="filed", server_default="filed")
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now())