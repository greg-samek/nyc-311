from pgvector.sqlalchemy import Vector  # type: ignore[import]
from sqlalchemy import Column, Integer, Text, DateTime
from sqlalchemy.dialects.postgresql import JSONB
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
    embedding: Column = Column(Vector(EMBEDDING_DIM))
    embedded_at = Column(DateTime(timezone=True))
    scraped_at = Column(DateTime(timezone=True), server_default=func.now())