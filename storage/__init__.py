"""PostgreSQL storage pipeline for extracted invoice items."""

from .pipeline import extract_and_store

__all__ = ["extract_and_store"]
