"""Connection and schema management for the item storage database."""

from pathlib import Path

from .config import PostgresConfig, load_config

SCHEMA_PATH = Path(__file__).with_name("schema.sql")


def connect(config: PostgresConfig | None = None):
    """Open a PostgreSQL connection. psycopg is imported only when used."""
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL support requires psycopg. Install storage/requirements.txt."
        ) from exc
    settings = config or load_config()
    return psycopg.connect(**settings.connection_kwargs())


def initialize_schema(connection) -> None:
    """Create storage tables and indexes if they do not already exist."""
    statements = [statement.strip() for statement in
                  SCHEMA_PATH.read_text(encoding="utf-8").split(";") if statement.strip()]
    for statement in statements:
        connection.execute(statement)
    connection.commit()
