"""Connection and schema management for the item storage database."""

from contextlib import contextmanager
import logging
from pathlib import Path

from .config import PostgresConfig, load_config

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
logger = logging.getLogger(__name__)


@contextmanager
def log_database_errors(operation: str):
    try:
        yield
    except Exception as exc:
        # PostgreSQL error details can contain values from the failing row.
        logger.error(
            "PostgreSQL operation failed: operation=%s error_type=%s sqlstate=%s",
            operation, type(exc).__name__, getattr(exc, "sqlstate", None) or "unavailable",
        )
        raise


def connect(config: PostgresConfig | None = None, *, create_if_missing: bool = True):
    """Open a PostgreSQL connection, optionally provisioning the database."""
    with log_database_errors("connect"):
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(
                "PostgreSQL support requires psycopg. Install storage/requirements.txt."
            ) from exc
        settings = config or load_config()
        logger.info(
            "PostgreSQL connection starting: host=%s port=%s database=%s user=%s sslmode=%s",
            settings.host, settings.port, settings.database, settings.user, settings.sslmode,
        )
        if create_if_missing:
            ensure_database(settings)
        connection = psycopg.connect(**settings.connection_kwargs())
    logger.info(
        "PostgreSQL connection established: host=%s port=%s database=%s",
        settings.host, settings.port, settings.database,
    )
    return connection


def ensure_database(config: PostgresConfig | None = None) -> None:
    """Create the configured database when it does not exist."""
    try:
        import psycopg
        from psycopg import sql
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL support requires psycopg. Install storage/requirements.txt."
        ) from exc

    settings = config or load_config()
    try:
        with psycopg.connect(**settings.connection_kwargs()):
            logger.info("PostgreSQL database already exists: database=%s", settings.database)
            return
    except psycopg.errors.InvalidCatalogName:
        logger.warning(
            "PostgreSQL database does not exist: database=%s; checking administrative database=%s",
            settings.database, settings.admin_database,
        )

    admin_kwargs = settings.connection_kwargs()
    admin_kwargs["dbname"] = settings.admin_database
    with psycopg.connect(**admin_kwargs) as admin:
        admin.autocommit = True
        exists = admin.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (settings.database,)
        ).fetchone()
        if exists:
            logger.info("PostgreSQL database was created by another worker: database=%s", settings.database)
            return
        try:
            logger.info("Creating PostgreSQL database: database=%s", settings.database)
            admin.execute(sql.SQL("CREATE DATABASE {} ").format(sql.Identifier(settings.database)))
            logger.info("PostgreSQL database created: database=%s", settings.database)
        except psycopg.errors.DuplicateDatabase:
            return


def initialize_schema(connection) -> None:
    """Create storage tables and indexes if they do not already exist."""
    logger.info("Initializing PostgreSQL item-storage schema")
    with log_database_errors("initialize schema"):
        statements = [statement.strip() for statement in
                      SCHEMA_PATH.read_text(encoding="utf-8").split(";") if statement.strip()]
        for statement in statements:
            connection.execute(statement)
        connection.commit()
    logger.info("PostgreSQL item-storage schema initialized")
