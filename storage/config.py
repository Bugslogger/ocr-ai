"""PostgreSQL configuration loaded exclusively from ``storage/.env``."""

from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

ENV_PATH = Path(__file__).with_name(".env")
REQUIRED_KEYS = ("POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_DB", "POSTGRES_USER", "POSTGRES_PASSWORD")


def _values() -> dict[str, str]:
    if not ENV_PATH.is_file():
        raise RuntimeError(f"PostgreSQL configuration file not found: {ENV_PATH}")
    values = dotenv_values(ENV_PATH)
    missing = [key for key in REQUIRED_KEYS if not values.get(key)]
    if missing:
        raise RuntimeError(f"Missing PostgreSQL settings in {ENV_PATH}: {', '.join(missing)}")
    return {key: str(value) for key, value in values.items() if value is not None}


@dataclass(frozen=True)
class PostgresConfig:
    host: str
    port: int
    database: str
    user: str
    password: str
    sslmode: str
    admin_database: str

    def connection_kwargs(self) -> dict[str, object]:
        return {
            "host": self.host,
            "port": self.port,
            "dbname": self.database,
            "user": self.user,
            "password": self.password,
            "sslmode": self.sslmode,
        }


def load_config() -> PostgresConfig:
    """Read all connection settings from ``storage/.env`` only."""
    values = _values()
    try:
        port = int(values["POSTGRES_PORT"])
    except ValueError as exc:
        raise RuntimeError("POSTGRES_PORT in storage/.env must be an integer") from exc
    return PostgresConfig(
        host=values["POSTGRES_HOST"],
        port=port,
        database=values["POSTGRES_DB"],
        user=values["POSTGRES_USER"],
        password=values["POSTGRES_PASSWORD"],
        sslmode=values.get("POSTGRES_SSLMODE", "disable"),
        admin_database=values.get("POSTGRES_ADMIN_DB", "postgres"),
    )
