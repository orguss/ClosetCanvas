"""The Postgres connection and schema migrations."""

from alembic import command
from alembic.config import Config
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import Connection, Engine, create_engine

from closet_shared.db.roles import grant_roles


class DatabaseSettings(BaseSettings):
    """``CC_DATABASE_URL``, for example ``postgresql://user:password@host/name``."""

    model_config = SettingsConfigDict(extra="ignore")

    # An alias, so that a validation error names the variable to set.
    database_url: str = Field(min_length=1, validation_alias="CC_DATABASE_URL")


def connect(url: str) -> Engine:
    # A pooled connection dies when Postgres restarts; pre-ping replaces it on checkout.
    # Statement values include session IDs, which must not reach a logged error.
    return create_engine(url, pool_pre_ping=True, hide_parameters=True)


def alembic_config() -> Config:
    config = Config()
    config.set_main_option("script_location", "closet_shared.db:migrations")
    return config


def migrate(engine: Engine) -> None:
    """Bring the schema to the newest migration and grant the roles, in one transaction."""
    with engine.begin() as connection:
        migrate_connection(connection)


def migrate_connection(connection: Connection) -> None:
    config = alembic_config()
    config.attributes["connection"] = connection
    command.upgrade(config, "head")
    grant_roles(connection)
