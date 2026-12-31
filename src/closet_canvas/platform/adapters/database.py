"""The Postgres connection, the table registry and schema migrations."""

from alembic import command
from alembic.config import Config
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import Engine, MetaData, create_engine

# Named constraints let a later migration alter or drop them.
metadata = MetaData(
    naming_convention={
        "ix": "ix_%(column_0_label)s",
        "uq": "uq_%(table_name)s_%(column_0_name)s",
        "ck": "ck_%(table_name)s_%(constraint_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
        "pk": "pk_%(table_name)s",
    }
)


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
    config.set_main_option("script_location", "closet_canvas:migrations")
    return config


def migrate(engine: Engine) -> None:
    """Bring the schema to the newest migration, in one transaction."""
    config = alembic_config()
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
