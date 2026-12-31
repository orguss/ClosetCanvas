"""The database roles the site and the pipeline log in as."""

from psycopg import sql
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import Connection, text

SITE_ROLE = "closet_site"
PIPELINE_ROLE = "closet_pipeline"

GRANTS = {
    SITE_ROLE: {
        "products": "SELECT",
        "sessions, slates, slate_items": "SELECT, INSERT, UPDATE, DELETE",
    },
    PIPELINE_ROLE: {"products": "SELECT, INSERT, UPDATE"},
}


class RolePasswords(BaseSettings):
    """A role without a password here keeps the login it has, which at first is none."""

    model_config = SettingsConfigDict(env_prefix="CC_", extra="ignore")

    site_db_password: str = ""
    pipeline_db_password: str = ""


def grant_roles(connection: Connection) -> None:
    """Create the roles the server lacks and give each its privileges.

    This is not a migration, because a restored backup counts as migrated but has no roles:
    they belong to the server, and the restore skips grants to a role that is missing.
    """
    existing = connection.scalars(text("SELECT rolname FROM pg_roles")).all()
    for role, privileges in GRANTS.items():
        # Creating a role takes CREATEROLE even when the role exists.
        if role not in existing:
            connection.execute(text(f"CREATE ROLE {role} NOLOGIN"))
        for tables, allowed in privileges.items():
            connection.execute(text(f"GRANT {allowed} ON {tables} TO {role}"))


def set_password(connection: Connection, role: str, password: str) -> None:
    """Let a role log in with this password, replacing any earlier one."""
    driver = connection.connection.driver_connection
    # Postgres logs a statement that fails, so it is sent the hash and not the password.
    hashed = driver.pgconn.encrypt_password(password.encode(), role.encode())
    # ALTER ROLE takes no bound parameters, so psycopg quotes the values.
    driver.execute(
        sql.SQL("ALTER ROLE {} LOGIN PASSWORD {}").format(
            sql.Identifier(role), sql.Literal(hashed.decode())
        )
    )
