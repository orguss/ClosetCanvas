"""What each side's database role can and cannot do."""

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import ProgrammingError

from closet_shared.db.connection import migrate_connection
from closet_shared.db.roles import set_password


@pytest.mark.parametrize(
    ("role", "statement"),
    [
        ("closet_site", "UPDATE products SET active = false"),
        ("closet_site", "DELETE FROM products"),
        ("closet_site", "DROP TABLE sessions"),
        ("closet_pipeline", "SELECT * FROM sessions"),
        ("closet_pipeline", "SELECT * FROM slates"),
        ("closet_pipeline", "SELECT * FROM slate_items"),
        ("closet_pipeline", "DELETE FROM products"),
    ],
)
def test_role_is_refused(database_as, role, statement) -> None:
    with (
        database_as(role).connect() as connection,
        pytest.raises(ProgrammingError, match="permission denied|must be owner"),
    ):
        connection.execute(text(statement))


def test_migrate_gives_a_restored_backup_its_missing_role(database) -> None:
    # A backup has the tables without the roles. Roles are shared by every database on the
    # server, so the change is rolled back.
    with database.connect() as connection, connection.begin() as transaction:
        connection.execute(
            text("ALTER ROLE closet_site RENAME TO closet_test_old_site")
        )
        migrate_connection(connection)
        can_read_sessions = connection.scalar(
            text("SELECT has_table_privilege('closet_site', 'sessions', 'SELECT')")
        )
        transaction.rollback()

    assert can_read_sessions is True


def test_owner_who_cannot_create_roles_can_migrate(database) -> None:
    with database.connect() as connection, connection.begin() as transaction:
        connection.execute(text("CREATE ROLE closet_test_owner"))
        for table in inspect(connection).get_table_names():
            connection.execute(text(f"ALTER TABLE {table} OWNER TO closet_test_owner"))
        connection.execute(text("SET LOCAL ROLE closet_test_owner"))
        migrate_connection(connection)
        transaction.rollback()


def test_password_with_quotes_and_percent_signs_enables_login(database) -> None:
    with database.connect() as connection, connection.begin() as transaction:
        connection.execute(text("CREATE ROLE closet_test_login NOLOGIN"))
        set_password(connection, "closet_test_login", 'it\'s 100% "quoted" \\ ok')
        can_log_in = connection.scalar(
            text("SELECT rolcanlogin FROM pg_roles WHERE rolname = 'closet_test_login'")
        )
        transaction.rollback()

    assert can_log_in is True
