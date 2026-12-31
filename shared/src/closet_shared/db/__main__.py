"""Create or update the tables and the roles. Run: python -m closet_shared.db

CC_DATABASE_URL names the owner of the database. CC_SITE_DB_PASSWORD and
CC_PIPELINE_DB_PASSWORD, when set, become the passwords of closet_site and closet_pipeline.
"""

from closet_shared.db import DatabaseSettings, connect, migrate
from closet_shared.db.roles import (
    PIPELINE_ROLE,
    SITE_ROLE,
    RolePasswords,
    set_password,
)

engine = connect(DatabaseSettings().database_url)
migrate(engine)
passwords = RolePasswords()
with engine.begin() as connection:
    if passwords.site_db_password:
        set_password(connection, SITE_ROLE, passwords.site_db_password)
    if passwords.pipeline_db_password:
        set_password(connection, PIPELINE_ROLE, passwords.pipeline_db_password)
