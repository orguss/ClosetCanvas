"""Create or update the tables in CC_DATABASE_URL. Run: python -m closet_shared.db"""

from closet_shared.db import DatabaseSettings, connect, migrate

migrate(connect(DatabaseSettings().database_url))
