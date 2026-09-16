import os

# Must run before any test module imports app.config (which builds Settings() at
# import time): disable .env loading entirely - a developer's real .env can carry
# their own HF_TOKEN or a non-default SIZE_PARSER_MODEL, and pydantic-settings would
# otherwise load it into the test process even when HF_TOKEN itself is overridden
# below - and supply the values app.config requires so a fresh clone with no .env
# and no HF_TOKEN set can still run the test suite.
os.environ["APP_ENV_FILE"] = ""
os.environ.setdefault("HF_TOKEN", "unit-test-placeholder")
