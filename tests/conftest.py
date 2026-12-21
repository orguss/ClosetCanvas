import os

# closet_canvas.sizing.application.settings builds Settings() at import, so these are set before any test imports it:
# tests never read a developer's .env or a shell-exported HF_TOKEN.
os.environ["APP_ENV_FILE"] = ""
os.environ["HF_TOKEN"] = "unit-test-placeholder"
