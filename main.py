from app.main import (
    app,  # noqa: F401  (ASGI entrypoint: `fastapi run main.py` / `uvicorn main:app`)
)

if __name__ == "__main__":
    from app.cli import cli

    cli()
