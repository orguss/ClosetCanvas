from app.main import app  # ASGI entrypoint: `fastapi run main.py` / `uvicorn main:app`

__all__ = ["app"]

if __name__ == "__main__":
    from app.cli import cli

    cli()
