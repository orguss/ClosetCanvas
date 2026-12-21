from app.main import app  # ASGI entrypoint: `fastapi run main.py` / `uvicorn main:app`

__all__ = ["app"]

if __name__ == "__main__":
    from closet_canvas.sizing import cli

    cli()
