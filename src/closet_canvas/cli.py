"""The Closet Canvas command line. Run: python -m closet_canvas --help"""

import typer

from closet_canvas.sizing import size_extraction

app = typer.Typer(add_completion=False, help="Closet Canvas commands.")
app.command(name="size-extraction")(size_extraction)


# A callback keeps this a command group while it has a single command; without it
# Typer runs that command as the whole program and rejects its name.
@app.callback()
def _group() -> None:
    pass


def main() -> None:
    app()
