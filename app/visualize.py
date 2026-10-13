"""CLI for rendering stored product embeddings as an image graph."""

from typing import Annotated

import typer

from app.services.embedding_graph import create_embedding_graph

app = typer.Typer(add_completion=False)


@app.command()
def main(
    input_path: Annotated[
        str,
        typer.Option("--input", help="JSONL file produced by the embedding pipeline."),
    ] = "results/processed_sizes.jsonl",
    output_path: Annotated[
        str,
        typer.Option("--output", help="PNG path to create."),
    ] = "results/embedding-map.png",
    max_labels: Annotated[
        int,
        typer.Option(help="Maximum number of product labels to draw."),
    ] = 100,
):
    """Render a readable 2D PCA graph from product embeddings."""
    output = create_embedding_graph(
        input_path,
        output_path,
        max_labels=max_labels,
    )
    typer.echo(f"Embedding graph written to {output}")


if __name__ == "__main__":
    app()
