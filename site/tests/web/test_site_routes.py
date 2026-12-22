"""The live app serves its own routes and nothing from the pipeline or the lab."""

from closet_site.web import create_app


def test_api_routes_are_sessions_catalog_and_config(settings) -> None:
    paths = create_app(settings).openapi()["paths"]

    groups = {path.removeprefix("/api/v1").split("/")[1] for path in paths}
    assert groups == {"sessions", "catalog", "config", "health"}
