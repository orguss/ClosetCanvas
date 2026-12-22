"""What a running server writes to its logs."""

import logging
import threading
import time
from collections.abc import Iterator

import httpx
import pytest
import uvicorn

from closet_site.recommendation.adapters.postgres import PostgresOpenSession
from closet_site.structured_logging import get_logger
from closet_site.web import create_app


class _Messages(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record) + str(vars(record)))


@pytest.fixture
def running(settings, stocked, postgres_url, monkeypatch) -> Iterator[tuple[str, list]]:
    """A real server: its sessions URL, and every line it logs."""
    monkeypatch.setenv("CC_DATABASE_URL", postgres_url)
    server = uvicorn.Server(uvicorn.Config(create_app(settings), port=0))
    messages = _Messages()
    # uvicorn configures its own loggers above, so the handler goes on afterwards.
    loggers = [
        logging.getLogger("uvicorn.access"),
        logging.getLogger("uvicorn.error"),
        get_logger(),
    ]
    for logger in loggers:
        logger.addHandler(messages)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert server.started, "uvicorn did not start"
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}/api/v1/sessions", messages.lines
    finally:
        server.should_exit = True
        thread.join(timeout=30)
        for logger in loggers:
            logger.removeHandler(messages)


def test_request_log_names_the_route_and_no_session_id(running) -> None:
    url, lines = running
    session_id = httpx.post(url).json()["session_id"]

    assert httpx.get(f"{url}/{session_id}").status_code == 200

    assert any("/api/v1/sessions/{session_id}" in line for line in lines)
    assert not any(session_id in line for line in lines)


def test_database_error_is_logged_without_the_values_postgres_quotes(
    running, monkeypatch
) -> None:
    url, lines = running
    session_id = httpx.post(url).json()["session_id"]
    httpx.post(f"{url}/{session_id}/slates")
    # Hiding the pending slate makes the app store a second one, which the table refuses
    # with an error that quotes the session ID.
    monkeypatch.setattr(PostgresOpenSession, "list_interactions", lambda *_, **__: ())

    response = httpx.post(f"{url}/{session_id}/slates")

    assert response.status_code == 500
    assert session_id not in response.text
    assert any("uq_slates_unranked" in line for line in lines)
    assert not any(session_id in line for line in lines)
