"""What a running server writes to its logs."""

import logging
import threading
import time

import httpx
import uvicorn

from closet_canvas.platform.adapters.structured_logging import LOGGER_NAME
from closet_canvas.web import create_app


class _Messages(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record) + str(vars(record)))


def test_no_server_log_line_holds_a_session_id(
    settings, stocked, postgres_url, monkeypatch
) -> None:
    monkeypatch.setenv("CC_DATABASE_URL", postgres_url)
    server = uvicorn.Server(uvicorn.Config(create_app(settings), port=0))
    messages = _Messages()
    # uvicorn configures its own loggers above, so the handler goes on afterwards.
    loggers = [
        logging.getLogger(name)
        for name in ("uvicorn.access", "uvicorn.error", LOGGER_NAME)
    ]
    for logger in loggers:
        logger.addHandler(messages)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        port = server.servers[0].sockets[0].getsockname()[1]
        sessions = f"http://127.0.0.1:{port}/api/v1/sessions"
        session_id = httpx.post(sessions).json()["session_id"]
        assert httpx.get(f"{sessions}/{session_id}").status_code == 200
    finally:
        server.should_exit = True
        thread.join(timeout=30)
        for logger in loggers:
            logger.removeHandler(messages)

    assert any("/api/v1/sessions/{session_id}" in line for line in messages.lines)
    assert not any(session_id in line for line in messages.lines)
