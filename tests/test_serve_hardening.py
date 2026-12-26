# SPDX-License-Identifier: Apache-2.0

"""Unit tests for HTTP request hardening, HEAD 404, _options_post re-read, and shutdown responsiveness."""

from __future__ import annotations

import io
import json
import threading
from email.message import Message
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace

import pytest

from sparksi import options, serve
from sparksi.lock import Lock


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(serve, "STATE", serve._State())
    serve.STATE.lock = Lock(tmp_path / "lock")
    serve.STATE.catalog = {}
    serve.STATE.readonly = False
    httpd = serve.DualServer(("127.0.0.1", 0), serve.Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def _request(port: int, method: str, path: str, headers: dict[str, str] | None = None, body: bytes | None = None):
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        hdrs = {"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}"}
        if headers:
            hdrs.update(headers)
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, data
    finally:
        conn.close()


def _make_handler(headers: dict[str, str], body: bytes = b""):
    h = object.__new__(serve.Handler)
    msg = Message()
    for k, v in headers.items():
        msg[k] = v
    h.headers = msg
    h.rfile = io.BytesIO(body)
    h.command = "POST"
    h.path = "/api/options"
    h.server = SimpleNamespace(server_address=("127.0.0.1", 8080))
    return h


def test_body_json_rejects_non_integer_content_length():
    h = _make_handler({"Content-Length": "abc"})
    with pytest.raises(serve._BadRequest, match="invalid Content-Length"):
        h._body_json()


def test_body_json_rejects_negative_content_length():
    h = _make_handler({"Content-Length": "-5"})
    with pytest.raises(serve._BadRequest, match="invalid Content-Length"):
        h._body_json()


def test_body_json_rejects_oversized_content_length():
    h = _make_handler({"Content-Length": str(serve.MAX_BODY_BYTES + 1)})
    with pytest.raises(serve._BadRequest, match="too large"):
        h._body_json()


def test_body_json_empty_or_missing_content_length():
    assert _make_handler({})._body_json() == {}
    assert _make_handler({"Content-Length": "0"})._body_json() == {}


def test_post_invalid_content_length_returns_400(server):
    status, data = _request(
        server,
        "POST",
        "/api/lock",
        headers={"Content-Type": "application/json", "Content-Length": "not-a-number"},
    )
    assert status == 400
    assert "Content-Length" in json.loads(data)["error"]


def test_post_oversized_content_length_returns_400(server):
    # Send via raw socket/handler check to avoid client hanging waiting to transmit 2 MiB
    h = _make_handler({"Content-Type": "application/json", "Content-Length": str(serve.MAX_BODY_BYTES + 10)})
    status_sent = []
    h._json = lambda code, payload: status_sent.append((code, payload))
    h.do_POST()
    assert status_sent and status_sent[0][0] == 400
    assert "too large" in status_sent[0][1]["error"]


def test_head_unknown_path_returns_404(server):
    status, data = _request(server, "HEAD", "/api/does-not-exist")
    assert status == 404
    assert data == b""


def test_options_post_handles_reread_oserror(tmp_path: Path, monkeypatch):
    cfg_path = tmp_path / "sparksi.toml"
    cfg_path.write_text("[controller]\nport = 8080\n", encoding="utf-8")

    monkeypatch.setattr(serve, "config_path", lambda: cfg_path)
    monkeypatch.setattr(options, "check", lambda key, val, raw, ports, hosts: val)
    monkeypatch.setattr(options, "with_value", lambda raw, key, clean: dict(raw))
    monkeypatch.setattr(options, "save", lambda path, key, clean: {"changed": True, "backup": None})
    monkeypatch.setattr(options, "current", lambda raw, cfg_raw, env: [{"key": "example", "value": True}])

    real_open = open
    calls = {"count": 0}

    def flaky_open(path, mode="r", *args, **kwargs):
        if Path(path) == cfg_path and mode == "rb":
            calls["count"] += 1
            if calls["count"] >= 2:
                raise OSError("disk hiccup")
        return real_open(path, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", flaky_open)

    sent = []
    h = _make_handler({"Content-Type": "application/json"})
    h._json = lambda code, payload: sent.append((code, payload))
    h._options_post({"key": "example", "value": "true"})

    assert len(sent) == 1
    assert sent[0][0] == 200
    assert sent[0][1]["ok"] is True
    assert sent[0][1]["changed"] is True


def test_history_loop_uses_stop_wait(monkeypatch):
    source = Path(serve.__file__).read_text(encoding="utf-8")
    assert "_STOP.wait(1)" in source
    assert "time.sleep(1)" not in source.split("def _history_loop()", 1)[1].split("threading.Thread(", 1)[0]


def test_rebind_tracks_listener_under_lock():
    source = Path(serve.__file__).read_text(encoding="utf-8")
    assert "_LISTENERS_LOCK" in source
    rebind_src = source.split("def _rebind()", 1)[1].split("if pending and not readonly:", 1)[0]
    assert "LISTENERS.append(srv)" in rebind_src
    assert "_LISTENERS_LOCK" in rebind_src
