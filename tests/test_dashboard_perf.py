# SPDX-License-Identifier: Apache-2.0

"""Dashboard responses are compact and gzipped, and the page skips unchanged redraws."""

from __future__ import annotations

import gzip
import http.client
import json
import threading

import pytest

import sparksi.serve as serve_mod
from sparksi.hosts import Allowlist
from sparksi.lock import Lock
from sparksi.serve import INDEX_HTML, STATE, DualServer, Handler, accepts_gzip


@pytest.fixture()
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARKSI_LOCK", str(tmp_path / "lock"))
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(serve_mod, "HOSTS", Allowlist(lambda: [], ttl=300))
    monkeypatch.setattr(serve_mod.HOSTS, "names", lambda: {"localhost", "127.0.0.1"})
    STATE.lock = Lock(tmp_path / "lock")
    STATE.lock.acquire("test")
    httpd = DualServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield httpd.server_address[1]
    finally:
        httpd.shutdown()


def _get(port, path, headers=None, method="GET"):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request(method, path, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
    finally:
        conn.close()


GZIP = {"Accept-Encoding": "gzip, deflate, br"}


def test_api_json_is_compact(server) -> None:
    for path in ("/api/config", "/api/activity", "/api/runs"):
        status, headers, body = _get(server, path)
        assert status == 200, path
        assert b"\n" not in body and b'": ' not in body, path
        json.loads(body)
        assert int(headers["content-length"]) == len(body)


def test_page_route_answers(server) -> None:
    status, headers, body = _get(server, "/overview")
    assert status == 200
    assert int(headers["content-length"]) == len(body)


def test_gzip_when_the_client_accepts_it(server) -> None:
    _, plain_headers, plain = _get(server, "/overview")
    status, headers, body = _get(server, "/overview", GZIP)
    assert status == 200
    assert headers["content-encoding"] == "gzip"
    assert headers["vary"] == "Accept-Encoding"
    assert int(headers["content-length"]) == len(body)
    assert gzip.decompress(body) == plain
    assert len(body) < len(plain)
    assert "content-encoding" not in plain_headers
    assert plain_headers["vary"] == "Accept-Encoding"


def test_pages_and_manifest_are_gzipped(server) -> None:
    for path in ("/", "/overview", "/manifest.webmanifest"):
        _, _, plain = _get(server, path)
        status, headers, body = _get(server, path, GZIP)
        assert status == 200, path
        if len(plain) >= 512:
            assert headers.get("content-encoding") == "gzip", path
            assert gzip.decompress(body) == plain, path


def test_gzip_refused_with_q_zero(server) -> None:
    _, _, body = _get(server, "/overview", {"Accept-Encoding": "gzip;q=0"})
    assert not body.startswith(b"\x1f\x8b")
    assert accepts_gzip("br, gzip;q=0") is False
    assert accepts_gzip("gzip;q=0, *") is False
    assert accepts_gzip("*") is True
    assert accepts_gzip("deflate, GZIP") is True
    assert accepts_gzip(None) is False


def test_head_matches_get_headers_and_has_no_body(server) -> None:
    for path in ("/", "/overview", "/icon-192.png", "/manifest.webmanifest"):
        for extra in ({}, GZIP):
            _, get_headers, get_body = _get(server, path, extra)
            status, head_headers, head_body = _get(server, path, extra, method="HEAD")
            assert status == 200, path
            assert head_body == b"", path
            for key in ("content-type", "content-length", "content-encoding", "vary"):
                assert head_headers.get(key) == get_headers.get(key), (path, extra, key)
            assert int(get_headers["content-length"]) == len(get_body)


def test_images_and_fonts_are_not_gzipped(server) -> None:
    for path, magic in (("/icon-192.png", b"\x89PNG"), ("/fonts/inter-latin-400.woff2", b"wOF2")):
        status, headers, body = _get(server, path, GZIP)
        assert status == 200, path
        assert "content-encoding" not in headers, path
        assert "vary" not in headers, path
        assert body.startswith(magic), path


def test_small_bodies_are_not_gzipped(server) -> None:
    status, headers, body = _get(server, "/no-such-asset.png", GZIP)
    if status == 200 and len(body) < 512:
        assert "content-encoding" not in headers
    _, headers, body = _get(server, "/api/activity", GZIP)
    plain = gzip.decompress(body) if headers.get("content-encoding") == "gzip" else body
    assert (headers.get("content-encoding") == "gzip") == (len(plain) >= 512 and len(body) < len(plain))


def _html() -> str:
    return INDEX_HTML.read_text(encoding="utf-8")


def test_startup_history_waits_for_config() -> None:
    html = _html()
    boot = html.split("  applyPage();\n  paintFleetChart();", 1)[1].split("loadConfig().then(function () {", 1)[0]
    assert "tickHistory();" not in boot
    assert "}).catch(function () { tickHistory(); });" in html


def test_hidden_json_panel_is_not_rewritten() -> None:
    html = _html()
    assert 'setText("json-out", JSON.stringify(publicJson(), null, 2));' not in html
    fn = html.split("function paintJsonOut() {", 1)[1].split("\n  }", 1)[0]
    assert "details.open" in fn and "text === jsonOutText" in fn
    assert 'details.addEventListener("toggle"' in html


def test_unchanged_tables_and_chart_are_not_rebuilt() -> None:
    html = _html()
    for fn, sig in (
        ("function renderLibrary() {", "librarySig"),
        ("function paintArchiveList() {", "archiveListSig"),
        ("function paintTokenPage() {", "tokenPageSig"),
        ("function paintFleetChart(force) {", "chartPaintSig"),
    ):
        body = html.split(fn, 1)[1].split("clear(", 1)[0] if sig != "chartPaintSig" else html.split(fn, 1)[1].split("paintFleetChartNow(ui);", 1)[0]
        assert sig in body, fn
        assert "return;" in body, fn


def test_resize_repaints_are_never_skipped() -> None:
    html = _html()
    assert "paintFleetChart(true);" in html
    assert 'if (force !== true && sig === chartPaintSig' in html
