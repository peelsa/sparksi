# SPDX-License-Identifier: Apache-2.0

"""A home-screen shortcut gets the Sparksi icon, name and manifest on every page."""

import json
import struct
import threading
from urllib.request import Request, urlopen

from sparksi.serve import _PAGES, STATIC_DIR, DualServer, Handler, page_html

HEAD_TAGS = (
    '<link rel="apple-touch-icon" href="/apple-touch-icon.png" sizes="180x180"/>',
    '<link rel="manifest" href="/manifest.webmanifest"/>',
    '<meta name="apple-mobile-web-app-title" content="Sparksi"/>',
    '<meta name="apple-mobile-web-app-capable" content="yes"/>',
    '<meta name="theme-color" content="#133B01"/>',
)

ICONS = {
    "apple-touch-icon.png": (180, 180),
    "apple-touch-icon-precomposed.png": (180, 180),
    "icon-192.png": (192, 192),
    "icon-512.png": (512, 512),
    "icon-512-maskable.png": (512, 512),
    "favicon-32.png": (32, 32),
}


def _png_header(data: bytes) -> tuple[int, int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width, height, _depth, color = struct.unpack(">IIBB", data[16:26])
    return width, height, color


def test_every_page_names_the_home_screen_icon() -> None:
    for path in sorted(_PAGES):
        head = page_html(path).split("</head>", 1)[0]
        for tag in HEAD_TAGS:
            assert tag in head, (path, tag)


def test_icons_are_opaque_pngs_of_the_right_size() -> None:
    for name, size in ICONS.items():
        width, height, color = _png_header((STATIC_DIR / name).read_bytes())
        assert (width, height) == size, name
        # Color type 2 is RGB with no alpha channel, so iOS never paints a
        # transparent corner black.
        assert color == 2, name


def test_manifest_names_sparksi_and_lists_served_icons() -> None:
    manifest = json.loads((STATIC_DIR / "manifest.webmanifest").read_text(encoding="utf-8"))
    assert manifest["name"] == "Sparksi"
    assert manifest["short_name"] == "Sparksi"
    assert manifest["display"] == "standalone"
    purposes = {icon["purpose"] for icon in manifest["icons"]}
    assert {"any", "maskable"} <= purposes
    for icon in manifest["icons"]:
        assert icon["src"].startswith("/") and icon["src"][1:] in ICONS


def test_icons_and_manifest_are_served_without_unlock() -> None:
    httpd = DualServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        wanted = [(name, "image/png") for name in ICONS]
        wanted.append(("manifest.webmanifest", "application/manifest+json"))
        for name, ctype in wanted:
            for method in ("GET", "HEAD"):
                req = Request(f"{base}/{name}", method=method)
                with urlopen(req, timeout=5) as resp:
                    assert resp.status == 200, (name, method)
                    assert resp.headers.get("Content-Type") == ctype, (name, method)
                    body = resp.read()
                if method == "GET":
                    assert body == (STATIC_DIR / name).read_bytes()
    finally:
        httpd.shutdown()
