# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import PropertyMock, patch

import sparksi.remote as remote
import sparksi.serve as serve


def test_mux_dir_enforces_bsd_sun_path_byte_limit(tmp_path: Path) -> None:
    import sparksi.lock as lock

    short_base = Path("/tmp/sp1")
    long_base = tmp_path / ("x" * 50)

    with patch.object(type(remote.CFG), "controller", new_callable=PropertyMock, return_value={"ssh_reuse": True}):
        with patch.object(lock, "state_dir", return_value=long_base):
            assert remote._mux_dir() is None

        if len(os.fsencode(short_base / "ssh")) <= 43:
            try:
                with patch.object(lock, "state_dir", return_value=short_base):
                    assert remote._mux_dir() == short_base / "ssh"
            finally:
                if (short_base / "ssh").exists():
                    (short_base / "ssh").rmdir()
                if short_base.exists():
                    short_base.rmdir()


def test_on_controller_strips_macos_local_suffix(monkeypatch) -> None:
    monkeypatch.delenv("SPARKSI_CONTROLLER_MODE", raising=False)

    with patch.object(type(serve.CFG), "controller_name", new_callable=PropertyMock, return_value="ctrl-host"):
        with patch.object(serve.socket, "gethostname", return_value="ctrl-host"):
            assert serve.on_controller() is True

        with patch.object(serve.socket, "gethostname", return_value="ctrl-host.local"):
            assert serve.on_controller() is True

        with patch.object(serve.socket, "gethostname", return_value="ctrl-host.LOCAL"):
            assert serve.on_controller() is True

        with patch.object(serve.socket, "gethostname", return_value="other-host.local"):
            assert serve.on_controller() is False
