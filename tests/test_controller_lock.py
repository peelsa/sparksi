# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the controller singleton lock in serve()."""

from __future__ import annotations

import json
import logging
import os

import pytest

from sparksi import serve as serve_mod
from sparksi.never import Refused


@pytest.fixture(autouse=True)
def _restore_state():
    saved = dict(serve_mod.STATE.__dict__)
    try:
        yield
    finally:
        serve_mod.STATE.__dict__.clear()
        serve_mod.STATE.__dict__.update(saved)


def _stub_serve_env(monkeypatch, tmp_path, *, on_controller: bool = True):
    state = tmp_path / "state"
    state.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(state))
    monkeypatch.setattr(serve_mod, "reload_config", lambda: None)
    monkeypatch.setattr(serve_mod.HOSTS, "refresh", lambda: [])
    monkeypatch.setattr(serve_mod, "model_inventory_path", lambda: None)
    monkeypatch.setattr(serve_mod, "deprecation_notes", lambda: [])
    monkeypatch.setattr(serve_mod.protect, "log_auto", lambda log: None)
    monkeypatch.setattr(serve_mod, "load_catalog", lambda: {"host": {}, "controller": {}})
    monkeypatch.setattr(serve_mod, "assert_serve_port", lambda port, extra: None)
    monkeypatch.setattr(serve_mod, "listen_targets", lambda hosts, catalog: ["127.0.0.1"])
    monkeypatch.setattr(serve_mod, "assert_bind_allowed", lambda bind, deny: None)
    monkeypatch.setattr(serve_mod, "on_controller", lambda: on_controller)
    return state


def test_controller_lock_writes_metadata_and_refuses_second_serve(monkeypatch, tmp_path) -> None:
    state = _stub_serve_env(monkeypatch, tmp_path, on_controller=True)
    calls: list[str] = []
    monkeypatch.setattr(serve_mod, "restore_job", lambda *args, **kwargs: calls.append("restore_job"))
    monkeypatch.setattr(serve_mod, "bind_listeners", lambda *args, **kwargs: (calls.append("bind_listeners"), ([], []))[1])

    fd = serve_mod._acquire_controller_lock(7500, ["alpha", "beta"])
    try:
        lock_file = state / "controller.lock"
        meta = json.loads(lock_file.read_text(encoding="utf-8"))
        assert meta["pid"] == os.getpid()
        assert meta["port"] == 7500
        assert meta["node_ids"] == ["alpha", "beta"]
        assert meta["host"]
        assert meta["started_at"]

        with pytest.raises(Refused) as excinfo:
            serve_mod.serve(port=7501, hosts=["127.0.0.1"], announce=False, readonly=False)

        msg = str(excinfo.value)
        assert f"pid={os.getpid()}" in msg
        assert "port=7500" in msg
        assert calls == []
    finally:
        serve_mod._release_controller_lock(fd)

    # Once released, a new acquisition succeeds.
    fd2 = serve_mod._acquire_controller_lock(7502, ["alpha"])
    serve_mod._release_controller_lock(fd2)


def test_serve_warns_when_writable_off_controller(monkeypatch, tmp_path, caplog) -> None:
    _stub_serve_env(monkeypatch, tmp_path, on_controller=False)
    monkeypatch.setattr(serve_mod, "restore_job", lambda *args, **kwargs: None)
    monkeypatch.setattr(serve_mod, "bind_listeners", lambda *args, **kwargs: ([], []))

    with caplog.at_level(logging.WARNING):
        with pytest.raises(Refused, match="no bind address succeeded"):
            serve_mod.serve(port=7500, hosts=["127.0.0.1"], announce=False, readonly=False)

    assert any("split-brain" in rec.getMessage() for rec in caplog.records)


def test_serve_readonly_skips_controller_lock_and_warning(monkeypatch, tmp_path, caplog) -> None:
    state = _stub_serve_env(monkeypatch, tmp_path, on_controller=False)
    monkeypatch.setattr(serve_mod, "bind_listeners", lambda *args, **kwargs: ([], []))

    fd = serve_mod._acquire_controller_lock(7500, ["alpha"])
    try:
        with caplog.at_level(logging.WARNING):
            with pytest.raises(Refused, match="no bind address succeeded"):
                serve_mod.serve(port=7501, hosts=["127.0.0.1"], announce=False, readonly=True)
    finally:
        serve_mod._release_controller_lock(fd)

    assert (state / "controller.lock").exists()
    assert not any("split-brain" in rec.getMessage() for rec in caplog.records)
