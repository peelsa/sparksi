# SPDX-License-Identifier: Apache-2.0

"""Unit tests for agent._pid_alive using os.kill(pid, 0)."""

from __future__ import annotations

import os

from sparksi.agent import _pid_alive


def test_pid_alive_current_pid() -> None:
    assert _pid_alive(os.getpid()) is True


def test_pid_alive_rejects_invalid_and_bool() -> None:
    for bad in (True, False, -5, -1, 0, 1, "123", None):
        assert _pid_alive(bad) is False  # type: ignore[arg-type]


def test_pid_alive_dead_pid(monkeypatch) -> None:
    def raise_lookup(pid: int, sig: int) -> None:
        raise ProcessLookupError(pid, "No such process")

    monkeypatch.setattr(os, "kill", raise_lookup)
    assert _pid_alive(999999) is False


def test_pid_alive_permission_error_is_alive(monkeypatch) -> None:
    def raise_perm(pid: int, sig: int) -> None:
        raise PermissionError(pid, "Operation not permitted")

    monkeypatch.setattr(os, "kill", raise_perm)
    assert _pid_alive(4242) is True


def test_pid_alive_other_oserror_is_false(monkeypatch) -> None:
    def raise_os(pid: int, sig: int) -> None:
        raise OSError("unexpected")

    monkeypatch.setattr(os, "kill", raise_os)
    assert _pid_alive(4242) is False
