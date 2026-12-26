# SPDX-License-Identifier: Apache-2.0

"""Unit tests for recipe runs correctness helpers and edge cases."""

from __future__ import annotations

from sparksi.recipes import runs


class _FakeRunner:
    def __init__(self, result=None):
        self.result = result if result is not None else {"ok": True}
        self.calls: list[tuple[str, dict]] = []

    def invoke(self, host, req, timeout=120):
        self.calls.append((host, dict(req)))
        return self.result


def test_safe_port_handles_invalid_values():
    assert runs._safe_port({}) == 0
    assert runs._safe_port({"port": None}) == 0
    assert runs._safe_port({"port": ""}) == 0
    assert runs._safe_port({"port": "not-a-port"}) == 0
    assert runs._safe_port({"port": object()}) == 0
    assert runs._safe_port({"port": "8010"}) == 8010
    assert runs._safe_port({"port": 8020}) == 8020


def test_tick_pair_dead_passes_actual_hostname_to_fail_run(monkeypatch):
    run = {
        "id": "r-pair-1",
        "placement": "both",
        "phase": "waiting_health",
        "port": 8020,
        "health_step": {"host": "spark-a", "port": 8020, "http_paths": ["/health"]},
        "nodes": [
            {"role": "head", "host": "spark-a", "run_id": "r-pair-1-head", "phase": "started"},
            {"role": "worker", "host": "spark-b", "run_id": "r-pair-1-worker", "phase": "started"},
        ],
    }
    captured: list[dict] = []

    monkeypatch.setattr(runs, "_settle_stop", lambda _rid: None)
    monkeypatch.setattr(runs, "_refresh_logs", lambda _r, _runner: None)
    monkeypatch.setattr(runs, "_sample_used", lambda _runner, _host: None)
    monkeypatch.setattr(
        runs,
        "_pair_dead",
        lambda _w, _s, _seen, stop_others=True: {
            "error": "worker exited",
            "failed_side": "worker",
            "stopped_sides": ["head"],
        },
    )
    monkeypatch.setattr(
        runs,
        "_fail_run",
        lambda r, detail, *, side, host, stopped=None: captured.append(
            {"detail": detail, "side": side, "host": host, "stopped": stopped}
        )
        or r,
    )

    runs._tick(run, _FakeRunner(), now=100.0)
    assert captured == [{"detail": "worker exited", "side": "worker", "host": "spark-b", "stopped": ["head"]}]


def test_tick_pair_dead_falls_back_to_role_when_node_host_missing(monkeypatch):
    run = {
        "id": "r-pair-2",
        "placement": "both",
        "phase": "waiting_health",
        "port": 8020,
        "health_step": {"host": "spark-a", "port": 8020, "http_paths": ["/health"]},
        "nodes": [
            {"role": "head", "host": "spark-a", "run_id": "r-pair-2-head", "phase": "started"},
            {"role": "worker", "run_id": "r-pair-2-worker", "phase": "started"},
        ],
    }
    captured: list[dict] = []

    monkeypatch.setattr(runs, "_settle_stop", lambda _rid: None)
    monkeypatch.setattr(runs, "_refresh_logs", lambda _r, _runner: None)
    monkeypatch.setattr(runs, "_sample_used", lambda _runner, _host: None)
    monkeypatch.setattr(
        runs,
        "_pair_dead",
        lambda _w, _s, _seen, stop_others=True: {
            "error": "worker exited",
            "failed_side": "worker",
            "stopped_sides": [],
        },
    )
    monkeypatch.setattr(
        runs,
        "_fail_run",
        lambda r, detail, *, side, host, stopped=None: captured.append(
            {"detail": detail, "side": side, "host": host, "stopped": stopped}
        )
        or r,
    )

    runs._tick(run, _FakeRunner(), now=100.0)
    assert captured == [{"detail": "worker exited", "side": "worker", "host": "worker", "stopped": []}]


def test_tick_tolerates_non_numeric_port(monkeypatch):
    run = {
        "id": "r-bad-port",
        "phase": "waiting_health",
        "port": "bad-port",
        "health_step": {"host": "spark-a", "port": "bad-port", "http_paths": []},
        "nodes": [],
    }
    monkeypatch.setattr(runs, "_settle_stop", lambda _rid: None)
    monkeypatch.setattr(runs, "_refresh_logs", lambda _r, _runner: None)
    monkeypatch.setattr(runs, "_pair_dead", lambda _r, _w, _s: None)
    monkeypatch.setattr(runs, "_save", lambda r: r)

    out = runs._tick(run, _FakeRunner(), now=100.0)
    assert out["phase"] == "ready"
    assert out["ok"] is True


def test_stop_recorded_uses_stop_ok_for_none_ok_and_bad_port(monkeypatch):
    # A dict without "ok" (i.e. ok is None, not False) is accepted by _stop_ok()
    run = {
        "id": "r-stop-1",
        "model_id": "m",
        "phase": "ready",
        "port": "invalid",
        "nodes": [
            {"role": "head", "host": "spark-a", "run_id": "r-stop-1-head", "stop_argv": ["docker", "rm", "-f", "x"]}
        ],
    }
    monkeypatch.setattr(runs, "get_run", lambda _rid: None)
    monkeypatch.setattr(runs, "_save", lambda r: r)
    monkeypatch.setattr(runs, "list_runs", lambda: [])
    monkeypatch.setattr(runs, "_sample_free", lambda _runner, _host: 42.0)
    monkeypatch.setattr(runs, "_audit", lambda *a, **kw: None)

    out = runs.stop_recorded(run, _FakeRunner(result={"ok": None}))
    assert out["phase"] == "stopped"
    assert out["ok"] is True
    assert out["stopped_sides"] == ["head"]
    assert out["nodes"][0]["free_at_stop_gib"] == 42.0


def test_stop_recorded_treats_ok_false_as_failure(monkeypatch):
    run = {
        "id": "r-stop-2",
        "model_id": "m",
        "phase": "ready",
        "port": 8020,
        "nodes": [
            {"role": "head", "host": "spark-a", "run_id": "r-stop-2-head", "stop_argv": ["docker", "rm", "-f", "x"]}
        ],
    }
    monkeypatch.setattr(runs, "get_run", lambda _rid: None)
    monkeypatch.setattr(runs, "_save", lambda r: r)
    monkeypatch.setattr(runs, "list_runs", lambda: [])
    monkeypatch.setattr(runs, "_sample_free", lambda _runner, _host: None)
    monkeypatch.setattr(runs, "_audit", lambda *a, **kw: None)

    out = runs.stop_recorded(run, _FakeRunner(result={"ok": False, "error": "boom"}))
    assert out["phase"] == "failed"
    assert out["ok"] is False
    assert out["error"] == "boom"
    assert out["stopped_sides"] == []
