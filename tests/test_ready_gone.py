# SPDX-License-Identifier: Apache-2.0

"""A ready run whose containers have left the Sparks is closed, so start can run again."""

from __future__ import annotations

import time

from sparksi.config import CFG
from sparksi.recipes.runs import (
    _save,
    _THREADS,
    get_run,
    refresh_run,
    reset_for_tests as reset_runs,
    resume_watches,
)
from sparksi.recipes.service import begin_run, plan_model, runs_index


def _catalog() -> dict:
    host = CFG.head.name
    return {
        "library": [{
            "id": "demo",
            "title": "Example Flash",
            "format": "fp8",
            "gib": 8,
            "engines": ["vllm"],
            "local": {host: "/srv/example/cache/weights"},
            "port": 8014,
        }],
        "hosts": {host: {"uma_gib": 121, "floor_gib": 6, "margin_gib": 4}},
        "exclusive_groups": {},
        "never_touch": {},
    }


def _ready_run(*, container: str = "sparksi-demo") -> dict:
    host = CFG.head.name
    return {
        "id": "ready1",
        "model_id": "demo",
        "engine": "vllm",
        "placement": "head",
        "port": 8014,
        "phase": "ready",
        "ok": True,
        "started": time.time(),
        "started_by": "sparksi",
        "seen": {"head": True},
        "health_paths": ["/health"],
        "nodes": [{
            "role": "head",
            "host": host,
            "run_id": "ready1-head",
            "container": container,
            "phase": "started",
            "stop_argv": ["docker", "rm", "-f", container],
        }],
    }


class Nodes:
    def __init__(self, containers, *, listening=None, ok=True) -> None:
        self.containers = containers
        self.listening = {} if listening is None else listening
        self.ok = ok
        self.ops: list[str] = []

    def invoke(self, host, req, timeout=20):
        op = req.get("op") if isinstance(req, dict) else ""
        self.ops.append(str(op))
        if op == "probe":
            listed = self.containers
            if callable(listed):
                listed = listed(host)
            listening = self.listening
            if callable(listening):
                listening = listening(host)
            paths = {str(path): {"exists": True, "nonempty": True} for path in (req.get("paths") or [])}
            return {
                "ok": self.ok,
                "paths": paths,
                "listening": listening,
                "http": {},
                "containers": listed,
                "mem_available_gib": 121,
                "mem_total_gib": 121,
            }
        if op == "status":
            listed = self.containers
            if callable(listed):
                listed = listed(host)
            if listed:
                return {"ok": True, "log_tail": "", "container_status": "running", "phase": "running"}
            return {"ok": True, "log_tail": "", "container_status": "exited", "phase": "exited"}
        return {"ok": True}

    def run_argv(self, host, argv, timeout=120):
        return {"ok": True}

    def capture(self, host, argv, timeout=8):
        if list(argv[:3]) == ["docker", "image", "inspect"]:
            return {"ok": True, "code": 0, "stdout": "{}", "stderr": ""}
        return {"ok": False, "code": 1, "stdout": "", "stderr": "", "error": None}


def test_refresh_closes_a_ready_run_when_every_container_is_gone(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    _save(_ready_run())
    closed = refresh_run(get_run("ready1"), Nodes([]))
    assert closed["phase"] == "stopped"
    assert get_run("ready1")["phase"] == "stopped"
    reset_runs()


def test_refresh_leaves_ready_when_the_container_list_is_unknown(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    _save(_ready_run())
    kept = refresh_run(get_run("ready1"), Nodes(None))
    assert kept["phase"] == "ready"
    reset_runs()


def test_refresh_leaves_ready_when_the_container_is_still_listed(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    _save(_ready_run())
    kept = refresh_run(get_run("ready1"), Nodes(["sparksi-demo"]))
    assert kept["phase"] == "ready"
    reset_runs()


def test_waiting_health_is_not_closed_before_the_container_shows(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    run = _ready_run()
    run["phase"] = "waiting_health"
    _save(run)
    kept = refresh_run(get_run("ready1"), Nodes([]))
    assert kept["phase"] == "waiting_health"
    reset_runs()


def test_start_is_allowed_after_a_ready_record_loses_its_containers(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    _save(_ready_run())
    catalog = _catalog()
    runner = Nodes([])
    _code, planned = plan_model(catalog, runner, "demo", {"engine": "vllm", "placement": "head", "port": 8014})
    assert get_run("ready1")["phase"] == "stopped"
    assert not any("already running" in item for item in planned.get("conflicts") or [])
    reset_runs()


def test_start_is_still_refused_when_the_ready_container_is_up(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    _save(_ready_run())
    started = {"called": False}

    def no_start(*_args, **_kwargs):
        started["called"] = True
        raise AssertionError("a live ready run must not start a second copy")

    monkeypatch.setattr("sparksi.recipes.service.start_rendered", no_start)
    code, body = begin_run(_catalog(), Nodes(["sparksi-demo"]), {
        "id": "demo", "engine": "vllm", "placement": "head", "port": 8014,
    })
    assert code == 400
    assert started["called"] is False
    assert "already running" in " ".join(body.get("conflicts") or [])
    reset_runs()


def test_runs_index_closes_a_gone_ready_run(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    _save(_ready_run())
    rows = runs_index(Nodes([]), _catalog())["runs"]
    by_id = {row["id"]: row for row in rows}
    assert by_id["ready1"]["phase"] == "stopped"
    reset_runs()


def test_resume_watches_reattaches_a_sparksi_ready_run(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    _save(_ready_run())
    listed = ["sparksi-demo"]
    runner = Nodes(listed)
    resume_watches(runner, pause=0.05)
    assert "ready1" in _THREADS
    listed.clear()
    deadline = time.time() + 2
    while time.time() < deadline and get_run("ready1")["phase"] == "ready":
        time.sleep(0.05)
    assert get_run("ready1")["phase"] == "stopped"
    while time.time() < deadline and "ready1" in _THREADS:
        time.sleep(0.05)
    assert "ready1" not in _THREADS
    reset_runs()


def test_one_live_side_keeps_a_pair_ready(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    run = _ready_run()
    run["placement"] = "both"
    run["nodes"].append({
        "role": "worker",
        "host": CFG.worker.name,
        "run_id": "ready1-worker",
        "container": "sparksi-demo-worker",
        "phase": "started",
        "stop_argv": ["docker", "rm", "-f", "sparksi-demo-worker"],
    })
    _save(run)

    def listed(host: str) -> list[str]:
        return ["sparksi-demo"] if host == CFG.head.name else []

    kept = refresh_run(get_run("ready1"), Nodes(listed))
    assert kept["phase"] == "ready"
    reset_runs()


def test_a_beat_that_omits_the_container_does_not_close_a_live_run(monkeypatch, tmp_path) -> None:
    from sparksi import heartbeat

    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(heartbeat, "BEATS", heartbeat._Store())
    monkeypatch.setattr(heartbeat, "BASES", heartbeat._Store())
    monkeypatch.setattr(heartbeat, "node_key", lambda host: str(host))
    reset_runs()
    host = CFG.head.name
    _save(_ready_run())
    heartbeat.BEATS.note(host, heartbeat.parse({
        "ph": host,
        "v": 1,
        "hn": host,
        "mm": [121.0, 80.0],
        "dk": [900.0, 400.0, 500.0],
        "g": [5, 40, 1500],
        "ls": [],
        "ct": [],
        "hi": {},
        "cs": {},
    }))
    kept = refresh_run(get_run("ready1"), Nodes(["sparksi-demo"]))
    assert kept["phase"] == "ready"
    reset_runs()


def test_plan_leaves_ready_when_the_container_list_is_unknown(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    _save(_ready_run())
    _code, planned = plan_model(_catalog(), Nodes(None), "demo", {"engine": "vllm", "placement": "head", "port": 8014})
    assert get_run("ready1")["phase"] == "ready"
    assert any("already running" in item for item in planned.get("conflicts") or [])
    reset_runs()


def test_failed_probe_leaves_ready(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    _save(_ready_run())
    kept = refresh_run(get_run("ready1"), Nodes([], ok=False))
    assert kept["phase"] == "ready"
    reset_runs()


def test_begin_run_starts_after_a_ready_record_loses_its_containers(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    _save(_ready_run())
    started = {"called": False}

    def fake_start(*_args, **_kwargs):
        started["called"] = True
        return {"id": "fresh1", "phase": "waiting_health", "model_id": "demo", "nodes": []}

    monkeypatch.setattr("sparksi.recipes.service.start_rendered", fake_start)
    code, body = begin_run(_catalog(), Nodes([]), {
        "id": "demo", "engine": "vllm", "placement": "head", "port": 8014,
    })
    assert get_run("ready1")["phase"] == "stopped"
    assert started["called"] is True
    assert code == 200, body
    assert "closed_ready" not in body
    reset_runs()


def test_starting_is_not_closed_before_the_container_shows(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    run = _ready_run()
    run["phase"] = "starting"
    _save(run)
    kept = refresh_run(get_run("ready1"), Nodes([]))
    assert kept["phase"] == "starting"
    reset_runs()


def test_pair_closes_when_both_containers_are_gone(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    run = _ready_run()
    run["placement"] = "both"
    run["nodes"].append({
        "role": "worker",
        "host": CFG.worker.name,
        "run_id": "ready1-worker",
        "container": "sparksi-demo-worker",
        "phase": "started",
        "stop_argv": ["docker", "rm", "-f", "sparksi-demo-worker"],
    })
    _save(run)
    closed = refresh_run(get_run("ready1"), Nodes([]))
    assert closed["phase"] == "stopped"
    reset_runs()


def test_nameless_ready_closes_when_the_serve_port_is_down(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    run = _ready_run(container="")
    _save(run)
    closed = refresh_run(get_run("ready1"), Nodes([], listening={"8014": False}))
    assert closed["phase"] == "stopped"
    reset_runs()


def test_nameless_ready_stays_when_the_serve_port_is_up(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    run = _ready_run(container="")
    _save(run)
    kept = refresh_run(get_run("ready1"), Nodes([], listening={"8014": True}))
    assert kept["phase"] == "ready"
    _code, planned = plan_model(_catalog(), Nodes([], listening={"8014": True}), "demo", {
        "engine": "vllm", "placement": "head", "port": 8014,
    })
    assert any("stop it first" in item for item in planned.get("conflicts") or [])
    reset_runs()


def test_plan_allows_start_after_a_nameless_ready_port_goes_down(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    _save(_ready_run(container=""))
    _code, planned = plan_model(_catalog(), Nodes([], listening={"8014": False}), "demo", {
        "engine": "vllm", "placement": "head", "port": 8014,
    })
    assert get_run("ready1")["phase"] == "stopped"
    assert planned.get("closed_ready") is True
    assert not any("already running" in item for item in planned.get("conflicts") or [])
    reset_runs()


def test_nameless_ready_stays_when_the_listen_probe_fails(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    run = _ready_run(container="")
    _save(run)
    kept = refresh_run(get_run("ready1"), Nodes([], listening={"8014": False}, ok=False))
    assert kept["phase"] == "ready"
    reset_runs()


def test_resume_watches_skips_an_adopted_run(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    reset_runs()
    run = _ready_run()
    run["started_by"] = "external"
    _save(run)
    resume_watches(Nodes(["sparksi-demo"]), pause=0.05)
    assert "ready1" not in _THREADS
    reset_runs()
