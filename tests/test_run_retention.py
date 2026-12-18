# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

from sparksi.recipes import runs


def _fake_run(run_id: str, started: float, phase: str = "stopped", log_tail: str = "tail") -> dict:
    return {
        "id": run_id,
        "model_id": "demo",
        "engine": "vllm",
        "placement": "head",
        "port": 8010,
        "phase": phase,
        "started": started,
        "nodes": [{"role": "head", "host": "spark-a", "phase": phase, "log_tail": log_tail}],
    }


def test_save_prunes_excess_stopped_runs_and_keeps_active(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    runs.reset_for_tests()

    runs._save(_fake_run("active-1", started=1.0, phase="ready"))
    total = runs.MAX_STOPPED_RUNS + 10
    for i in range(total):
        runs._save(_fake_run(f"stop-{i:03d}", started=100.0 + i, phase="stopped"))

    listed = runs.list_runs()
    ids = {r["id"] for r in listed}
    assert "active-1" in ids
    stopped_ids = [r["id"] for r in listed if r["phase"] == "stopped"]
    assert len(stopped_ids) == runs.MAX_STOPPED_RUNS
    # Oldest 10 stopped runs were pruned both in memory and on disk.
    for i in range(10):
        assert f"stop-{i:03d}" not in ids
        assert not (tmp_path / "recipe-runs" / f"stop-{i:03d}.json").exists()
    # Newest MAX_STOPPED_RUNS remain on disk.
    for i in range(10, total):
        assert f"stop-{i:03d}" in ids
        assert (tmp_path / "recipe-runs" / f"stop-{i:03d}.json").exists()


def test_load_all_prunes_excess_stopped_runs_on_startup(tmp_path, monkeypatch):
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    runs.reset_for_tests()
    folder = tmp_path / "recipe-runs"
    folder.mkdir(parents=True, exist_ok=True)
    total = runs.MAX_STOPPED_RUNS + 5
    for i in range(total):
        row = _fake_run(f"disk-{i:03d}", started=200.0 + i, phase="stopped")
        (folder / f"disk-{i:03d}.json").write_text(json.dumps(row), encoding="utf-8")

    # Simulate fresh process startup.
    runs._SKIP_LOAD = False
    listed = runs.list_runs()
    assert len(listed) == runs.MAX_STOPPED_RUNS
    assert len(list(folder.glob("*.json"))) == runs.MAX_STOPPED_RUNS
    assert {r["id"] for r in listed} == {f"disk-{i:03d}" for i in range(5, total)}


def test_public_run_omits_log_tail_for_stopped_only():
    stopped = runs.public_run(_fake_run("s1", 10.0, phase="stopped", log_tail="big log"))
    cancelled = runs.public_run(_fake_run("c1", 10.0, phase="cancelled", log_tail="big log"))
    failed = runs.public_run(_fake_run("f1", 10.0, phase="failed", log_tail="boom"))
    ready = runs.public_run(_fake_run("r1", 10.0, phase="ready", log_tail="serving"))

    assert stopped["nodes"][0]["log_tail"] == ""
    assert cancelled["nodes"][0]["log_tail"] == ""
    assert failed["nodes"][0]["log_tail"] == "boom"
    assert ready["nodes"][0]["log_tail"] == "serving"
