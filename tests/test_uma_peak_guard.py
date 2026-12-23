"""Tests for clearing stale recipe peaks in recipe-memory.json."""
from __future__ import annotations

from pathlib import Path

from sparksi.recipes import memory


def test_clear_recipe_peaks_removes_entry_and_solo_flag(tmp_path: Path, monkeypatch) -> None:
    state_file = tmp_path / "recipe-memory.json"
    monkeypatch.setattr(memory, "_path", lambda: state_file)
    memory.reset_for_tests()

    memory.record_node_peak("glm-5.3-cyber-exl3", "worker", 116.58, solo=True)
    assert memory.node_peak_is_solo("glm-5.3-cyber-exl3", "worker") is True
    assert memory.clear_recipe_peaks("glm-5.3-cyber-exl3") is True
    assert memory.clear_recipe_peaks("glm-5.3-cyber-exl3") is False
    assert memory.peak_gib("glm-5.3-cyber-exl3") is None
