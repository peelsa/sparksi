# SPDX-License-Identifier: Apache-2.0

"""The repo-root verify tool prints usage and rejects unknown commands."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERIFY = ROOT / "verify"


def test_verify_help_lists_the_four_commands() -> None:
    proc = subprocess.run(
        [str(VERIFY), "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for word in ("seed", "run", "screenshot", "check"):
        assert word in proc.stdout


def test_verify_unknown_command_exits_nonzero() -> None:
    proc = subprocess.run(
        [str(VERIFY), "not-a-command"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
