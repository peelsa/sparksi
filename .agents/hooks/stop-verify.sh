#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Run ./verify check at stop. Cap red attempts at 3.
# AGY runs this with cwd=.agents/. Always cd to the repo root first.

set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd)
cd "$ROOT"

ENGINE=""
SELFTEST=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --engine)
      ENGINE=${2:-}
      shift 2
      ;;
    --engine=*)
      ENGINE=${1#--engine=}
      shift
      ;;
    --selftest)
      SELFTEST=1
      shift
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [ "$SELFTEST" -eq 1 ]; then
  python3 - <<'PY'
import json

reason = "\n".join([
    "FAILED:    selftest-rule",
    "EXPECTED:  selftest-rule passes",
    "SAW:       selftest-rule is red",
    "EXPECTED:  second-rule passes",
    "SAW:       second-rule is red",
    "FENCE:     tests, assertions, AGENTS.md",
    "DEAD ENDS: none recorded",
])
print(json.dumps({"decision": "continue", "reason": reason}))
print(json.dumps({"followup_message": reason}))
print(json.dumps({"escalate_after": 3}))
PY
  exit 0
fi

if [ "$ENGINE" != "agy" ] && [ "$ENGINE" != "cursor" ]; then
  echo "stop-verify.sh needs --engine agy or --engine cursor" >&2
  exit 2
fi

OUT="$ROOT/verify-output"
ATTEMPTS="$OUT/.stop-attempts"
mkdir -p "$OUT"

count=0
if [ -f "$ATTEMPTS" ]; then
  count=$(cat "$ATTEMPTS")
fi

LOG="$OUT/stop-verify.log"
if "$ROOT/verify" check >"$LOG" 2>&1; then
  rm -f "$ATTEMPTS"
  printf '%s\n' '{}'
  exit 0
fi

count=$((count + 1))
printf '%s\n' "$count" > "$ATTEMPTS"

REASON=$(python3 - "$LOG" <<'PY'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
failed = []
summary = re.search(r"^check: \d+ rule\(s\) failed: (.+)$", text, re.M)
if summary:
    failed = [name.strip() for name in summary.group(1).split(",") if name.strip()]

blocks = {}
for match in re.finditer(
    r"^FAILED:\s+(\S+)\nEXPECTED:\s+(.*)\nSAW:\s+(.*)$",
    text,
    re.M,
):
    blocks[match.group(1)] = (match.group(2).strip(), match.group(3).strip())

if not failed:
    failed = list(blocks) or ["./verify check"]

lines = [f"FAILED:    {', '.join(failed)}"]
for name in failed:
    expected, saw = blocks.get(name, ("the rule passes", f"{name} failed"))
    if len(saw) > 240:
        saw = saw[:240] + "..."
    lines.append(f"EXPECTED:  {expected}")
    lines.append(f"SAW:       {name}: {saw}")
lines.append("FENCE:     tests, assertions, AGENTS.md")
lines.append("DEAD ENDS: none recorded")
print("\n".join(lines))
PY
)

if [ "$count" -ge 3 ]; then
  printf '%s\n' "ESCALATE: ./verify check still red after 3 tries" >&2
  printf '%s\n' '{}'
  exit 0
fi

python3 - "$ENGINE" "$REASON" <<'PY'
import json
import sys

engine, reason = sys.argv[1], sys.argv[2]
if engine == "agy":
    print(json.dumps({"decision": "continue", "reason": reason}))
else:
    print(json.dumps({"followup_message": reason}))
PY
exit 0
