#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Run ./verify check at stop. Cap red attempts at 3.

set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd)
OUT="$ROOT/verify-output"
ATTEMPTS="$OUT/.stop-attempts"
mkdir -p "$OUT"

count=0
if [ -f "$ATTEMPTS" ]; then
  count=$(cat "$ATTEMPTS")
fi

if "$ROOT/verify" check; then
  rm -f "$ATTEMPTS"
  printf '%s\n' '{}'
  exit 0
fi

count=$((count + 1))
printf '%s\n' "$count" > "$ATTEMPTS"

block=$(cat <<'EOF'
FAILED:    ./verify check
EXPECTED:  every rule passes and the command exits 0
SAW:       ./verify check exited non-zero
FENCE:     tests, assertions, AGENTS.md, and verify rules
DEAD ENDS: retrying the same red check without a fix
EOF
)

if [ "$count" -ge 3 ]; then
  printf '%s\n' "ESCALATE: ./verify check still red after 3 tries"
  printf '%s\n' "$block"
  printf '%s\n' '{}'
  exit 0
fi

# Cursor/Grok Build stop hooks continue the loop with followup_message.
python3 - "$block" <<'PY'
import json, sys
print(json.dumps({"followup_message": sys.argv[1]}))
PY
exit 0
