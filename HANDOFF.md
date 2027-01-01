# Handoff

## Goal

Add `./verify`, the agent harness, and the AGY hook and verifier fixes.

## Done

- `./verify` seed, run, screenshot, and check commands.
- Harness files, ownership table, and harness lint rules.
- AGY stop-hook path, engine-specific hook output, and verifier frontmatter.

## Tried

- Headless Chrome through the environment wrapper hung after writing a PNG. The real Chrome binary exits.
- The identity guard denylist matches a personal name required in harness sentences. Those sentences are stripped before the denylist scan.

## Next

- Prove the AGY failing cases and hook simulation, then push the same branch.

## Never

- Do not treat a Chrome screenshot timeout as a missing PNG if the file was written.
- Do not scan `verify-output/` with gitleaks; generated browser profiles trip secret rules.
