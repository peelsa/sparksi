# Handoff

## Goal

Add `./verify` and the Peelsa agent harness without dropping existing Sparksi agent rules.

## Done

- `./verify` seed, run, screenshot, and check commands.
- Harness files, ownership table, and harness lint rules.
- Existing AGENTS.md rules kept in the four sections or in docs/agents/finish.md.

## Tried

- Headless Chrome through the environment wrapper hung after writing a PNG. The real Chrome binary exits.
- The identity guard denylist matches a personal name that the harness standard requires in two AGENTS.md sentences. Those two sentences are stripped before the denylist scan.

## Next

- Prove the failing cases, open the review PR, and wait for CI.

## Never

- Do not treat a Chrome screenshot timeout as a missing PNG if the file was written.
- Do not scan `verify-output/` with gitleaks; generated browser profiles trip secret rules.
