# Sparksi

## Proof commands

```bash
./verify check
# Confirm ./verify is executable. Other flows need seed and are not run here.
```

## Done means

1. The proof commands pass.
2. The last 15 lines of `./verify check` output are pasted in the PR or handoff.
3. Every claim has a file path and a line number (`path/to/file.py:42`).
4. Anything that wasn't checked is marked "not verified". Numbers that weren't measured say "not measured" and are never estimated.
5. Write the success criteria first. The work is done only when those criteria are met and you have the real output that proves it. A claim without output is not a pass.
6. An independent review happens before anything is shared or merged.
7. Guardrails apply to every task. Follow [CONTRIBUTING.md](CONTRIBUTING.md) for setup, CI checks, code rules, and public-safe rules.
8. Tests use fakes and fixtures.
9. Before you start, write the goal and the files or area you may change. Ask before going past that list.
10. Problems inside the stated scope are fixed before you report. Problems outside the scope get one line in the backlog or lessons file and are named at the end of the report. Do not start a new branch or a new task for them in the same job.
11. Reports state facts and evidence. Do not offer "want me to…" for work that is already in scope; do that work. Out-of-scope items are listed, not started.
12. Finish-a-change procedure: [docs/agents/finish.md](docs/agents/finish.md).
13. AGY launch notes: [docs/agents/agy.md](docs/agents/agy.md).

## Ownership

| Path | Owner | Sign-off |
| --- | --- | --- |
| `verify` | Engineering | Checker |
| `scripts/verify.py` | Engineering | Checker |
| `scripts/verify-requirements.txt` | Engineering | Checker |
| `AGENTS.md` | Engineering | Checker |
| `CLAUDE.md` | Engineering | Checker |
| `.agents/**` | Engineering | Checker |
| `.cursor/**` | Engineering | Checker |
| `.github/workflows/**` | Engineering | Checker |
| `pyproject.toml` | Engineering | Checker |
| `README.md` | Peelsa | Checker |
| `src/**` | Engineering | |
| `tests/**` | Engineering | |
| `scripts/**` | Engineering | |
| `docs/**` | Engineering | |
| `config/**` | Engineering | |
| `packaging/**` | Engineering | |
| `CONTRIBUTING.md` | Engineering | |
| `HANDOFF.md` | Engineering | |
| `team/lessons.md` | Engineering | |
| `llms.txt` | Peelsa | |

## Never

- Push to `main` or merge.
- Deploy, tag, create a release, or publish (PyPI, Pages, or Origin publish).
- Read, write, or print `.env*`, secrets, tokens, or keys.
- Delete, skip, or loosen tests or assertions, or lower a `./verify` rule, to get green.
- Invent numbers. Write "not measured" instead.
- SSH to a machine, start, stop or swap a model, or call a live `/api/runs`.
- Force-push or rewrite history. Identity and secrets rules stay in CONTRIBUTING.md and the identity guard.
- Weaken, skip, or delete a check to make a retry pass. A failure that later passes only on retry is not a pass.
- Spend money, touch a live system, do anything irreversible or destructive, or change the scope or the plan without asking a human.
- Merge your own PR. The maintainer merges.
- John decides. Nothing ships, merges, files, or gets paid for without his explicit OK.
- Never commit passwords, API keys, tokens, account numbers, SSNs, EINs, or John's home address. Say where a secret lives, never what it is.
