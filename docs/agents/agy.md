# Antigravity launch notes

The Mac runs AGY CLI 1.6.7.

Builder session:

```sh
agy --model gemini-pro-orchestrator-neon --settings '{"orchestrator":{"planner":"gemini-4-neon-medium","executor":"gemini-helium-medium"}}'
```

That session uses Neon at Medium for the planner and Helium at Medium for the executor.

Verifier session, separate and on a different model family:

```sh
agy --agent verifier --model claude-sonnet-5-5-medium
```

Whether `--agent` combined with `--model` works is not verified until Inference confirms it.

Compaction stays on the AGY server default. The optional `AGY_CLI_AUTO_COMPACT_OVERRIDE=70%` is a judgment, not a measurement.

Never change global AGY settings without John's OK.
