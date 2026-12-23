# ModuAgent 0.21 compatibility and upgrades

[한국어](compatibility.ko.md) | [Core API](core-api.md) | [Operations](operations.md)

0.21 is an Alpha release preparing for 1.0. ModuAgent runs models and tools,
enforces execution limits and reports recovery options. The application owns
business decisions, authoritative records, deduplication and compensation.

## What can change

| Surface | Examples | Upgrade expectations |
| --- | --- | --- |
| Core | Agent factories, execution, batches, public streams, tool declaration, limits, approval, resume, status and results | Preserve existing calls and semantics in patches. Document corrections to unsafe recovery or inaccurate results. |
| Extension contracts | Model, tool, authorization, approval, storage, events, output codec, execution engine | Check implementations on minor upgrades. Engines own their identity, state version and migration. |
| Experimental integrations | Internal event consumers, compositions that depend on private execution state, custom phases | Pin the exact tested release. Payload details can change across minor versions. |
| Implementation | Underscored modules, `_moduagent_*` state, internal call order | Use public status queries and reports. Direct edits to internal state are unsupported. |

The [reviewed baseline](../tests/public_api.json) covers exported names, selected
call parameters, defaults, async behavior, protocol members, enum values and
wire versions. Being importable does not freeze every member of a class.
The check excludes type annotation semantics, factory implementations and
provider behavior. Run `verify_model`, `verify_tool`, `verify_store` and
`verify_engine` from `moduagent.testing` as applicable, plus your own scenarios.
Use isolated services for live requests or test writes.

For core deprecations, announce the replacement and earliest removal release in
the changelog. Emit a `DeprecationWarning` where feasible and retain the old
path through at least the following minor series. A deprecation in 0.21 would
allow removal in 0.23 at the earliest. Urgent data loss or duplicate write
prevention can take effect immediately with impact and migration notes.

### Reviewing a change

Run these from a development checkout with test dependencies installed.
Review additions as well as removals. Update the baseline only after reviewing
the diff, including upgrade tests and release notes for intentional changes.

```bash
python -m pytest -q tests/test_public_api.py
PYTHONPATH=. python tests/test_public_api.py > candidate.json
git diff --no-index tests/public_api.json candidate.json
```

## Data compatibility

- Checkpoint writes use v5, events use v2. Track the installed release via
  `moduagent.__version__` separately from snapshot `runtime_version`.
  `RunCheckpoint.from_dict` copies and
  migrates supported v1 through v4 data. Unsupported versions raise
  `StateMigrationError`. Identity, session, agent configuration, engine state
  and approval must also allow resume. Never edit a stored version to force it.
- The [upgrade matrix](../.github/workflows/runtime-compatibility.yml) covers
  0.14.0, 0.14.1, 0.15.0, 0.16.0, 0.17.0, 0.17.1, 0.18.0, 0.19.0, 0.20.0,
  0.20.1 and 0.20.2. It checks a pending approval, a read before a reviewed
  write, an interrupted Plan write and historical report JSON. Test other
  configurations separately. Retain this matrix through the 0.21 patch series
  and announce reductions in the changelog before dropping coverage.
- `RunReport.from_json` fills missing optional data with `None` and rejects
  unknown fields. Older 0.14 pauses can lack cumulative tool counts.
  Such values are absent in `run_usage` and `None` in reports and batch
  totals. `tool_calls` measures budget consumption. Use `verify_scenario` for
  exact counts or complete order checks.

### Blocked resume

Stop retrying when `resume()` returns `checkpoint_resume_blocked`.
`MANUAL_REVIEW` describes the rejected attempt. After authorization, call
`get_run_status()` for the same run and session. An interrupted Plan with an
uncertain write can still report `RECONCILE` and its original keys there.
Missing keys on the failed attempt cannot rule out prior external effects.

## Rollout and rollback

1. Pause intake. Separate active and waiting runs. Capture matching checkpoint
   and approval data along with run IDs, sessions and configuration. Drain
   incompatible jobs on their original workers.
2. Exercise copies with synthetic tools. Expect zero writes before approval
   and one afterwards. Test rejection and lost replies.
3. Route a small cohort to the new workers with a single owner per run.
   Inspect `get_run_status`. Wait on `AWAIT_APPROVAL`. For `RESUME`, use the
   same run and session. The runtime checks eligibility again.
4. For `RECONCILE`, look up existing keys in the external system. Escalate
   unknown outcomes and `MANUAL_REVIEW`. End the run on `STOP`. Check
   deduplication and budget before starting a new run for `RETRY`.
5. To roll back, redirect fresh traffic and isolate runs modified by the new
   version. Avoid loading new snapshots on old workers or restoring consumed
   approvals from backup. A package downgrade cannot undo external effects.

`ProductionProfile` blocks `write` and `mutating=True` tools even with approval
configured. Approval examples do not change this restriction.
