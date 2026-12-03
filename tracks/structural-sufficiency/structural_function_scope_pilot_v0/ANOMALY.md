# ANOMALY — gate G10 probe opened the official Test cache

**Status:** recorded, not hidden; no result of this round depends on it.
**When:** verification run `sfs-gates6` (2026-12-03, commit `5df056b9`).
**Where:** `code/sfs_checks.py::gate10_test_isolation`.

## What happened

The G10 refusal probe was written as

```python
with S.TestAccessGuard() as guard:        # only train/valid work inside
    ...
evidence["files_read"] = guard.summary()
for name, loader in (("zinc", lambda: lc_data.load_cache("test")), ...):
    loader()                              # <-- outside the guard
```

`lc_data.load_cache("test")` does not refuse a split name; it simply opens
`cache/lc_test.pt`.  Because that call sat *outside* the runtime guard, the file
was opened and a dict containing the official Test labels was returned — and
discarded by the `try` statement one line later.

## Impact

* No test label, prediction, metric, threshold or decision ever used the value:
  the returned object was dropped immediately, nothing was logged from it.
* No model was fitted, selected or evaluated with it.  Every formal arm reads
  only `lc_train.pt` / `lc_valid.pt` (or the isolated MolLipo Train/Valid
  archive), and the training entry points take splits exclusively from
  `sfs_common.SPLITS = ("train", "valid")` via `assert_split`.
* The other nine gates and all six formal arms are independent of this path.

## Correction

`gate10_test_isolation` now performs the refusal probe **inside**
`TestAccessGuard`, so the guard itself raises `PermissionError` and the file
cannot be opened.  The corrected gate is re-run and merged into
`results/gates/gates.json`; its `incident_gate10_attempt_5` field carries this
record.  Nothing was rewritten: attempt `sfs-gates6` remains in the runner
history and in `results/gates_attempt1_too_strict/` (earlier tolerance attempt).

## Lesson kept in the code

The guard is the enforcement, the probe is only a test *of* the enforcement.
That is why the probe now lives inside the guarded block: an enforcement that is
only exercised next to itself is not exercised at all.
