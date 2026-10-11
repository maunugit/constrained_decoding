# Thesis Artifacts

This directory is the version-controlled destination for frozen final runs and
exports. The ignored `logs/` directory is for pilots, smoke tests, duplicates,
and exploratory analysis.

A final artifact directory should contain:

```text
final_<model_or_experiment>/
  experiment_<run-id>_<puzzle>.json
  run_manifest_<run-id>.json
  exports/
    results_<timestamp>.csv
    results_<timestamp>.md
    results_<timestamp>_export_manifest.json
```

Generate final runs from a clean committed worktree, but initially write them
to a directory outside the Git checkout. For example:

```bash
export FINAL_ROOT="$HOME/constrained_agents_final_thesis-experiments-v1"

uv run python run_experiment.py \
  --puzzle all \
  --episodes 20 \
  --require-clean \
  --output-dir "$FINAL_ROOT/final_<name>"
```

This prevents the first artifact run from making the worktree dirty and causing
later `--require-clean` runs to refuse to start. Export results only through the
emitted run manifest. After the run and export are complete, copy the entire
verified directory into `artifacts/final_<name>/`, then commit it or publish it
unchanged as part of the thesis data release.
