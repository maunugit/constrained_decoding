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

Generate it from a clean committed worktree with `run_experiment.py
--require-clean --output-dir artifacts/final_<name>`, then export only through
the emitted run manifest. Commit the complete directory or publish it unchanged
as part of the thesis data release.
