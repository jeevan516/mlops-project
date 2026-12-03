# 0002: No DVC remote; verified download instead

**Status:** accepted

## Situation

The training file is tracked with DVC, but a DVC remote needs a bucket and credentials in CI. The file is public
(NYC TLC) and small (1.36 MB), yet committing binaries to git would defeat the point of DVC.

## Decision

`src/fetch_data.py` downloads the same public file and fails if its md5 differs from the one in
`data/green_tripdata_2024-01.parquet.dvc`. CI and fresh clones use it before `dvc repro`.

## Consequences

- The training input is still pinned: a changed upstream file stops the pipeline instead of silently training on
  different data.
- It depends on the TLC URL staying available. If it disappears, the fix is a DVC remote and `dvc pull`, which is
  the first item on the "next" list.
