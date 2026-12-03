# 0003: The model is mounted, not baked into the image

**Status:** accepted

## Situation

The model is the output of the DVC stage (`models/`), retrained more often than the API code changes. The same image
also runs the MLflow server in the compose stack.

## Decision

The image holds code and locked dependencies only. The API mounts `./models` read-only at `/app/models`. The image
published to GHCR by `cd.yml` follows the same rule.

## Consequences

- Retraining never needs a new image, and one image serves both MLflow and the API.
- The running container must be restarted after training: DVC recreates the folder, and the container keeps the old,
  deleted one. `make restart-api` does it; `/health` shows the loaded version.
- A published image alone cannot predict; whoever runs it must supply a `models/` folder.
