# Decision records

Short notes on choices that shaped this repo: the situation, what was decided, and what it costs.
Each one comes from something that happened while building it (see [PROJECT-NOTES.md](../../PROJECT-NOTES.md)).

| # | Decision | Status |
|---|---|---|
| [0001](0001-psi-for-zone-drift.md) | Zone drift uses PSI 0.25, not the default Jensen-Shannon test | accepted |
| [0002](0002-no-dvc-remote-verified-download.md) | No DVC remote: CI downloads the public TLC file and checks its md5 | accepted |
| [0003](0003-model-mounted-not-baked.md) | The API image does not contain the model; `models/` is mounted | accepted |
| [0004](0004-metric-in-git-regression-gate.md) | The training metric lives in git and gates retraining | accepted |
| [0005](0005-localhost-only-ports.md) | Every service port is bound to 127.0.0.1 | accepted |
| [0006](0006-lightgbm-served-model.md) | LightGBM replaces linear regression as the served model | accepted |
