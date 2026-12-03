# 0005: Every port is bound to 127.0.0.1

**Status:** accepted

## Situation

The stack runs on a personal PC next to about twenty other project stacks. MLflow (started with
`--disable-security-middleware`), Prometheus and Grafana (admin / admin) have no real authentication here.

## Decision

All published ports use `127.0.0.1:<port>`. Ports were picked to avoid the other stacks: MLflow 5031, API 8097,
Prometheus 9111, Grafana 3011. Remote access, when needed, goes through Tailscale rather than an open port.

## Consequences

- Nothing is reachable from the local network or the internet by accident.
- There is no public demo. Sharing the project means sharing the repo, the screenshots and the published image.
