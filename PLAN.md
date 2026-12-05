# PLAN (initial, written before any code)

## Goal
Self-operating NVDA next-session direction service: probability_up per OPEN event,
automatic submission, drift detection, automatic retraining with a quality gate.

## Principles
- Past-only information everywhere (no future rows, no future labels).
- Reject unsafe data (abstain) rather than fabricate.
- One immutable decision per event; persist before sending; idempotent retries.
- Thresholds frozen in code and justified in DECISIONS.md.

## Milestones
0 repo+plan | 1 data validation+DVC | 2 features+model+MLflow
3 agent vs mock server | 4 API+metrics+Compose | 5 drift+retrain+gate
6 monitoring+Slack+CI/GHCR+tests | 7 docs+evidence+submission

## Initial risks
- Near-random target: overconfident probabilities lose Brier skill -> calibrate/shrink.
- Malformed or repaired snapshots -> snapshot is authoritative, validate before use.
- Retraining must not block polling -> train in a background worker.
- Secrets leaking -> .env ignored, webhook via runtime env only.
- Dev CSV is multi-ticker (S&P 500); NVDA rows extracted; price basis may differ in replay.

## Verification
pytest suite, mock replay incl. restart, compose boot offline+replay, CI green.
