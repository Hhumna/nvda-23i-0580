# Engineering Decisions (`23I-0580`)

1. **Consistent project identity**
   Use `23I-0580` consistently in API responses, Prometheus labels, alert labels, and the Grafana dashboard.

2. **Self-contained CI data**
   Track the small NVDA CSV snapshot in Git alongside its DVC pointer. The configured DVC remote is a machine-local path and is not available to hosted CI or fresh clones.

3. **Container-local paths**
   Use `/app` as the image working directory, with dataset and model manifest defaults under `/app/data` and `/app/models`. Keep evidence and service state in named volumes.

4. **Isolated application metrics**
   Use a dedicated Prometheus `CollectorRegistry` in the API so importing or reloading the application in tests does not register duplicate metrics in the global registry.

5. **Bounded, persistent operations**
   Set `restart: unless-stopped`, health checks, bounded `json-file` logs, and named volumes for evidence, models, MLflow, Prometheus, Alertmanager, and Grafana. Prometheus retains data for 15 days, capped at 5 GB.

6. **Explicit secret boundaries**
   Keep `.env` ignored by Git. Supply the Slack webhook only to Alertmanager through a Compose secret; do not inject the full `.env` into the agent container. Bind monitoring UIs to localhost.

7. **Browser dashboard and CORS**
   Serve the target-machine viewer from the API root and fetch only read-only prediction/status endpoints in the browser. Make CORS origins configurable; do not proxy user-entered URLs through the API server.

8. **Drift and model promotion**
   Persist the initial feature baseline, drift streak, and retrain cooldown. Run retraining outside the serving/polling path. Promote only after quality gates pass (Brier at most `0.26`, accuracy at least `0.48`, and no more than `0.005` Brier regression versus the champion).

9. **Safe fallback**
   Keep the active model in memory until a promoted model is loaded successfully. On reload failure, restore the previous manifest and retain the champion; if no model is available, abstain instead of returning an invalid prediction.

10. **Least-privilege CI publishing**
   Run tests and image builds on pull requests, but grant `packages: write` only to the separate GHCR publish job, which runs on pushes to `main` or `master`.

11. **Submission source revision**
   `submission.json` records the Step 4–6 implementation commit (`7e9d32c`) rather than attempting to include the hash of the documentation commit that contains the submission file itself.
