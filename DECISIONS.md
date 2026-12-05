# Engineering Decisions (`23I-0580`)

1. **Consistent project identity**  
   Use `23I-0580` consistently in API responses, Prometheus labels, alert labels, and the Grafana dashboard.

2. **Container-local paths**  
   Use `/app` as the image working directory, with dataset and model manifest defaults under `/app/data` and `/app/models`. Keep evidence and service state in named volumes.

3. **Isolated application metrics**  
   Use a dedicated Prometheus `CollectorRegistry` in the API so importing or reloading the application in tests does not register duplicate metrics in the global registry.

4. **Bounded, persistent operations**  
   Set `restart: unless-stopped`, health checks, bounded `json-file` logs, and named volumes for evidence, models, MLflow, Prometheus, Alertmanager, and Grafana. Prometheus retains data for 15 days, capped at 5 GB.

5. **Explicit secret boundaries**  
   Keep `.env` ignored by Git. Supply the Slack webhook only to Alertmanager through a Compose secret; do not inject the full `.env` into the agent container. Bind monitoring UIs to localhost.

6. **Drift and model promotion**  
   Persist the initial feature baseline, drift streak, and retrain cooldown. Run retraining outside the serving/polling path. Promote only after quality gates pass (Brier at most `0.26`, accuracy at least `0.48`, and no more than `0.005` Brier regression versus the champion).

7. **Safe fallback**  
   Keep the active model in memory until a promoted model is loaded successfully. On reload failure, restore the previous manifest and retain the champion; if no model is available, abstain instead of returning an invalid prediction.

8. **Least-privilege CI publishing**  
   Run tests and image builds on pull requests, but grant `packages: write` only to the separate GHCR publish job, which runs on pushes to `main` or `master`.

9. **Submission source revision**  
   `submission.json` records the Step 4–6 implementation commit (`7e9d32c`) rather than attempting to include the hash of the documentation commit that contains the submission file itself.
