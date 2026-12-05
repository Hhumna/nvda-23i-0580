# NVDA Market Intelligence Agent (`23I-0580`)

A Docker Compose MLOps project for NVDA market data validation, prediction serving, drift monitoring, and opt-in quality-gated retraining.

The 55 KB `data/nvda.csv` snapshot is tracked in Git alongside its DVC pointer so clean checkouts, Docker builds, and hosted CI have the data without access to the machine-local DVC remote.

## Architecture

- **`nvda-agent` (`:8000`)**: FastAPI/Uvicorn service and `MarketAgent`. Endpoints: `/health`, `/ready`, `/prediction/latest`, `/agent/status`, and `/metrics`.
- **Prometheus (`:9090`)**: Scrapes the agent every 15 seconds, retains up to 15 days or 5 GB of time-series data, and evaluates `monitoring/alerts.yml`.
- **Alertmanager (`:9093`)**: Routes firing and resolved alerts to Slack. The webhook is supplied through a Compose secret and is not passed into the agent container.
- **Grafana (`:3000`)**: Provisions a Prometheus datasource and the **NVDA Market Intelligence (23I-0580)** dashboard.
- **GitHub Actions**: Runs Ruff, Pytest, Compose validation, and a Docker build on pushes and pull requests to `main`/`master`. Successful pushes to those branches publish `latest` and SHA-tagged images to GHCR.

Monitoring web interfaces bind to localhost. Compose uses named volumes for evidence, models, MLflow, Prometheus, Alertmanager, and Grafana. `docker compose down` preserves these volumes; `docker compose down -v` deletes them.

## Drift, Retraining, and Fallback

- `src/drift.py` checks distribution changes across the 14 model features and recent prediction abstention rates.
- Drift and retrain status are persisted with agent state. Retraining runs in a background thread after two consecutive drift windows by default.
- Retraining is **opt-in**: set `AUTO_RETRAIN=true`, `DATA_MODE=replay`, and `RUN_AGENT_LOOP=true`, and provide replay credentials. The default cooldown is 24 hours.
- Candidates must meet the Brier score cap (`0.26`), minimum accuracy (`0.48`), and champion Brier non-regression (`0.005`) gate before promotion.
- Rejected candidates leave the champion unchanged. If a promoted model cannot be reloaded, the agent restores the prior manifest and keeps the in-memory champion; without a usable model, predictions abstain.

## Quick Start

On first setup, create `.env` from the example. Do not overwrite an existing `.env`; it may contain local credentials.

```bash
test -f .env || cp .env.example .env
```

Set a real `SLACK_WEBHOOK_URL` and a strong `GRAFANA_ADMIN_PASSWORD` in the ignored `.env` file before starting the stack. The example values are placeholders.

```bash
docker compose up -d --build
docker compose ps
curl -fsS http://localhost:8000/health
curl -fsS http://localhost:8000/ready
```

Open [Grafana](http://localhost:3000), [Prometheus](http://localhost:9090), or [Alertmanager](http://localhost:9093). Grafana's default username is `admin`; its password is the local `GRAFANA_ADMIN_PASSWORD` value.

To keep the stack running unattended, the host and Docker daemon must remain running and awake. Compose uses `restart: unless-stopped` and bounded JSON logs; the monitoring volume retains up to 15 days of Prometheus data subject to the 5 GB cap.

## Validation

```bash
.venv/bin/ruff check .
.venv/bin/pytest -q
docker compose config --quiet
```

The project test suite passed 68 tests during Step 6 verification. Prometheus and Alertmanager configurations were also checked with `promtool` and `amtool`, and all four Compose services reported healthy.
