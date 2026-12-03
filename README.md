# InferPilot

InferPilot is an adaptive multi-tier inference router for iWildCam camera-trap images.
Fast, Balanced, and Heavy models sit behind a gateway; a correctness-gate/router sends
each image to the cheapest tier likely to classify it correctly. Prometheus and Grafana
provide live latency, cost, and routing metrics, and a small browser demo shows the
routing decisions.

**New here? Follow [START_GUIDE.md](START_GUIDE.md)** for step-by-step Windows setup
(Docker, weights, demo images, and GUI).

## Repository layout

- `serving/` — FastAPI tier services and gateway
- `training/` — model code and training scripts
- `router/` — trained router models and routing experiments
- `monitoring/` — Prometheus, Grafana, and k6
- `demo/` — browser demo GUI and presenter assets
- `reports/` — figures and experiment results

## Quick start

See [START_GUIDE.md](START_GUIDE.md).
