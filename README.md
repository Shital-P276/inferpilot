# InferPilot

Adaptive multi-tier inference routing for iWildCam camera-trap images. Three PyTorch models sit behind one FastAPI gateway; a correctness gate sends each image to the cheapest tier predicted to classify it correctly. The project includes Docker Compose, Prometheus/Grafana monitoring, a browser demo, and an 11-strategy live comparison on a 3,556-image out-of-distribution holdout.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-monitoring-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-dashboard-F46800?logo=grafana&logoColor=white)

## What this is

InferPilot is a research/demo system for cost-aware inference. Instead of always calling the largest model, it learns or estimates which model tier is likely to be correct for a given image, then routes to that tier. The project's main strategy (and the demo default) is the **V2b correctness gate**: a single CNN forward pass predicts per-tier correctness, and the gateway maximises correctness minus a cost penalty.

Key facts:

- **182** camera-trap classes from **iWildCam-WILDS**.
- **3** model tiers: Fast, Balanced, Heavy.
- **11** routing strategies, including the V2b gate, ML routers, rule-based cascades, and hybrids.
- **3,556** images in the capped-per-class OOD holdout used for the reported evaluation.
- **Prometheus + Grafana** for live routing, latency, fallback, and breaker metrics.
- **Docker Compose** runs the gateway, three tier services, Prometheus, and Grafana.

## Architecture

```mermaid
flowchart LR
    C[Client / browser demo] --> G[FastAPI gateway :8000]
    G -->|V2b gate or selected strategy| F[Fast :8001<br/>MobileNetV3-Small, 224px]
    G --> B[Balanced :8002<br/>ResNet-18, 256px]
    G --> H[Heavy :8003<br/>ConvNeXt-Base, 384px]
    F --> P[(Prometheus :9090)]
    B --> P
    H --> P
    G --> P
    P --> GR[Grafana :3000]
    D[(iWildCam-WILDS<br/>182 classes)] -. training data .-> F
    D -. training data .-> B
    D -. training data .-> H
```

Each tier service exposes `POST /predict`, `GET /health`, and `GET /metrics`. The gateway exposes `POST /route`, `GET /health`, `GET /metrics`, and FastAPI docs at `/docs`.

For a single request:

1. The client posts an image to `POST /route?strategy=...`.
2. The gateway runs the selected routing policy.
3. For the V2b gate, the gateway runs one gate forward pass to get `P(correct)` for each tier.
4. The chosen tier is dispatched; if it is unavailable, the gateway walks the fallback chain.
5. The response includes the prediction, routed tier, confidence, gateway timings, and any fallback/degraded-routing information.

## Model tiers

All three models classify the same 182 iWildCam classes. Input sizes below are the actual serving preprocessing sizes.

| Tier | Backbone | Input | Parameters | Validation accuracy | 3,556-image OOD holdout accuracy | Normalised cost |
|---|---|---:|---:|---:|---:|---:|
| Fast | MobileNetV3-Small | 224px | 1.70 M | 88.77% | 23.00% | 0.0367 |
| Balanced | ResNet-18 | 256px | 11.27 M | 97.77% | 34.28% | 0.1515 |
| Heavy | ConvNeXt-Base | 384px | 87.75 M | 96.77% | 52.45% | 1.0000 |

Sources: model parameters and GPU footprints are in [`router/model_benchmarks.json`](router/model_benchmarks.json); OOD tier accuracies are in [`reports/figures/tier_confusion/confusion_summary.csv`](reports/figures/tier_confusion/confusion_summary.csv); validation accuracies come from the checkpoint metadata.

Two accuracy contexts matter:

- **Validation accuracy** is in-distribution checkpoint validation accuracy.
- **OOD holdout accuracy** is the harder 3,556-image capped-per-class holdout used by the routing experiments.

The demo UI shows **49.8% / 58.1% / 75.6%** for Fast / Balanced / Heavy. Those are the full WILDS OOD test figures used in [`training/compute_macro_f1.py`](training/compute_macro_f1.py), not the capped 3,556-image holdout. The capped holdout is harder, so do not compare the two sets directly.

Costs are normalised so Heavy = 1.0. They are a resource proxy derived from GPU peak inference memory (70%) and parameter count (30%), not a cloud bill:

```text
cost(tier) = 0.7 * (tier_gpu_peak_mb / heavy_gpu_peak_mb)
           + 0.3 * (tier_params / heavy_params)
```

## Routing strategies

The gateway validates the strategy name against these 11 policies:

| Strategy | What it does |
|---|---|
| `always_fast` | Always route to Fast. |
| `always_heavy` | Always route to Heavy. |
| `round_robin` | Rotate Fast -> Balanced -> Heavy per request. |
| `rule_based` | Call Fast first; if Fast confidence is below 0.70, escalate to Heavy, otherwise keep Fast. |
| `ml_router` | Cascade router: call Fast for confidence, then use a trained ML router over image features, Fast confidence, and load stage. |
| `single_shot_router` | Trained ML router predicts a tier from image features and load stage, with no Fast pre-call. |
| `correctness_gate_router` | V2b gate: one CNN forward pass predicts `P(correct)` per tier, then applies the cost-aware score. |
| `correctness_gate_v3_router` | V3 gate: same idea with the last backbone block unfrozen and a dual-head architecture; only the correctness head is used for routing. |
| `correctness_gate_v3a_router` | V3a gate: the ablation winner with an unfrozen last block and a single correctness head. |
| `hybrid_gate` | Rule-based outside the Fast-confidence band `[0.60, 0.80]`; inside the band, the V2b gate decides. |
| `hybrid_dumb` | Same band as `hybrid_gate`, but always sends uncertain images to Heavy. This is the control. |

`ml_router`, `rule_based`, `hybrid_gate`, and `hybrid_dumb` trigger a Fast pre-call because they need `fast_confidence`. The gate variants and `single_shot_router` do not.

## How the correctness gate chooses a tier

The V2b gate is a frozen MobileNetV3-Small feature extractor with a small trainable head. It outputs one correctness probability per tier directly from the image:

```text
score(tier) = P(correct | image, tier) - lambda * normalised_cost(tier)
chosen_tier = argmax_tier score(tier)
```

The deployed values are:

```text
lambda = 0.20
cost(fast) = 0.0367
cost(balanced) = 0.1515
cost(heavy) = 1.0000
```

`lambda` is a policy choice, not a learned constant. The gateway code explicitly notes that `0.20` was tuned against the older cost landscape and has not been re-validated against the new iWildCam cost range, so the tradeoff is a known open tuning item.

V2b is the deployed demo gate. V3 and V3a are loaded alongside it for comparison. V3a had the best offline gate AUROC in the 2x2 ablation, but V2b remained the strongest adaptive strategy in the live OOD run below.

## Results

### Headline results

- **OOD tier accuracy:** Fast **23.00%**, Balanced **34.28%**, Heavy **52.45%** on the 3,556-image capped holdout (`n = 3,556` per tier).
- **V2b gate under live concurrent load:** **47.28%** accuracy, tier mix **8.1% Fast / 54.6% Balanced / 37.3% Heavy**, derived cost **0.459** (45.9% of always-Heavy), **923.7 ms** average latency, **2,346.1 ms** p95, **53.9 req/s**, `n = 1,618`, **0 errors**.
- **Always-Heavy baseline in the same run:** **52.86%** accuracy, cost **1.000**, **881.4 ms** average latency, **2,519.0 ms** p95, **60.5 req/s**, `n = 1,816`, **0 errors**.
- **Tradeoff:** V2b gave up **5.58 percentage points** of accuracy versus always-Heavy while using **54.1% less derived cost**. It was the highest-accuracy adaptive strategy in this run, but no strategy beat always-Heavy on accuracy.

Context: the live run exercised all 11 strategies over light, heavy, and burst phases on the OOD holdout. Faster strategies completed more requests in the fixed-duration phases, so `n` varies by strategy. All 11 strategies reported zero errors in this clean run.

### Live strategy comparison

All values below come from [`reports/figures/t_strategy_master.csv`](reports/figures/t_strategy_master.csv). Cost is **derived from the tier mix** using the normalised tier costs above; it is not a measured bill.

| Strategy | OOD accuracy | Fast / Balanced / Heavy | Derived cost | Avg latency | p95 latency | Throughput | n |
|---|---:|---:|---:|---:|---:|---:|---:|
| `always_fast` | 22.63% | 100.0 / 0.0 / 0.0 | 0.037 | 717.8 ms | 1,863.0 ms | 63.8 req/s | 1,913 |
| `always_heavy` | 52.86% | 0.0 / 0.0 / 100.0 | 1.000 | 881.4 ms | 2,519.0 ms | 60.5 req/s | 1,816 |
| `round_robin` | 36.56% | 33.4 / 33.4 / 33.3 | 0.396 | 807.5 ms | 2,140.2 ms | 63.4 req/s | 1,901 |
| `rule_based` | 42.90% | 35.1 / 0.0 / 64.9 | 0.662 | 1,348.5 ms | 3,668.9 ms | 42.0 req/s | 1,261 |
| `ml_router` | 40.27% | 34.3 / 41.9 / 23.8 | 0.314 | 2,603.5 ms | 6,913.5 ms | 22.4 req/s | 673 |
| `single_shot_router` | 41.35% | 29.9 / 44.9 / 25.2 | 0.331 | 828.1 ms | 2,065.8 ms | 59.7 req/s | 1,792 |
| **`correctness_gate_router` (V2b)** | **47.28%** | **8.1 / 54.6 / 37.3** | **0.459** | **923.7 ms** | **2,346.1 ms** | **53.9 req/s** | **1,618** |
| `correctness_gate_v3_router` | 44.50% | 7.3 / 61.5 / 31.2 | 0.408 | 920.0 ms | 2,286.4 ms | 53.0 req/s | 1,591 |
| `correctness_gate_v3a_router` | 44.00% | 10.6 / 54.6 / 34.8 | 0.435 | 932.9 ms | 2,298.7 ms | 53.0 req/s | 1,591 |
| `hybrid_gate` | 43.15% | 28.2 / 10.2 / 61.6 | 0.642 | 1,508.5 ms | 4,288.9 ms | 38.7 req/s | 1,161 |
| `hybrid_dumb` | 45.75% | 25.4 / 0.0 / 74.6 | 0.755 | 1,441.2 ms | 3,883.8 ms | 39.6 req/s | 1,187 |

Paired comparisons among the gate variants were not statistically significant in the available McNemar results: V3a vs `hybrid_dumb` `p = 0.801`, V3a vs V3 `p = 0.078`, V3 vs `hybrid_dumb` `p = 0.519` ([`t_mcnemar_summary.csv`](reports/figures/t_mcnemar_summary.csv)). Treat the live ranking as directional, not a leaderboard.

![OOD scoreboard](reports/figures/f5_ood_scoreboard.png)

*OOD scoreboard from the generated result figures.*

![Strategy accuracy versus cost](reports/figures/f2_strategies_dual_axis.png)

*Strategy accuracy and derived cost. The gate trades accuracy for cost rather than beating always-Heavy.*

![Latency versus load](reports/figures/f12_latency_vs_load.png)

*Latency versus load across the experiment phases.*

## Resilience

The gateway has a small resilience layer in [`serving/resilience.py`](serving/resilience.py):

| Mechanism | Behaviour |
|---|---|
| Circuit breaker | Per-tier, 5 consecutive failures -> `OPEN`; after 30 s -> `HALF_OPEN`; a successful probe closes it, a failed probe reopens it. |
| Bulkhead | Per-tier concurrency caps: Fast 100, Balanced 50, Heavy 25. Acquiring a slot times out after 5 s and is treated as tier-unavailable. |
| Fallback | Heavy -> Balanced -> Fast; Balanced -> Fast; Fast is terminal (fail fast). |
| Fault injection | `FAULT_INJECTION="tier:rate"` injects deterministic failures, for example `heavy:1.0`. |

Resilience was tested under **one fault condition**: 100% of Heavy calls were fault-injected (`heavy:1.0`) while using the V3 gate. In that run:

- **599** requests, **136** fallbacks, **0** errors.
- Accuracy was **38.06%** versus **44.50%** for the clean V3 run, a **6.44 percentage point** drop.
- The fallback chain absorbed the total Heavy outage without request errors.

This validates the breaker/fallback path for a total single-tier outage. It does not establish behaviour under intermittent fault rates, multi-tier failures, or bulkhead saturation; the code supports those cases, but the reported result covers only the condition above. Evidence: [`router/chaos_partial_summary.csv`](router/chaos_partial_summary.csv).

![Breaker timeline](reports/figures/f6_breaker_timeline.png)

*Breaker state during the chaos run.*

![Fallback accuracy drop](reports/figures/f7_fallback_drop.png)

*Accuracy cost of losing Heavy and falling back to cheaper tiers.*

## Monitoring

Prometheus scrapes all four services every 5 seconds ([`monitoring/prometheus.yml`](monitoring/prometheus.yml)). Grafana is provisioned with a dashboard that includes:

- Routing decisions per tier by strategy.
- Heavy share by strategy.
- Gateway p95 latency by strategy.
- Fallbacks and breaker state.
- Request rate per tier.
- Inference p95 latency per tier.
- Average prediction confidence per tier.
- Predictions by tier and by class.
- HTTP request p95.

Open:

- Grafana: <http://localhost:3000> (default login `admin` / `admin`).
- Prometheus: <http://localhost:9090>.
- Gateway API docs: <http://localhost:8000/docs>.

Gateway metrics include `routing_decisions_total`, `gateway_latency_ms`, `breaker_transitions_total`, `breaker_state`, and `fallback_total`.

## Dataset and evaluation

InferPilot uses **iWildCam**, distributed through **WILDS** ([dataset page](https://wilds.stanford.edu/datasets/); Koh et al., ICML 2021). The task has **182 classes** of camera-trap animals and empty frames.

The reported routing evaluation uses a **3,556-image capped-per-class holdout** derived from iWildCam. The full WILDS OOD test split has 42,791 images and is referenced by the evaluation script, but the headline tables in this README use the 3,556-image capped holdout.

The raw images and tier checkpoints are intentionally **not tracked in Git**. The small gate checkpoints and trained router pickles are tracked. See [`START_GUIDE.md`](START_GUIDE.md) for the expected checkpoint and holdout layout.

## Demo

The browser demo is [`demo/app_v4.py`](demo/app_v4.py), a standard-library `ThreadingHTTPServer` app. It does not need Flask or any extra web framework. It calls the gateway and shows:

- A filmstrip of hand-picked holdout images.
- Side-by-side predictions from different strategies.
- The tier chosen by the V2b gate.
- Derived cost, latency, and the routing trace.
- A session log comparing policies.

The six demo images are hand-picked to show contrasts such as “Fast is wrong, the gate escalates to Heavy” and “Fast is correct, so the gate stays cheap.” They are illustrative, not a representative sample. The demo itself says this in its session log.

## Quick start

These steps target **Windows 10/11 with Docker Desktop, WSL 2, and an NVIDIA GPU**. The Docker commands are the same on Linux. See [`START_GUIDE.md`](START_GUIDE.md) for the full Windows walkthrough and troubleshooting.

### 1. Clone

```powershell
git clone https://github.com/Shital-P276/inferpilot.git
cd inferpilot
```

### 2. Add the large artifacts

The tier weights and demo images are not committed. Place the provided archives in the repository root:

```text
inferpilot_checkpoints_iwildcam-20260902T140512Z-1-001.zip
iwildcam_final_holdout_subset.zip
```

Extract them from the repository root:

```powershell
Expand-Archive -Path .\inferpilot_checkpoints_iwildcam-20260902T140512Z-1-001.zip -DestinationPath .\training\checkpoints -Force
Copy-Item .\training\checkpoints\inferpilot_checkpoints_iwildcam\*_best.pt .\training\checkpoints\ -Force
Remove-Item .\training\checkpoints\inferpilot_checkpoints_iwildcam -Recurse -Force

Expand-Archive -Path .\iwildcam_final_holdout_subset.zip -DestinationPath .\data\iwildcam_final_holdout_subset -Force
```

Confirm the tier checkpoints and image count:

```powershell
Get-ChildItem .\training\checkpoints\iwildcam_*_best.pt | Select-Object Name,Length
(Get-ChildItem .\data\iwildcam_final_holdout_subset\images\*.jpg).Count
```

The image count should be **3556**. The three tier checkpoints should be:

```text
iwildcam_fast_mobilenetv3small_best.pt
iwildcam_balanced_resnet18_best.pt
iwildcam_heavy_convnextbase_best.pt
```

### 3. Start the stack

```powershell
docker compose up --build -d
```

The first build downloads PyTorch/CUDA dependencies and can take 10-30 minutes. Check status and logs:

```powershell
docker compose ps
docker compose logs -f gateway
```

Verify the gateway:

```powershell
Invoke-RestMethod http://localhost:8000/health
```

### 4. Open the demo

Keep the stack running and use a second PowerShell window:

```powershell
py -3 demo\app_v4.py
```

On systems without the `py` launcher:

```powershell
python demo\app_v4.py
```

The demo opens at <http://localhost:5000>. You can also double-click [`demo/START_DEMO_V4.bat`](demo/START_DEMO_V4.bat).

### 5. Stop

```powershell
docker compose down
```

Add `-v` to remove Prometheus/Grafana volumes as well:

```powershell
docker compose down -v
```

## API examples

Route one image through the V2b gate:

```bash
curl -X POST "http://localhost:8000/route?strategy=correctness_gate_router" \
  -F "file=@data/iwildcam_final_holdout_subset/images/37511.jpg"
```

Compare with always-Heavy:

```bash
curl -X POST "http://localhost:8000/route?strategy=always_heavy" \
  -F "file=@data/iwildcam_final_holdout_subset/images/37511.jpg"
```

If `strategy` is omitted, the FastAPI endpoint's default is `ml_router`; pass the policy explicitly for reproducible comparisons.

Health and metrics:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/metrics
```

## Repository layout

```text
serving/       FastAPI tier services, gateway, resilience layer
training/      Model builders, training/eval scripts, checkpoints (weights ignored)
router/        Gate bundles, ML routers, experiment CSVs, utility labels
monitoring/    Prometheus config, Grafana provisioning, k6 load tests
demo/          Standard-library browser demo and Windows launchers
reports/       Result figures, tier confusion, strategy and McNemar CSVs
data/          iWildCam holdout (ignored; not committed)
```

## Tech stack

- **Python 3.11** in the Docker image.
- **PyTorch / torchvision** for the tier and gate models.
- **FastAPI / Uvicorn** for the gateway and tier services.
- **scikit-learn** for the ML routers.
- **Pillow / OpenCV** for image loading and request features.
- **Docker Compose** with an NVIDIA CUDA runtime image.
- **Prometheus / Grafana** for metrics and dashboards.
- **k6** for load tests under [`monitoring/`](monitoring).

## Limitations

- The reported OOD accuracy is low because the capped holdout is out-of-distribution and class-capped. It is not a claim of production accuracy.
- The live 11-strategy comparison is a **single run** over fixed 30-second light/heavy/burst phases. `n` varies by strategy, and no confidence intervals are reported for the live table.
- No strategy beats always-Heavy on OOD accuracy. The V2b gate is a cost/accuracy tradeoff, not a free accuracy win.
- `lambda = 0.20` is a hand-set policy value. The gateway source explicitly flags that it was tuned on the old cost landscape and needs re-sweeping for the current iWildCam costs.
- Derived cost is a normalised resource proxy from GPU peak memory and parameter count. It is **not** a cloud provider bill or a measured dollar cost.
- Resilience is demonstrated for one total single-tier outage (`heavy:1.0`). Intermittent fault rates, multi-tier faults, and bulkhead saturation are not covered by the reported result.
- The demo's hand-picked images and session counters are illustrative, not a benchmark. Use the full holdout CSVs for measurements.
- There is no licence file in this repository. Do not assume a licence for the code, models, or dataset; check with the project owner and the iWildCam/WILDS terms before redistribution.

## References

- iWildCam/WILDS dataset: <https://wilds.stanford.edu/datasets/>
- Koh et al., “WILDS: A Benchmark of in-the-Wild Distribution Shifts,” ICML 2021.
- FastAPI: <https://fastapi.tiangolo.com/>
- Prometheus: <https://prometheus.io/>
- Grafana: <https://grafana.com/>

## Acknowledgements

Dataset credit: **iWildCam**, as distributed by **WILDS**. The 3,556-image capped holdout and all reported routing results are derived from that data; raw images are not committed to this repository.
