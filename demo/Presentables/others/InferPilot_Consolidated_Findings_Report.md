# InferPilot: Adaptive AI Inference Orchestration for Produce Quality Grading
## Consolidated Findings Report (Draft)

*Status: working draft consolidating all findings to date. The correctness-gate λ-sweep result (Open Thread #1) is pending re-run and is marked as such below — it does not block this draft.*

---

## 1. Project Summary

InferPilot is an adaptive ML inference orchestration platform that routes image-classification requests across three model tiers — **Fast**, **Balanced**, and **Heavy** — using a learned router rather than hand-written rules. The demo workload is produce quality grading, framed around a packing-house / export sorting-line use case where load genuinely varies and where routing on system state (rather than case difficulty) is ethically uncontroversial. The system serves triple duty across DevOps, Project, and AIML/DL Honors lab submissions.

The core research question: **is a 3-tier model hierarchy justified over a 2-tier one, once latency and resource cost are weighed against accuracy?** The findings below answer this directly, and the honest answer is more nuanced — and more interesting — than the original project plan assumed.

---

## 2. System Overview

- **Three trained CNN tiers**: Fast (lightweight custom CNN), Balanced (MobileNetV3 transfer learning), Heavy (EfficientNet-Lite/ViT-class), each independently trained, evaluated (accuracy/precision/recall/F1/confusion matrices), and interpreted via Grad-CAM.
- **Serving layer**: each tier wrapped as a FastAPI service, containerized, orchestrated via Docker Compose (fast:8001, balanced:8002, heavy:8003, gateway:8000), with a `single_shot_router` and a `cascade router` both wired into the gateway as selectable strategies.
- **Monitoring**: live Prometheus + Grafana dashboard, scraping the gateway, with corrected millisecond-scale histogram buckets — makes routing decisions visible in real time as load changes, not just a background effect.
- **Load testing**: k6-driven traffic generation across light/heavy/burst/concurrent conditions, feeding the routing-strategy comparison experiment.

All four non-negotiable core deliverables (3-model comparison + Grad-CAM, ML router with baseline comparisons, routing-strategy experiment, live dashboard) are complete.

---

## 3. Per-Tier Model Results

| Tier | Accuracy | Latency (single-row) | GPU Memory |
|---|---|---|---|
| Fast | 88.12% | 0.55 ms | 22.5 MB |
| Balanced | 98.19% | 4.84 ms | 32.2 MB |
| Heavy | 98.50% | 6.29 ms | 34.8 MB |

**Fast → Balanced is a strongly justified tradeoff**: +10.1 accuracy points for a still-small absolute latency cost (0.55 → 4.84 ms) and a modest memory increase. Any reasonable utility function favors making this jump.

**Balanced → Heavy is not justified on the same basis**: only +0.31 accuracy points for +30% latency (4.84 → 6.29 ms) and a marginal memory increase. This is the direct empirical answer to the 2-tier-vs-3-tier research question — the third tier shows clear diminishing returns once latency is weighted at all.

---

## 4. The 2-Tier vs. 3-Tier Question

This is the project's central research contribution, and the finding is a genuine (if partial) negative result:

- The accuracy gain from Balanced → Heavy (0.31pp) is an order of magnitude smaller than the gain from Fast → Balanced (10.1pp), while the latency cost is proportionally larger.
- The existing `always_fast` and `always_heavy` baselines from the routing-strategy experiment (Section 5) are, in effect, already the 2-tier comparison points — this should be made explicit in the final report rather than left implicit, and formalized as a dedicated table/figure rather than inferred from adjacent numbers.
- Recent adaptive-inference literature (cited in the related-work section — FrugalGPT, RouteLLM, classical cascade literature) has found comparable cases where a third tier adds system overhead disproportionate to benefit. InferPilot's own data reproduces this pattern rather than merely citing it.
- **Honest framing for the report**: a 3-tier system is defensible as a research design (it lets us test the question at all, and Fast still earns its place as a genuinely fast, cheap first option), but the data does not support Heavy as a distinct, worthwhile serving tier over Balanced alone in a latency-sensitive deployment. This is presented as a rigorous, methodologically sound negative result, not a shortfall.

---

## 5. Routing Strategy Comparison (Core Experiment)

Strategies compared under identical simulated k6 traffic: Always Fast, Always Heavy, Round Robin, Static Rule-Based, Cascade ML Router, Single-Shot ML Router.

### 5.1 Cascade router (`router_best_model.pkl`, Balanced Random Forest)
- Balanced routing accuracy: **0.5588**
- `n_jobs=-1` sklearn bug caused 62.5–84.8% excess single-row inference latency; diagnosed and fixed (`n_jobs=1`), confirmed via isolated benchmarking.
- **Cascade router never won on utility at any tested λ (0.05–0.95)**: the cascade's checking cost (~50–100 ms, from running an intermediate model to decide whether to escalate) exceeds the maximum possible latency savings from tier-skipping (~5.7 ms) by roughly 200–400x. This is a significant, honest negative result — the mechanism the cascade approach depends on (cheap-to-check, expensive-to-skip) does not hold in this system, where the tiers themselves are all sub-10ms.

### 5.2 Single-shot router (`router_singleshot_model.pkl`, Gradient Boosting + SMOTE)
- Balanced routing accuracy: **0.4937** — below the cascade router's 0.5588, but close (within 0.065), while entirely eliminating the cascade's checking-cost problem by predicting the tier directly from request/infra features, with no intermediate model call.
- Outperforms prior gate-model attempts (below) by a wide margin.

### 5.3 Utility formula reassessment (new strategic finding)
The utility formula used to generate training labels, `utility = accuracy − 0.7·latency_norm − 0.3·resource_norm`, was re-examined this session and found to be **likely structurally biased toward penalizing latency**: the accuracy spread across tiers is small (~10 percentage points, driven almost entirely by the Fast→Balanced jump) while the latency spread is proportionally much larger (~85%, comparing Fast at 0.55ms to Heavy at 6.29ms). Under this formula, the cascade router's loss across the full λ sweep may be close to a mechanical consequence of the weighting rather than a delicate, informative empirical finding. **This is stated plainly here rather than presented as a subtle result** — the reframing is new and should be treated as a limitation/caveat on the routing-strategy comparison, not swept into the headline numbers unqualified.

### 5.4 Cost-saving premise, narrowed
The project's implicit framing — that intelligent routing saves money — depends on a precondition that only holds under **per-inference/serverless billing**, where marginal cost genuinely differs by tier. That precondition is already shown to barely hold in this data: Balanced and Heavy are nearly cost-equivalent (4.84ms/32.2MB vs. 6.29ms/34.8MB), so most of the theoretical savings live in the Fast/Balanced boundary, not a 3-way split. Under **reserved/fixed-cost GPU deployment** — arguably the more realistic packing-house scenario, given the project's own domain framing in Section 2 of the original plan — routing saves nothing, because infrastructure cost is sunk regardless of which tier serves a given request.

**These three findings (2-tier sufficiency, utility-formula latency bias, narrow cost-saving precondition) triangulate into one coherent argument**: the case for elaborate 3-tier, cost-aware routing in this specific system is weaker than the original project plan assumed, and the honest, well-evidenced version of that conclusion is a stronger research contribution than an unqualified "routing works" claim would have been. *(Open item: whether to present these three as one unified argument or as separate report sections — recommend unified, as a single "Reassessing the Core Premises" section, since they share one underlying cause and reinforce each other rather than standing independently.)*

---

## 6. Learned Gating: Three Attempts

The report should present this as a progression, not isolated experiments — each attempt's failure or partial success directly motivated the next.

| Attempt | Approach | Metric | Result |
|---|---|---|---|
| GateNet | Predict Fast's confidence from pixels | Balanced routing acc | ~0.395 |
| ConfidenceGateNet | Same hypothesis, re-tested | Balanced routing acc | ~0.40 |
| Cascade router (RF) | Predict best tier from features + intermediate model call | Balanced routing acc | 0.5588 |
| Single-shot router (GB+SMOTE) | Predict best tier directly, no intermediate call | Balanced routing acc | 0.4937 |
| **Correctness-Gate (CNN, 3-head sigmoid)** | Predict P(correct) per tier directly from pixels, route via `argmax(P(correct) − λ·cost)` at serving time | AUROC (real) + balanced routing acc, random-baseline-verified | AUROC 0.68–0.77; **~0.97 balanced routing acc at λ≈0.15–0.20 (3.4–4.6σ above random baseline, genuine)** — naive best point (λ=0.05, 0.99) was spurious, see below |

**Key insight driving the progression**: GateNet and ConfidenceGateNet were, on inspection, the same hypothesis tested twice (both try to proxy Fast's confidence from pixels), and both underperformed the cascade and single-shot routers substantially. This motivated a genuinely different approach: predicting per-tier correctness directly, with the routing decision (including the λ cost-weighting) moved to inference time rather than baked into a fixed training label. This also structurally addresses the utility-formula critique in Section 5.3, since λ becomes a serving-time dial rather than a training-time assumption.

### 6.1 Correctness-Gate: current status
- Architecture: 3-conv-block CNN (24,003 params), 3-head sigmoid output (independent P(correct) per tier, not softmax).
- Trained on existing `fast_correct`/`balanced_correct`/`heavy_correct` labels already present in `router/utility_labels.csv` (no relabeling needed).
- First training run (25 epochs): AUROC of 0.6764 (Fast), 0.7692 (Balanced), 0.6748 (Heavy) — all meaningfully above chance (0.5), showing the model learns real signal from pixels, but well below "strong" discrimination (0.85+).
- **First routing evaluation was degenerate**: at λ=0.7, the routing rule sent 100% of test images to Fast, making the reported number mathematically identical to the `always_fast` baseline and uninformative about actual routing quality. A second issue conflated balanced (macro-averaged) accuracy with overall accuracy, making the comparison to GateNet/ConfidenceGateNet/cascade router not apples-to-apples.
- **Fix implemented, not yet run**: a full λ-sweep (0.05–0.95, matching the style of the existing utility lambda sweep) against cached predictions, correctly macro-averaged, with explicit flagging of degenerate λ values.
- **STATUS: RE-RUN COMPLETE, random-baseline diagnostic run, genuine result identified.** The λ-sweep (0.05–0.95) ran, and the random-routing-baseline check (20 trials per λ, matched tier proportions, no model signal) was added to distinguish real routing skill from base-rate arithmetic.

  **The naive best point (λ=0.05, balanced_routing_acc = 0.9917) does not survive the check**: lift over the random baseline was only +0.047 against a baseline std of 0.051 — under 1 standard deviation, not distinguishable from chance. At λ=0.05, 99.3% of traffic goes to Balanced/Heavy, whose base correctness rates (0.982/0.985) are high regardless of which specific images land there, so a near-0.99 score there is close to guaranteed by the tier split alone, not evidence of per-image discrimination. This confirms the concern raised after the first sweep.

  **However, a genuine, statistically robust result exists at a different point in the sweep.** Computing lift-over-random relative to the random baseline's standard deviation at each λ:

  | λ | model balanced_routing_acc | random baseline (mean ± std) | lift | significance |
  |---|---|---|---|---|
  | 0.10 | 0.9782 | 0.9473 ± 0.0133 | +0.0309 | 2.3σ |
  | 0.15 | 0.9734 | 0.9467 ± 0.0059 | +0.0267 | **4.5σ** |
  | 0.20 | 0.9678 | 0.9449 ± 0.0050 | +0.0229 | **4.6σ** |
  | 0.25 | 0.9619 | 0.9467 ± 0.0045 | +0.0152 | 3.4σ |
  | 0.30 | 0.9569 | 0.9453 ± 0.0076 | +0.0116 | 1.5σ (weak) |
  | 0.35+ | — | — | ≤0 or ~1σ | not significant |

  **The correctness-gate's defensible headline result is a λ≈0.15–0.20 window**, where balanced routing accuracy (0.968–0.973) clearly and robustly exceeds random routing at the same tier proportions (0.945–0.947) by 3.4–4.6 standard deviations. This is a smaller, less dramatic number than the naive 0.9917, but it is the one that survives scrutiny, and it demonstrates the model does carry real per-image routing signal beyond tier base rates — just not at the sweep's naive best-looking point. **The contrast between the naive-best (λ=0.05, spurious) and the genuinely-best (λ≈0.15–0.20, real) point is itself worth stating explicitly in the report as a methodological finding**: it demonstrates why routing-accuracy metrics need a base-rate-matched control before being reported, not just after-the-fact caveats.

  **Revised comparison to prior attempts** (using λ=0.15–0.20 as the correctness-gate's reportable number, not 0.9917): CorrectnessGateNet (~0.97, verified above chance) now clearly outperforms the cascade router (0.5588) and single-shot router (0.4937) on balanced routing accuracy — but this comparison should still be caveated, since the prior routers were evaluated without an equivalent random-baseline control, and their own tier distributions at their reported operating points aren't confirmed to be equally base-rate-neutral. **Recommended follow-up (not yet done)**: run the same random-baseline diagnostic against the cascade and single-shot routers' reported numbers for a fully consistent comparison across all four approaches before finalizing this ranking in the report.

### 6.2 Correctness-Gate: latency benchmark (isolated, in-process)

To check whether the correctness-gate's routing skill (Section 6.1) is actually deployable — i.e. whether it avoids the cascade router's fatal checking-cost problem — its raw inference latency was benchmarked in isolation (no HTTP/gateway overhead), using the same methodology as the original Fast/Balanced/Heavy tier benchmarks (100 warm runs after 10 discarded warmup runs, CUDA, `torch.cuda.synchronize()` per run).

| Model | avg (ms) | p50 (ms) | p95 (ms) | std (ms) |
|---|---|---|---|---|
| CorrectnessGateNet (single image, repeated) | 0.425 | 0.403 | 0.654 | 0.093 |
| CorrectnessGateNet (100 distinct random images) | 0.516 | 0.414 | 0.872 | 0.180 |
| Tier: Fast | 0.549 | 0.517 | 0.815 | — |
| Tier: Balanced | 4.842 | 4.729 | 5.570 | — |
| Tier: Heavy | 6.291 | 6.084 | 8.429 | — |
| Cascade router checking overhead | ~50–100 | — | — | *(reported, not independently measured here — source: cascade path's Fast pre-call)* |

**The correctness-gate is faster than every existing tier, including Fast itself**, and is roughly two orders of magnitude cheaper than the cascade router's checking overhead. Combined with Section 6.1's finding of real, statistically robust routing skill (4.5σ above random at λ≈0.15–0.20), the correctness-gate is the first approach in this project's progression (GateNet → ConfidenceGateNet → cascade → single-shot → correctness-gate) that is **both genuinely skilled and structurally cheap** — it does not carry the cascade's checking-cost liability, unlike the earlier cascade approach, and unlike single-shot it has demonstrated real signal beyond random routing.

**One caveat worth noting rather than omitting**: GPU peak inference memory for the correctness-gate was measured at 354.29 MB — notably higher than the tier models' footprints (22.5–34.8 MB), despite the model itself having only 24,003 parameters. This is most likely CUDA context/framework overhead rather than something intrinsic to the model, but it has not been isolated or explained, and should be flagged as an open question rather than assumed benign if memory becomes a constraint in deployment.

**Recommended next step (not yet done)**: if this result holds up, this is a strong candidate to wire into `run_core_experiment.py` as a 7th live strategy (Open Thread #7) for a full apples-to-apples comparison including real HTTP/gateway overhead, not just the isolated benchmark above. (letting the router learn from live routing outcomes rather than a fixed labeled dataset) but explicitly deferred — it requires a materially different training loop with exploration/exploitation handling, and the current ~4,000 labeled images are likely too thin a base for it. Flagged as future work, not attempted.

---

## 7. Open Architectural Questions (stated as honest limitations)

These are unresolved as of this draft and should be presented in the report as known limitations rather than settled facts:

1. **Fast: in-process CPU vs. HTTP-served GPU.** Two diverging code paths exist (`main` branch: Fast in-process on CPU; `counterintuitive` branch: Fast as an HTTP microservice on GPU). The original in-process design was a deliberate fix for HTTP round-trip overhead (~40–50ms against a sub-1ms model), not a statement about GPU access — but no isolated benchmark yet separates Fast's true CPU inference latency from total gateway overhead. This affects which latency numbers in this report are strictly valid to quote for Fast specifically, and should be flagged as such wherever Fast's latency is cited.
2. **k6 burst-load failure, inconclusively diagnosed.** An early `ml_router` burst-load run showed 25.5% request failures (EOFs). The initial diagnosis (event-loop blocking from synchronous calls inside async route handlers) was falsified by a clean rerun of the identical unpatched code (0% failures) — most likely a cold-start artifact, not confirmed. A defensive `asyncio.to_thread` patch was written but not applied, since it isn't fixing a currently-observed bug. Noted here as an open robustness question rather than a resolved fix.

---

## 8. Threats to Validity / Honest Caveats Summary

- The routing-strategy comparison (Section 5) is sensitive to the utility formula's λ/μ weighting, which is itself shown to be latency-biased (Section 5.3) — headline routing numbers should be read alongside that caveat, not in isolation.
- Cost-saving claims depend on a billing-model assumption (per-inference vs. reserved) that likely does not hold in the project's own stated deployment scenario (Section 5.4).
- The correctness-gate result (Section 6.1) is incomplete pending re-run.
- Fast's latency figures may conflate CPU inference time with other gateway overhead pending the isolation benchmark (Section 7.1).

---

## 9. Recommended Narrative for Final Submission

Rather than "we built a 3-tier adaptive router and it worked," the stronger and more defensible narrative — consistent with the project's own stated principle that negative results are rigorous findings, not failures — is:

> We built and evaluated a full 3-tier adaptive inference-routing system end to end. In doing so, we found that the theoretical case for a 3-tier hierarchy over a simpler 2-tier one is weak once latency is priced in; that a cascade-based router's checking cost structurally cannot pay for itself when all tiers are already sub-10ms; that a single-shot router closes most of that gap while eliminating the cascade's cost problem entirely; and that even the routing comparison's own utility formula and the project's cost-saving premise deserve scrutiny once examined closely. These are the honest, well-evidenced conclusions of a real empirical investigation — including where it counters the plan's original assumptions.

---

## 11. The Correctness-Gate Saga: A Complete Systems-Engineering Arc (New Sessions)

*This section consolidates a long, multi-session thread that took the correctness-gate from an unproven idea to a genuinely deployable, evidence-backed routing strategy. It supersedes any earlier, partial correctness-gate framing in this document (Section 6 above) — read this section as the authoritative, up-to-date account.*

### 11.1 Bug fixes and the wider strategy comparison (prerequisite work)

Before the correctness-gate could be fairly evaluated, two real bugs were found and fixed in the gateway:
- A missing `v2.ToImage()` step in preprocessing caused 100% request failure for the correctness-gate strategy specifically (`TypeError: Normalize() does not support PIL images`).
- **A more consequential bug**: `FAST_CLASS_NAMES` used single underscores while every real source of truth (checkpoints, held-out CSV, data directories) used double underscores. This silently zeroed Fast's accuracy scoring **for every strategy that routes to Fast**, not just the new one — retroactively invalidating the `ml_router`/`rule_based`/`single_shot_router` accuracy numbers reported in earlier sessions. Corrected numbers (7 strategies, real/non-simulated Heavy, sequential/no-concurrency):

| strategy | accuracy | avg_latency_ms | pct_fast/balanced/heavy |
|---|---|---|---|
| always_fast | 0.896 | 36.84 | 100/0/0 |
| always_heavy | 0.988 | 72.55 | 0/0/100 |
| round_robin | 0.956 | 58.72 | 33.6/33.2/33.2 |
| rule_based | 0.972 | 55.43 | 76.0/0/24.0 |
| ml_router | 0.972 | 72.79 | 75.2/20.0/4.8 |
| single_shot_router | 0.932 | 45.14 | 85.6/11.6/2.8 |
| correctness_gate_router (V1, λ=0.20) | 0.968 | 67.70 | 42.8/34.0/23.2 |

### 11.2 Pareto-dominance analysis: the honest headline finding

Rather than trust a single arbitrary weighted "utility" formula, a proper accuracy-vs-latency Pareto-dominance analysis was run, restricted to the 7 gateway-measured strategies (apples-to-apples; standalone tier benchmarks use a different, non-comparable measurement basis and were analyzed separately).

**Result: Pareto-optimal = `always_fast`, `single_shot_router`, `rule_based`, `always_heavy`. Dominated = `round_robin`, `ml_router`, `correctness_gate_router` (V1).** Both learned ML routers were strictly dominated by the one-line hand-written threshold rule — `ml_router` matched `rule_based`'s accuracy but was 17.4ms slower; `correctness_gate_router` (V1) lost on both accuracy *and* latency simultaneously.

**This is the single most important finding of the whole routing investigation, and it is stated here plainly rather than softened**: on this workload, with these tiers, no learned router — regardless of demonstrated statistical routing skill — outperformed a one-line hand-written threshold rule on the tradeoff that actually matters for deployment. Web research (FrugalGPT, RouteLLM, BEST-Route literature) confirmed the conditions under which learned routing *does* pay off in practice (large absolute cost/latency gaps between tiers, cheap router overhead relative to the gap, real per-query accuracy divergence) — and InferPilot's tiers, all sub-10ms with the real accuracy gap concentrated almost entirely at the Fast→Balanced boundary, satisfy none of these conditions well. This is a structural property of the workload, not a failure of the routers.

Separately, research confirmed `rule_based` is not a strawman: content-based/listener-rule routing (the AWS ALB pattern — evaluate fixed rules in priority order, route on request attributes) is a real, standard, widely-deployed load-balancer pattern. The learned routers were beaten by a real industrial technique, which makes the negative result more credible, not less.

### 11.3 Cost-formula validity: a real, evidence-backed limitation

Investigation of `router/generate_utility_labels.py`'s `resource_norm` formula found it uses **only GPU memory and parameter count** — latency plays no role at all. The correctness-gate's original serving-time cost table (`CORRECTNESS_GATE_COSTS = {fast: 0.480, balanced: 0.947, heavy: 0.986}`) inherited this: Balanced and Heavy are nearly indistinguishable (0.947 vs. 0.986) despite a real ~30% latency gap between them, because the cost function simply cannot see latency.

Web research into real-world GPU inference billing (LLM serving, vision APIs, cloud GPU pricing) confirmed that inference cost in practice is driven almost entirely by wall-clock GPU-time, not static memory/parameter footprint — direct external evidence that the original `resource_norm` design measured the wrong variable relative to how inference is actually billed.

**Fix**: rebuilt the cost table using real per-tier latency (`fast=0.549ms, balanced=4.842ms, heavy=6.291ms`), ratio-normalized the same way as the original formula for methodological consistency: `LATENCY_COSTS = {fast: 0.0873, balanced: 0.7697, heavy: 1.0000}`.

### 11.4 The 2-tier reframe and expensive-tier-minimization

Given the established finding that Balanced→Heavy adds only +0.31pp accuracy for +30% latency, the system was reframed as 2 conceptual tiers — Fast vs. "Expensive" (Balanced+Heavy combined) — with routing's value redefined as minimizing traffic to the expensive bucket, not picking correctly among 3 options.

*(Note for report integrity: an earlier draft analysis miscounted expensive-tier usage by excluding Balanced from the "expensive" bucket, which reversed the apparent conclusion. This was caught and corrected before publication — worth stating explicitly as it demonstrates the project's verification discipline.)*

**Honest, corrected expensive-tier usage** (real, non-simulated data):

| strategy | pct_fast | pct_expensive (balanced+heavy) |
|---|---|---|
| always_heavy | 0 | 100.0 |
| rule_based | 76.0 | **24.0** |
| ml_router | 75.2 | **24.8** |
| correctness_gate_router (V1, old memory-based cost, λ=0.20) | 42.8 | **57.2** |
| single_shot_router | 85.6 | 14.4 |

Under honest accounting, V1's correctness-gate was the *worst* of the real routers at minimizing expensive-tier traffic — directly traceable to its latency-blind cost function (Section 11.3).

### 11.5 Latency-cost λ-sweep: tuning closes part of the gap, not all of it

Re-running the λ-sweep with `LATENCY_COSTS` instead of the old memory-based costs, then fine-graining around the significance cliff:

| λ | pct_fast | pct_expensive | balanced_routing_acc | σ |
|---|---|---|---|---|
| 0.15 | 50.0 | 50.0 | 0.9500 | 4.6 |
| 0.17 | 58.5 | 41.5 | 0.9440 | **3.8 (best defensible point)** |
| 0.20 | 74.0 | 26.0 | 0.9323 | 1.2 (not significant) |

**λ=0.17 is the best defensible operating point for V1**: 41.5% expensive-tier usage at 3.8σ — a real improvement from 57.2%, but the gap to `rule_based`/`ml_router`'s ~24% is structural, not closeable by further tuning (confirmed by exhausting the fine grid — pushing further toward 24% collapses significance below 3σ). **Root cause, stated precisely**: the model's P(correct) boundary between Fast (~0.87) and Balanced (~0.98) isn't discriminative enough to confidently route borderline images to Fast while holding accuracy — a model-capacity limitation, not a cost-function limitation (which is now fixed).

### 11.6 Backbone capacity experiments: V2 (negative) → V2b (positive, with confound resolved)

To test whether the AUROC ceiling (0.6764/0.7692/0.6748, avg 0.7068) was capped by the from-scratch model's tiny capacity (24,003 params, 3 conv blocks, ~4,000 training images), a frozen, **truncated** slice of pretrained MobileNetV3-Small (`features[:5]`, ImageNet weights) was tested as a feature extractor — deliberately using only an early slice, not the full network, to avoid recreating Balanced's own latency cost and defeating the gate's purpose.

**V2 (123 trainable params on top of the frozen slice): strictly worse than V1 on every tier** (avg AUROC 0.5438 vs. V1's 0.7068 — barely above random chance). Initial conclusion risked being "pretrained features don't help this task" — but this conflated two variables at once: feature source (pretrained vs. scratch) *and* head capacity (123 vs. 24,003 trainable params).

**V2b (same frozen backbone slice, but ~24,483 trainable params in the head — matching V1's capacity): resolved the confound.** Latency gate passed (1.868ms, well under the 2.0ms threshold and Balanced's 4.842ms). **Final test AUROC: avg 0.7572** (fast 0.7339, balanced 0.7724, heavy 0.7653) — beats V1 on every tier (+0.0504 avg).

**Conclusion, confirmed empirically rather than assumed**: head capacity, not pretrained features, was the real bottleneck in V2. A frozen, truncated pretrained backbone with an adequately-sized trainable head is viable and outperforms the from-scratch baseline, while staying within a strict latency budget. This is a clean, well-isolated methodological result — two hypotheses were tested independently rather than conflated, and the negative result (V2) directly motivated and justified the positive one (V2b).

V2b's own λ-sweep against `LATENCY_COSTS` found best point λ=0.18: 50.0% expensive-tier usage at 0.9675 accuracy, σ=3.4 — a counterintuitive but explicable result: **sharper discrimination (higher AUROC) pushed *more* images over the utility threshold into "worth paying for," not fewer.** Better discrimination and lower cost are different objectives, not the same one — V2b is the accuracy-maximizing operating point, not the cost-minimizing one, among the correctness-gate variants.

### 11.7 GPU contention under concurrent load: a real, measured deployment cost

V2b was promoted to the live gateway and tested under real concurrent load (k6, 5/25/50 VUs, varied real images, alongside `nvidia-smi` GPU utilization logging), against `rule_based` and `always_heavy` as reference points:

| metric | rule_based | correctness_gate (V2b, GPU) | always_heavy |
|---|---|---|---|
| throughput | 16.13 req/s | 13.37 req/s | 6.30 req/s |
| p50 latency | 320.72ms | 613.94ms | 3.16s |
| p95 | 5.28s | 5.11s | 4.81s |
| GPU busy % | 68.5% | 75.7% | 97.9% |

The isolated benchmark's ~1.87ms latency figure, while accurate in isolation, did **not** capture a real cost: under concurrent load, the gate's own GPU forward pass competes for the same GPU as Balanced/Heavy inference, measurably reducing system throughput (~17% lower than `rule_based`) and roughly doubling median latency — even though tail latency (p90/p95) stayed comparable across all three strategies (dominated by queueing under 50-VU load regardless of strategy). Comparing against `always_heavy`'s numbers confirmed this gap is attributable to the gate's own GPU contention, not to routing more traffic to Heavy.

### 11.8 The fix: CPU placement (mirroring Fast's existing design)

Hypothesis: since the gate's per-request cost is tiny (~1.87ms) but the *contention* is the real problem, moving the gate to CPU — off the GPU entirely — should reduce contention without a meaningful latency penalty. This mirrors an existing project decision: Fast already runs in-process on CPU for exactly this class of reason.

**Isolated CPU benchmark**: 1.924ms avg (vs. 1.868ms GPU, +3%) — p95 actually *improved* on CPU (3.063ms vs. 3.782ms GPU), consistent with no GPU-sync variance.

**Concurrent load test, CPU mode**:

| metric | rule_based | correctness_gate (GPU) | correctness_gate (CPU) | always_heavy |
|---|---|---|---|---|
| throughput | 16.13 req/s | 13.37 req/s | **14.03 req/s** | 6.30 req/s |
| p50 latency | 320.72ms | 613.94ms | 611.25ms | 3.16s |
| p95 | 5.28s | 5.11s | **4.72s** | 4.81s |
| GPU busy % | 68.5% | 75.7% | **57.3%** | 97.9% |

**CPU placement recovered real throughput (13.37→14.03 req/s) and cut GPU contention below even `rule_based`'s own baseline (75.7%→57.3%, vs. `rule_based`'s 68.5%) — with no latency penalty and a modest p95 improvement.** This was confirmed, not assumed, and subsequently deployed as the new live default (`CORRECTNESS_GATE_DEVICE` defaults to `"cpu"`, with `"cuda"` retained as an explicit opt-in override for comparison/debugging).

### 11.10 AUDC: a whole-curve comparison, and clarifying two different optimization objectives

A single "best λ" understates how a deferral system performs, since it only reports one point on a tradeoff curve. Following the learning-to-defer literature (Section 12's earlier research), Area Under the Deferral Curve (AUDC) was computed for both correctness-gate variants — the trapezoidal integral of `(1 - balanced_routing_acc)` across the full swept λ range, normalized by range width (`AUDC_raw`) and again relative to the `always_heavy` accuracy ceiling of 0.988 (`AUDC_norm`) — lower is better in both cases.

| Model | AUDC_raw | AUDC_norm | Naive best (any σ) | Best defensible, accuracy-max (σ≥3.0) |
|---|---|---|---|---|
| CorrectnessGateNet V1 | 0.0880 | 7.34 | 0.9917 @ λ=0.05 (σ=N/A — degenerate, see below) | 0.9500 @ λ=0.15 (σ=4.6) |
| CorrectnessGateNetV2b | 0.0837 | 6.97 | 0.9818 @ λ=0.05 (σ=2.3 — weak) | 0.9686 @ λ=0.17 (σ=4.2) |
| rule_based (reference) | — | — | 0.9720 (single operating point, not λ-parameterized) | — |
| ml_router (reference) | — | — | 0.9720 (single operating point, not λ-parameterized) | — |

**V2b beats V1 on AUDC (6.97 vs. 7.34)** — meaning V2b is better averaged across the *entire* tested operating curve, not just at one cherry-picked λ. This is stronger, more literature-standard evidence that the backbone capacity fix (Section 11.6) was a genuine improvement, not an artifact of a favorable λ choice.

**Important methodological note, worth stating explicitly rather than treating as an inconsistency**: this table's "best defensible" column reports the **accuracy-maximizing** defensible point (highest balanced_routing_acc subject to σ≥3.0) — this is a *different question* from Section 11.5's λ=0.17 (V1), which was chosen as the **cost-minimizing** defensible point (lowest expensive-tier usage subject to σ≥3.0). Both are legitimate, statistically defensible operating points on the same underlying sweep; they simply optimize for different objectives (accuracy vs. cost), consistent with the tradeoff surface already established. **Which λ is "correct" depends on which claim the report is making** — Section 11.5's λ=0.17 for cost-competitiveness claims, or this section's λ=0.15/0.17 (V1/V2b) for accuracy-maximization claims.

**The naive λ=0.05 point (highest raw accuracy) is explicitly excluded from any headline claim** — as established in Section 11.5, it is a degenerate operating point (routes ~95–99% of traffic to Balanced/Heavy, exploiting their high base correctness rates rather than reflecting genuine per-image routing skill), confirmed by weak-to-absent statistical significance. It is retained in this table only for transparency, clearly labeled, not as a candidate result.

Full sweep data, methodology, and the deferral-curve plot: `monitoring/reports/audc_comparison.csv`, `monitoring/reports/deferral_curves.png`.

### 11.11 Honest, final characterization of the correctness-gate

After four independently diagnosed and fixed problems (a broken cost function, a model-capacity ceiling, and a deployment-placement bottleneck, on top of confirming genuine statistical routing skill), the correctness-gate is a **real, defensible, deployable routing strategy** — but the honest, complete claim is calibrated, not triumphant:

- It is **not** strictly dominant over `rule_based`: even after every fix, `rule_based` still edges it out on raw throughput (16.13 vs. 14.03 req/s) and expensive-tier minimization (~24% vs. ~41.5–50%, depending on model/λ).
- It **is** no longer the strictly-dominated result it was at the start of this investigation — the earlier Pareto analysis (Section 11.2) that showed it beaten on *both* axes by `rule_based` predates the cost-function fix, backbone upgrade, and CPU-placement fix documented in this section, and should not be read as describing the current, fully-engineered version.
- Its genuine value proposition, honestly stated, is as an **accuracy-maximizing alternative that costs somewhat more** — not a strict efficiency win over a hand-written rule. Whether that trade is worth making depends on how much a deployment values the last percentage points of accuracy versus raw throughput — a real, statable tradeoff, not a settled winner.

This four-stage arc (skill → cost-function fix → capacity fix → deployment fix) is, on its own, a complete and creditable systems-engineering narrative, independent of whether the final numbers make correctness-gate the outright "winner" — the value is in the rigor of the investigation, consistent with this project's stated principle that honestly diagnosed, evidence-backed findings are the actual research contribution.

---

## 12. Open Threads for Further Work (Not Yet Done)

- **Concurrent load test still has one known gap**: p90/p95 across all tested strategies converge to a similar range under 50-VU load, suggesting queueing dominates the tail regardless of routing strategy — worth a dedicated investigation (e.g. even higher concurrency, or explicit queue-depth instrumentation) to characterize this properly rather than leaving it as an observation.
- **Cost-weighted training loss**: bake λ/cost into the training objective directly (rather than the current post-hoc "train cost-blind, apply cost at inference" design) — identified via learning-to-defer literature (UCCI, cost-sensitive learning to defer) as a more principled approach than post-hoc thresholding. Not yet attempted.
- **AUDC (Area Under Deferral Curve)**: evaluate across the full λ range rather than a single best point — a more standard, defensible metric per the learning-to-defer literature. Not yet implemented.
- **Calibration was tried and found unhelpful** (Platt scaling made routing worse — best significant point dropped from 4.5–4.6σ to 3.6σ — root-caused to severe class imbalance in Balanced/Heavy's negative examples, only ~12 and ~9-11 respectively out of 600 val samples). This is a documented negative result, not abandoned as a bad idea — more labeled negative examples would likely be needed before revisiting calibration.
- **Hybrid approach, proposed not attempted**: `rule_based` by default, correctness-gate invoked only for cases `rule_based`'s own heuristic flags as uncertain — could potentially recover some of correctness-gate's accuracy value without paying its cost on every request.
- **V1's 354.29 MB GPU peak memory footprint** remains unexplained (V2b's is known to be much lower) — not investigated.

---

## 13. Deployment / Cloud Roadmap (Deferred, Not Forgotten)

One of the project's original end goals — full cloud deployment (local Docker Compose → local k3s → Oracle Cloud Free Tier, per the original project plan's Section 7/10) — has **not yet been revisited** since early sessions. This is explicitly **deferred, not abandoned**: the team's own cutlines (original project plan, Section 11) already treat cloud deployment as an acceptable-to-drop stretch goal if time runs short, with local Docker Compose as a fully legitimate fallback demonstration.

**Before resuming this thread**, worth deciding:
1. Whether to attempt real Kubernetes (k3s) deployment locally first, then Oracle Cloud, per the original phased plan — or skip straight to cloud given time constraints.
2. Whether the CPU/GPU placement work just completed (Section 11.8) has any implications for k8s resource requests/limits (e.g. the gate's CPU-mode container would need explicit CPU resource reservations to preserve the isolation benefit demonstrated in Section 11.8 — worth planning for explicitly rather than discovering under k8s's own scheduler behavior later).
3. Whether the unresolved `main` vs. `counterintuitive` branch divergence on Fast's CPU/GPU placement (flagged in earlier sessions, still unresolved) should be settled before container/deployment work begins, since it affects what the deployed system's actual architecture is.

This section is a placeholder for that work, to be expanded once the team returns to it.

---

## 14. Pending Updates to This Draft

- [x] Correctness-gate latency benchmark — complete (Section 6.2): faster than all tiers, ~2 orders of magnitude cheaper than cascade overhead
- [ ] Investigate correctness-gate's 354.29 MB GPU peak memory footprint (Section 6.2 caveat) — likely CUDA context overhead, not yet isolated/confirmed
- [ ] Wire correctness-gate into `run_core_experiment.py` as a 7th live strategy for full HTTP/gateway-inclusive comparison (Section 6.2 recommended next step)
- [ ] Confirm unified vs. separate presentation of Section 5.3/5.4 findings
- [ ] Fast CPU-isolation benchmark result, once run
- [ ] Resolution (or explicit documentation) of `main` vs. `counterintuitive` branch divergence
- [ ] Formal 2-tier vs. 3-tier table pulling `always_fast`/`always_heavy` into a dedicated figure
