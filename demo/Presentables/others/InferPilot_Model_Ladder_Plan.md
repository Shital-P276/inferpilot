# InferPilot — Model Ladder + Dataset Re-Architecture: Locked Plan

## Why
Balanced (MobileNetV3-Large, 4.24M params, 98.19% acc, 4.84ms) and Heavy (EfficientNet-B0, 4.04M params, 98.5% acc, 6.29ms) are near-identical in capacity and measured performance — the "3-tier" system has effectively collapsed into 2 tiers (fast vs. everything else) by accident of model selection. This was flagged as a risk in the project's own original plan and is now being deliberately corrected, alongside a check on whether the dataset itself is hard enough to need 3 real tiers at all.

## Final Configuration (Phase 0 — locked)

| Tier | Architecture | Resolution | Notes |
|---|---|---|---|
| Fast | MobileNetV3-Small (pretrained) | 224px | Replaces the old from-scratch custom CNN — now transfer-learned like the other two, consistent design across all tiers |
| Balanced | ResNet-18 or EfficientNet-B0 (pretrained) | 256px | Genuine middle point on both capacity (~11M params) and resolution |
| Heavy | ConvNeXt-Base (pretrained) | 384px | ~88M params; chosen over EfficientNetV2-L to avoid needing to replicate its progressive-resizing training recipe — ConvNeXt-Base's capacity/accuracy gain is attributable to a conventional fine-tune, not a hard-to-reproduce schedule |

- **Preprocessing**: `v2.Resize(256)+CenterCrop(224)`-style pipeline kept as the standard (per-tier resolution substituted in for the crop size), ImageNet mean/std normalization — this is the pipeline the pretrained weights themselves expect, not legacy code. Deliberately NOT changed, since deviating from it is what caused the earlier Fast squash bug.
- **Training approach**: transfer learning, frozen-backbone-mostly + fine-tuned head/last-stage, same philosophy as the existing correctness-gate models (V2/V2b) — not full from-scratch training.
- **Where training happens**: Kaggle Notebooks (or Colab as fallback) — free-tier GPU (16GB VRAM, vs. 6GB local) removes the resolution/batch-size ceiling that would otherwise force compromises, and if the dataset is Kaggle-hosted, it mounts directly with zero local storage cost. Solves both the VRAM constraint and the local storage (D:/E:) constraint at once.
- **Session-limit awareness**: Kaggle free tier ≈30 GPU-hrs/week, ~9-hour session cap; Colab free tier disconnects on idle. ConvNeXt-Base at 384px on a hardened/larger dataset could plausibly approach this — checkpoint every epoch (already standard practice in this project's scripts) so a session timeout doesn't lose progress. Plan for resumable, possibly multi-session training rather than assuming one uninterrupted run.

## Data Strategy

- **Training-time data** (Phase 1 & 2, on Kaggle/Colab): full dataset stays in the notebook environment, mounted there, never downloaded locally. Solves the storage problem outright rather than shuffling it between D: and E:.
- **Serving/benchmarking-time data** (Phase 3 onward, local machine): does NOT need the full ~29K-image raw dataset. Only needs what the pipeline already uses downstream of training — the ~4000-image utility-label set plus the 250-image hold-out (a few hundred MB, not multi-GB). This is the only image data that needs to live locally, since real latency/cost benchmarking must run on actual local hardware (Docker containers, gateway) to be meaningful — that part can't happen in a notebook.
- **What comes home from Kaggle/Colab**: trained checkpoints (MB-scale) + the curated local benchmark/test image subset (MB-scale). The full raw dataset never touches local disk.

## Phased Plan

**Phase 0 — Config lock (DONE, this document)**
Architecture/resolution/framework decisions above, finalized.

**Phase 1 — Train + benchmark the new ladder on the CURRENT (unchanged) dataset**
Fine-tune all three new architectures on Kaggle/Colab against the existing dataset as-is. Bring checkpoints home, re-run the existing latency/resource benchmarking methodology locally (same measurement approach as `model_benchmarks.json` today) so results are comparable in kind.
**Decision gate**: check whether the new ladder shows genuine Balanced-vs-Heavy separation on the CURRENT data.
- If yes → dataset hardening (Phase 2) becomes optional polish, not a blocker.
- If still flat → confirms the task itself is saturated for models in this range, and Phase 2 becomes necessary, not just a "why not."
This isolates the two variables (model capacity vs. data difficulty) instead of changing both blind and not knowing which one mattered.

**Phase 2 — Dataset hardening**
Informed by Phase 1's result. Source or construct harder examples — real-field-condition images (Plant Pathology/PlantVillage-style: variable lighting, angles, defect severity gradations) and/or systematic augmentation (blur, partial occlusion, lighting shifts) applied to create a genuine difficulty tail — NOT simply more of the same easy images (explicitly ruled out: Fruits-360-style plain-background data would make saturation worse, not better). Re-verify class balance/stratification with the same 70/15/15 discipline used throughout this project.

**Phase 3 — Final re-benchmark on final models + final data together**
One clean benchmarking pass once both changes are in — this produces the authoritative per-tier accuracy/latency/cost numbers for the report.

**Phase 4 — Regenerate the labeled pipeline**
Re-run `generate_utility_labels.py` against new models + new data → new `utility_labels.csv`. Regenerate `model_benchmarks.json`/`resource_norm` costs from the new benchmarks. This invalidates every downstream artifact by design.

**Phase 5 — Re-run the correctness-gate lineage**
Retrain V1→V2→V2b on the new data at minimum, same confound-isolation discipline used originally. Whether to redo V2c-costaware/V2d-css decided after seeing whether the new ladder produces a Balanced-vs-Heavy cost question worth gating at all — may look different with real tier separation than it did on the old flat ladder.

**Phase 6 — Re-run router training + full 9-strategy comparison + McNemar's + confident-zone validation**
Fresh run on the new system — becomes the authoritative "v2 system" result set.

**Phase 7 — Report**
Old dossier preserved as a labeled "v1 system" section (narrative value: "we found the ladder was flat, diagnosed why, fixed it" is a strong Honors story) — not deleted. New v2 numbers become the primary results.

## Handoff Mechanics (important, differs from the rest of this project)
- Phases 1–2 (training) run on Kaggle/Colab, NOT through OpenCode — OpenCode is scoped to the local WSL machine per `claude-opencode-workflow.md`. These phases will be delivered as **notebook-ready scripts/cells**, not OpenCode prompts.
- Phases 3–7 resume the normal OpenCode-prompt workflow once checkpoints and the local benchmark image subset are back on the local machine.

## Confidence Note (honest, not a guarantee)
- **High confidence**: the diagnosis is real (Balanced/Heavy near-identical on capacity and measured performance) and the pipeline mechanics will work (Kaggle/Colab training → checkpoints home → Docker serving is standard, low-risk).
- **Genuinely uncertain**: whether the new ladder produces real separation on the CURRENT dataset (the task itself may already be near its accuracy ceiling for models in this range, independent of model choice), and whether dataset hardening (if needed) fully resolves that. Phase 1's decision gate exists specifically to find this out cheaply and early, rather than assuming success and finding out late — the same way the Fast preprocessing bug was found late in a prior session and cost real time to root-cause under pressure.
- **Given the timeline, this is still the right move**: even a negative Phase 1 result is real, useful information about a system currently underpinning the entire report, obtained cheaply relative to the risk of not checking at all.

## Phase 8 (Queued, after remodeling — NOT started now) — Resilience / Reliability Layer

Deferred deliberately, not cancelled: the model-ladder work is a *correctness* question (does the existing dossier's foundation hold up), so it's sequenced first. The resilience layer is *additive* — it doesn't invalidate any existing result, so it costs nothing to defer and doesn't need to compete for attention during the ladder work.

**Why this is actually a BETTER fit after remodeling, not just equally fine later**: today, Heavy (EfficientNet-B0, 6.29ms) is barely more expensive than Balanced, so burst-load degradation is mostly a contention/queuing artifact, and a heavy→balanced fallback would barely cost anything to fall back from. Post-remodeling, Heavy (ConvNeXt-Base, 384px) will be a meaningfully expensive single-request cost on its own — this makes tier-failure scenarios more realistic, the chaos-test demo more convincing, and the fallback-substitution mechanism a genuine, measurable accuracy-for-availability tradeoff rather than a near-freebie. The resilience design itself (circuit breaker, bulkhead, load shedding) is tier-agnostic — it watches behavior (timeouts, errors, load level via the existing `estimate_load_stage()` signal), not model identity — so nothing here needs to change based on which specific architectures Phase 1 lands on.

**Scope, once picked up:**
1. Per-tier circuit breaker at the gateway (hand-rolled closed/open/half-open state machine, not a new library dependency — matches OpenCode's model capability ceiling per `claude-opencode-workflow.md`).
2. Fallback tier substitution when a breaker is open or a call times out (heavy unavailable → serve from balanced → serve from fast).
3. Bulkhead: per-tier concurrency caps at the gateway so one overloaded tier can't starve others.
4. Load shedding tied to the existing `estimate_load_stage()` signal (light/heavy/burst) — currently descriptive only; this makes it act protectively (bias toward fast under burst) instead of just being logged/measured.
5. Chaos/fault-injection experiment: deliberately kill/delay a tier (e.g. Heavy) under burst load, demonstrate the resilient system keeps serving (degraded but zero failed requests) vs. the current system's presumed hang/error behavior.

**Design decisions still open, to resolve when this phase starts**: new parallel strategies (e.g. `hybrid_gate_resilient`) vs. a cross-cutting layer under all strategies; build the chaos-test script immediately alongside the resilience layer, or land the layer first and verify manually before formalizing the experiment.

## Immediate Next Step
Draft the Phase 1 notebook (Kaggle/Colab-ready): loads the current dataset, defines and fine-tunes the three new architectures (MobileNetV3-Small/224px, ResNet-18-or-EfficientNet-B0/256px, ConvNeXt-Base/384px) with per-tier correct preprocessing, checkpoints every epoch, and exports final checkpoints for download. Phase 8 (resilience) resumes after Phase 1's decision gate resolves and, if needed, Phase 2 dataset hardening completes.
