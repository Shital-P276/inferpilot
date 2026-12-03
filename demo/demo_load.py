#!/usr/bin/env python3
"""Standalone standard-library load generator for the InferPilot gateway."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE_CSV = ROOT / "router" / "held_out_images.csv"
DEFAULT_GATEWAY = "http://localhost:8000"
FAST_COST = 0.0367
BALANCED_COST = 0.1515
HEAVY_COST = 1.0
COSTS = {"fast": FAST_COST, "balanced": BALANCED_COST, "heavy": HEAVY_COST}
TIERS = ("fast", "balanced", "heavy")


class LoadError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


def normalize(value: object) -> str:
    return str(value or "").replace("\\", "/").strip().lower()


def load_images() -> list[tuple[Path, str]]:
    entries: list[tuple[Path, str]] = []
    with IMAGE_CSV.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rel = (row.get("image_path") or "").replace("\\", "/").strip()
            if not rel:
                continue
            entries.append((ROOT / rel, (row.get("true_label") or "").strip()))
    return entries


def sanitize_filename(filename: str) -> str:
    name = Path(filename.replace("\\", "/")).name or "image.jpg"
    return "".join(ch for ch in name if ch.isalnum() or ch in "._- ").strip() or "image.jpg"


def post_route(image_path: Path, strategy: str, gateway_url: str, timeout: float) -> dict:
    try:
        image_bytes = image_path.read_bytes()
    except OSError as exc:
        raise LoadError("image_read", str(exc)) from exc

    boundary = "----InferPilotLoad" + format(random.getrandbits(64), "016x")
    safe_name = sanitize_filename(image_path.name)
    payload = b"".join(
        [
            f"--{boundary}\r\n".encode("ascii"),
            (
                f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
            ).encode("utf-8"),
            b"Content-Type: image/jpeg\r\n\r\n",
            image_bytes,
            b"\r\n",
            f"--{boundary}--\r\n".encode("ascii"),
        ]
    )
    url = f"{gateway_url.rstrip('/')}/route?" + urllib.parse.urlencode({"strategy": strategy})
    request = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read(4 * 1024 * 1024).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read(2048).decode("utf-8", "replace").replace("\n", " ")[:400]
        except Exception:
            detail = ""
        raise LoadError(f"HTTP {exc.code}", detail or exc.reason or "request failed") from exc
    except urllib.error.URLError as exc:
        raise LoadError("connection", str(exc.reason)) from exc
    except TimeoutError as exc:
        raise LoadError("timeout", f"request exceeded {timeout:.0f}s") from exc

    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LoadError("bad_json", raw[:400] or str(exc)) from exc
    if not isinstance(result, dict):
        raise LoadError("bad_response", f"expected JSON object, got {type(result).__name__}")
    if result.get("ok") is False:
        raise LoadError("gateway_error", str(result.get("error") or result.get("detail") or raw[:400]))
    return result


def tier_of(result: dict) -> str:
    return str(result.get("routed_tier") or result.get("tier") or "unknown").strip().lower()


def latency_of(result: dict) -> float:
    for key in ("gateway_latency_ms", "latency_ms"):
        value = result.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return 0.0


def cost_of(result: dict) -> float:
    tier = tier_of(result)
    cost = COSTS.get(tier, 0.0)
    fast_used = result.get("fast_confidence_used_for_routing")
    if fast_used is not None and tier != "fast":
        cost += FAST_COST
    return cost


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((len(ordered) - 1) * fraction))
    index = min(len(ordered) - 1, max(0, index))
    return ordered[index]


class Stats:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.successes = 0
        self.errors = 0
        self.tiers = {tier: 0 for tier in TIERS}
        self.unknown_tier = 0
        self.correct = 0
        self.labeled = 0
        self.latency_sum = 0.0
        self.latencies: list[float] = []
        self.cost_sum = 0.0
        self.error_types: dict[str, int] = {}
        self.error_samples: list[str] = []

    def record_success(self, result: dict, true_label: str) -> None:
        tier = tier_of(result)
        predicted = str(result.get("predicted_class") or "")
        latency = latency_of(result)
        cost = cost_of(result)
        correct = normalize(predicted) == normalize(true_label)
        with self.lock:
            self.successes += 1
            if tier in self.tiers:
                self.tiers[tier] += 1
            else:
                self.unknown_tier += 1
            if normalize(true_label):
                self.labeled += 1
                if correct:
                    self.correct += 1
            self.latency_sum += latency
            self.latencies.append(latency)
            self.cost_sum += cost

    def record_error(self, kind: str, message: str) -> None:
        with self.lock:
            self.errors += 1
            self.error_types[kind] = self.error_types.get(kind, 0) + 1
            text = message.replace("\n", " ").strip()
            sample = f"{kind}: {text[:220]}"
            if len(self.error_samples) < 5 and sample not in self.error_samples:
                self.error_samples.append(sample)

    @property
    def total(self) -> int:
        return self.successes + self.errors

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "successes": self.successes,
                "errors": self.errors,
                "total": self.successes + self.errors,
                "tiers": dict(self.tiers),
                "unknown_tier": self.unknown_tier,
                "correct": self.correct,
                "labeled": self.labeled,
                "latency_sum": self.latency_sum,
                "latencies": list(self.latencies),
                "cost_sum": self.cost_sum,
                "error_types": dict(self.error_types),
                "error_samples": list(self.error_samples),
            }


def worker(
    strategy: str,
    gateway_url: str,
    images: list[tuple[Path, str]],
    deadline: float,
    stop_event: threading.Event,
    stats: Stats,
    timeout: float,
    seed: int | None,
    worker_id: int,
) -> None:
    rng = random.Random()
    if seed is not None:
        rng.seed(seed + worker_id)
    while not stop_event.is_set() and time.monotonic() < deadline:
        image_path, true_label = rng.choice(images)
        try:
            result = post_route(image_path, strategy, gateway_url, timeout)
            stats.record_success(result, true_label)
        except LoadError as exc:
            stats.record_error(exc.kind, exc.message)
        except Exception as exc:
            stats.record_error(type(exc).__name__, str(exc))


def mix_text(snapshot: dict) -> str:
    successes = snapshot["successes"]
    parts = []
    for tier in TIERS:
        count = snapshot["tiers"].get(tier, 0)
        pct = (count / successes * 100.0) if successes else 0.0
        parts.append(f"{tier} {pct:.1f}%")
    if snapshot.get("unknown_tier"):
        parts.append(f"unknown {snapshot['unknown_tier']}")
    return " | ".join(parts)


def accuracy(snapshot: dict) -> float:
    labeled = snapshot["labeled"]
    return (snapshot["correct"] / labeled * 100.0) if labeled else 0.0


def average_latency(snapshot: dict) -> float:
    successes = snapshot["successes"]
    return (snapshot["latency_sum"] / successes) if successes else 0.0


def print_live(snapshot: dict, elapsed: float, width: int = 180) -> None:
    total = snapshot["total"]
    reqps = (total / elapsed) if elapsed > 0 else 0.0
    line = (
        f"\r[{elapsed:5.1f}s] req={total:>6} ok={snapshot['successes']:>6} "
        f"err={snapshot['errors']:>4} {reqps:6.1f}/s | {mix_text(snapshot)} | "
        f"acc {accuracy(snapshot):5.1f}% | avg {average_latency(snapshot):7.1f}ms"
    )
    print(line.ljust(width), end="", flush=True)


def print_summary(strategy: str, elapsed: float, snapshot: dict) -> None:
    total = snapshot["total"]
    successes = snapshot["successes"]
    errors = snapshot["errors"]
    reqps = (total / elapsed) if elapsed > 0 else 0.0
    avg = average_latency(snapshot)
    p95 = percentile(snapshot["latencies"], 0.95)
    cost_per_request = (snapshot["cost_sum"] / successes) if successes else 0.0
    baseline = HEAVY_COST
    saving = ((baseline - cost_per_request) / baseline * 100.0) if successes and baseline else 0.0

    print()
    print("=" * 78)
    print(f"SUMMARY: {strategy}")
    print("=" * 78)
    print(f"Duration:              {elapsed:.1f}s")
    print(f"Requests:              {total} total | {successes} successful | {errors} errors")
    print(f"Throughput:            {reqps:.1f} req/s")
    print(f"Tier mix:              {mix_text(snapshot)}")
    if snapshot.get("unknown_tier"):
        print(f"Unknown tier count:    {snapshot['unknown_tier']}")
    print(
        f"Accuracy:              {accuracy(snapshot):.1f}% "
        f"({snapshot['correct']}/{snapshot['labeled']} labeled successes)"
    )
    print(f"Latency (gateway):     avg {avg:.1f} ms | p95 {p95:.1f} ms")
    print(
        f"Normalised cost:       {cost_per_request:.4f} per successful request "
        f"(total {snapshot['cost_sum']:.3f})"
    )
    print(f"Always-heavy baseline: {baseline:.4f} per request")
    print(f"Saving vs always_heavy:{saving:7.1f}%")
    if errors:
        breakdown = ", ".join(
            f"{kind}={count}" for kind, count in sorted(snapshot["error_types"].items())
        )
        print(f"Error breakdown:       {breakdown}")
        for sample in snapshot["error_samples"]:
            print(f"  sample: {sample}")
    print("=" * 78)


def run_strategy(
    strategy: str,
    images: list[tuple[Path, str]],
    workers: int,
    duration: float,
    gateway_url: str,
    timeout: float,
    seed: int | None,
) -> tuple[dict, float, bool]:
    stats = Stats()
    stop_event = threading.Event()
    print()
    print("-" * 78)
    print(f"Strategy: {strategy} | workers: {workers} | duration: {duration:.1f}s")
    print(f"Gateway:  {gateway_url} | images: {len(images)}")
    print("-" * 78)

    start = time.monotonic()
    deadline = start + duration
    threads = [
        threading.Thread(
            target=worker,
            args=(
                strategy,
                gateway_url,
                images,
                deadline,
                stop_event,
                stats,
                timeout,
                seed,
                index,
            ),
            daemon=True,
        )
        for index in range(max(1, workers))
    ]
    for thread in threads:
        thread.start()

    interrupted = False
    last_live = start
    try:
        while any(thread.is_alive() for thread in threads):
            now = time.monotonic()
            if now - last_live >= 2.0:
                print_live(stats.snapshot(), now - start)
                last_live = now
            time.sleep(0.1)
    except KeyboardInterrupt:
        interrupted = True
        stop_event.set()
        print("\nInterrupted; waiting for in-flight requests to finish...")
    finally:
        for thread in threads:
            thread.join(timeout=timeout + 5.0)
        stop_event.set()

    elapsed = time.monotonic() - start
    snapshot = stats.snapshot()
    print_live(snapshot, elapsed)
    print_summary(strategy, elapsed, snapshot)
    return snapshot, elapsed, interrupted


def parse_strategies(args: argparse.Namespace) -> list[str]:
    if args.repeat_strategies:
        values = [item.strip() for item in args.repeat_strategies.split(",") if item.strip()]
        if values:
            return values
    return [args.strategy]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Standalone InferPilot load generator (Python standard library only)"
    )
    parser.add_argument("--strategy", default="correctness_gate_router")
    parser.add_argument("--repeat-strategies", default=None)
    parser.add_argument("--workers", type=int, default=25)
    parser.add_argument("--duration", type=float, default=45.0)
    parser.add_argument("--gateway-url", default=DEFAULT_GATEWAY)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.workers < 1:
        print("[error] --workers must be at least 1")
        return 2
    if args.duration <= 0:
        print("[error] --duration must be greater than 0")
        return 2
    if not IMAGE_CSV.is_file():
        print(f"[error] missing image manifest: {IMAGE_CSV}")
        return 1

    try:
        images = load_images()
    except OSError as exc:
        print(f"[error] could not read {IMAGE_CSV}: {exc}")
        return 1
    if not images:
        print(f"[error] no usable images in {IMAGE_CSV}")
        return 1
    if not images[0][0].is_file():
        print(f"[error] image manifest path does not resolve: {images[0][0]}")
        return 1

    strategies = parse_strategies(args)
    print("InferPilot demo load generator")
    print(f"Manifest: {IMAGE_CSV.relative_to(ROOT)}")
    print(f"Images:   {len(images)} from manifest")
    print(f"Gateway:  {args.gateway_url}")
    print("Runs:     " + " -> ".join(strategies))
    print(f"Workers:  {args.workers} | duration: {args.duration:.1f}s each")
    if len(strategies) > 1:
        print("Pause:    5.0s between strategies")

    for index, strategy in enumerate(strategies):
        if index > 0:
            print()
            print("Pausing 5 seconds before the next strategy...")
            try:
                time.sleep(5.0)
            except KeyboardInterrupt:
                print("\nStopped before the next strategy.")
                return 130
        try:
            _, _, interrupted = run_strategy(
                strategy,
                images,
                args.workers,
                args.duration,
                args.gateway_url,
                args.timeout,
                args.seed,
            )
        except KeyboardInterrupt:
            print("\nStopped.")
            return 130
        except Exception as exc:
            print(f"\n[error] strategy {strategy} aborted unexpectedly: {exc}")
            interrupted = False
        if interrupted:
            return 130

    return 0


if __name__ == "__main__":
    sys.exit(main())
