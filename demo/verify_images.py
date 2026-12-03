#!/usr/bin/env python3
"""Verify demo candidates against the live gateway and write demo_images.json."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = Path(__file__).resolve().parent
CANDIDATES_JSON = DEMO_DIR / "candidates.json"
DEFAULT_OUTPUT = DEMO_DIR / "demo_images.json"
DEFAULT_REPORT = DEMO_DIR / "verify_report.txt"
GATEWAY_URL = "http://localhost:8000"
GATE_V2B = "correctness_gate_router"
ALWAYS_FAST = "always_fast"


class GatewayUnavailable(Exception):
    pass


class GatewayRequestError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


def normalize(value: str | None) -> str:
    return (value or "").replace("\\", "/").strip().lower()


def check_gateway() -> dict:
    url = GATEWAY_URL + "/health"
    try:
        with urllib.request.urlopen(url, timeout=8) as response:
            body = response.read(65536).decode("utf-8", "replace")
            try:
                detail = json.loads(body)
            except json.JSONDecodeError:
                detail = {"raw": body[:500]}
            if not (200 <= response.status < 300):
                raise GatewayUnavailable(f"gateway /health returned HTTP {response.status}")
            return detail if isinstance(detail, dict) else {"detail": detail}
    except urllib.error.HTTPError as exc:
        raise GatewayUnavailable(
            f"gateway /health returned HTTP {exc.code}. Is the stack fully started?"
        ) from exc
    except urllib.error.URLError as exc:
        raise GatewayUnavailable(
            f"cannot reach {GATEWAY_URL}. Start Docker Compose first. ({exc.reason})"
        ) from exc
    except TimeoutError as exc:
        raise GatewayUnavailable(f"gateway /health timed out at {GATEWAY_URL}") from exc


def sanitize_filename(filename: str) -> str:
    name = Path(filename.replace("\\", "/")).name or "image.jpg"
    return "".join(ch for ch in name if ch.isalnum() or ch in "._- ").strip() or "image.jpg"


def post_route(image_path: Path, strategy: str, timeout: float) -> dict:
    body = image_path.read_bytes()
    boundary = "----InferPilotVerify" + uuid.uuid4().hex
    safe_name = sanitize_filename(image_path.name)
    payload = b"".join(
        [
            f"--{boundary}\r\n".encode("ascii"),
            (
                f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
            ).encode("utf-8"),
            b"Content-Type: image/jpeg\r\n\r\n",
            body,
            b"\r\n",
            f"--{boundary}--\r\n".encode("ascii"),
        ]
    )
    url = f"{GATEWAY_URL}/route?" + urllib.parse.urlencode({"strategy": strategy})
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
        raw = exc.read(2 * 1024 * 1024).decode("utf-8", "replace")
        raise GatewayRequestError(exc.code, raw[:1000]) from exc
    except urllib.error.URLError as exc:
        raise GatewayUnavailable(
            f"lost connection to {GATEWAY_URL} during strategy {strategy} ({exc.reason})"
        ) from exc
    except TimeoutError as exc:
        raise GatewayRequestError(0, f"request timed out after {timeout:.0f}s") from exc
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise GatewayRequestError(0, f"non-JSON response: {raw[:800]}") from exc
    if not isinstance(result, dict):
        raise GatewayRequestError(0, f"unexpected JSON response: {raw[:800]}")
    if "result" in result and isinstance(result["result"], dict):
        if result.get("ok") is False:
            raise GatewayRequestError(0, str(result.get("error") or "request failed"))
        return result["result"]
    if result.get("ok") is False:
        raise GatewayRequestError(0, str(result.get("error") or "request failed"))
    return result


def load_candidates() -> list[dict]:
    if not CANDIDATES_JSON.is_file():
        raise FileNotFoundError(
            f"missing {CANDIDATES_JSON.relative_to(ROOT)}; run demo/find_candidates.py first"
        )
    payload = json.loads(CANDIDATES_JSON.read_text(encoding="utf-8"))
    candidates: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def add(item: dict, fallback_category: str) -> None:
        rel = normalize(item.get("image_path"))
        category = str(item.get("expected_category") or item.get("category") or fallback_category).upper()
        if not rel or category not in {"HARD", "EASY"}:
            return
        key = (rel, category)
        if key in seen:
            return
        seen.add(key)
        candidates.append(
            {
                "image_path": rel,
                "true_label": item.get("true_label"),
                "category": category,
                "score": item.get("score"),
                "origin": fallback_category,
                "raw": item,
            }
        )

    for item in payload.get("hard", []) or []:
        if isinstance(item, dict):
            add(item, "HARD")
    for item in payload.get("easy", []) or []:
        if isinstance(item, dict):
            add(item, "EASY")
    for item in payload.get("known", []) or []:
        if isinstance(item, dict) and item.get("present_in_holdout") is not False:
            add(item, "KNOWN")
    return candidates


def is_correct(result: dict, true_label: str) -> bool:
    return normalize(result.get("predicted_class")) == normalize(true_label)


def tier_of(result: dict) -> str:
    return str(result.get("routed_tier") or result.get("tier") or "").lower()


def verify_candidate(candidate: dict, runs: int, timeout: float) -> dict:
    image_path = ROOT / candidate["image_path"]
    true_label = normalize(candidate.get("true_label"))
    record = {
        **candidate,
        "status": "REJECT",
        "reason": "",
        "v2b_runs": [],
        "always_fast": None,
    }
    if not true_label or true_label == "empty":
        record["reason"] = "missing or empty true label"
        return record
    if not image_path.is_file():
        record["reason"] = "image file missing"
        return record

    for index in range(runs):
        try:
            result = post_route(image_path, GATE_V2B, timeout)
        except GatewayUnavailable:
            raise
        except GatewayRequestError as exc:
            record["v2b_runs"].append(
                {"run": index + 1, "error": str(exc), "tier": "", "predicted": "", "correct": False}
            )
            continue
        tier = tier_of(result)
        predicted = str(result.get("predicted_class") or "")
        correct = is_correct(result, true_label)
        record["v2b_runs"].append(
            {
                "run": index + 1,
                "tier": tier,
                "predicted": predicted,
                "correct": correct,
                "confidence": result.get("confidence"),
                "latency_ms": result.get("latency_ms"),
                "gateway_latency_ms": result.get("gateway_latency_ms"),
            }
        )

    successful = [run for run in record["v2b_runs"] if run.get("tier")]
    if len(successful) != runs:
        record["reason"] = (
            f"only {len(successful)}/{runs} V2b requests succeeded"
        )
        return record

    expected_tiers = {"heavy"} if candidate["category"] == "HARD" else {"fast", "balanced"}
    tiers = {run["tier"] for run in successful}
    v2b_correct = all(run["correct"] for run in successful)
    if not tiers.issubset(expected_tiers):
        record["reason"] = f"V2b tiers {sorted(tiers)} not within expected {sorted(expected_tiers)}"
        return record
    if not v2b_correct:
        wrong = [
            f"run {run['run']}={run['predicted'] or '?'}"
            for run in successful
            if not run["correct"]
        ]
        record["reason"] = "V2b wrong: " + ", ".join(wrong)
        return record

    try:
        fast_result = post_route(image_path, ALWAYS_FAST, timeout)
    except GatewayUnavailable:
        raise
    except GatewayRequestError as exc:
        record["reason"] = f"always_fast request failed: {exc}"
        return record
    fast_tier = tier_of(fast_result)
    fast_predicted = str(fast_result.get("predicted_class") or "")
    fast_correct = is_correct(fast_result, true_label)
    record["always_fast"] = {
        "tier": fast_tier,
        "predicted": fast_predicted,
        "correct": fast_correct,
        "confidence": fast_result.get("confidence"),
        "latency_ms": fast_result.get("latency_ms"),
        "gateway_latency_ms": fast_result.get("gateway_latency_ms"),
    }

    if candidate["category"] == "HARD":
        if fast_tier and fast_tier != "fast":
            record["reason"] = f"always_fast unexpectedly routed to {fast_tier}"
            return record
        if fast_correct:
            record["reason"] = "always_fast was unexpectedly correct on a HARD candidate"
            return record
    else:
        if fast_tier and fast_tier != "fast":
            record["reason"] = f"always_fast unexpectedly routed to {fast_tier}"
            return record
        if not fast_correct:
            record["reason"] = "always_fast was unexpectedly wrong on an EASY candidate"
            return record

    record["status"] = "KEEP"
    record["reason"] = "stable V2b outcome and always_fast contrast confirmed"
    return record


def build_demo_images(kept: list[dict], runs: int) -> dict:
    images = []
    for record in kept:
        v2b = record["v2b_runs"]
        images.append(
            {
                "image_path": record["image_path"],
                "true_label": record["true_label"],
                "category": record["category"],
                "v2b_tier": v2b[0]["tier"] if v2b else None,
                "v2b_correct": all(run["correct"] for run in v2b),
                "always_fast_correct": bool(record["always_fast"]["correct"]),
                "verification": {
                    "v2b_runs": runs,
                    "v2b_tiers": [run["tier"] for run in v2b],
                    "v2b_correct_count": sum(1 for run in v2b if run["correct"]),
                    "always_fast_prediction": record["always_fast"]["predicted"],
                    "always_fast_confidence": record["always_fast"].get("confidence"),
                },
            }
        )
    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gateway": GATEWAY_URL,
        "strategy": GATE_V2B,
        "v2b_runs_per_candidate": runs,
        "criteria": {
            "HARD": "V2b routed to heavy and correct on every run; always_fast wrong",
            "EASY": "V2b routed to fast or balanced and correct on every run; always_fast correct",
        },
        "images": images,
    }


def format_report(results: list[dict], kept: list[dict], runs: int) -> str:
    lines = []
    lines.append("InferPilot demo image verification")
    lines.append("=" * 132)
    lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Gateway:   {GATEWAY_URL}")
    lines.append(f"Strategy:  {GATE_V2B} x {runs}, plus {ALWAYS_FAST} x 1")
    lines.append("")
    lines.append(f"{'STATUS':<7} {'CAT':<5} {'IMAGE':<16} {'SPECIES':<27} {'V2B':<28} {'FAST':<22} REASON")
    lines.append("-" * 132)
    for record in results:
        v2b = record["v2b_runs"]
        v2b_tiers = ",".join(run.get("tier") or "ERR" for run in v2b)
        v2b_correct = sum(1 for run in v2b if run.get("correct"))
        fast = record.get("always_fast") or {}
        fast_text = "not run"
        if fast:
            fast_text = f"{fast.get('tier') or '?'} {'correct' if fast.get('correct') else 'wrong'}"
        species = str(record.get("true_label") or "?")
        filename = Path(record["image_path"]).name
        lines.append(
            f"{record['status']:<7} {record['category']:<5} {filename:<16} "
            f"{species[:27]:<27} {v2b_correct}/{len(v2b)} [{v2b_tiers[:19]}] "
            f"{fast_text:<22} {record['reason']}"
        )
    lines.append("-" * 132)
    hard = [record for record in kept if record["category"] == "HARD"]
    easy = [record for record in kept if record["category"] == "EASY"]
    lines.append(f"Kept {len(hard)} HARD and {len(easy)} EASY images.")
    if len(hard) < 3 or len(easy) < 3:
        lines.append("WARNING: fewer than 3 images were kept in at least one category.")
    lines.append("")
    lines.append("Kept images:")
    for record in kept:
        lines.append(
            f"  {record['category']:<5} {Path(record['image_path']).name:<16} "
            f"{record.get('true_label')}  V2b={record['v2b_runs'][0].get('tier')}  "
            f"fast={record['always_fast'].get('predicted')}"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    global GATEWAY_URL
    parser = argparse.ArgumentParser(description="Verify InferPilot demo images against the live gateway")
    parser.add_argument("--gateway-url", default=GATEWAY_URL)
    parser.add_argument("--runs", type=int, default=5, help="V2b runs per candidate")
    parser.add_argument("--target", type=int, default=3, help="keep up to this many per category")
    parser.add_argument("--timeout", type=float, default=240.0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    GATEWAY_URL = args.gateway_url.rstrip("/")

    try:
        health = check_gateway()
    except GatewayUnavailable as exc:
        print(f"[error] {exc}")
        return 1

    try:
        candidates = load_candidates()
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[error] {exc}")
        return 1
    if not candidates:
        print("[error] no HARD/EASY candidates found in demo/candidates.json")
        return 1

    print("InferPilot demo image verification")
    print(f"Gateway: {GATEWAY_URL}")
    print(f"Health:  {health}")
    print(
        f"Checking {len(candidates)} candidates: {args.runs} x V2b + 1 x always_fast each"
    )
    print("HARD requires V2b heavy+correct every run and always_fast wrong.")
    print("EASY requires V2b fast/balanced+correct every run and always_fast correct.")
    print()

    results: list[dict] = []
    kept: list[dict] = []
    try:
        for index, candidate in enumerate(candidates, 1):
            label = Path(candidate["image_path"]).name
            print(
                f"[{index:>2}/{len(candidates)}] {candidate['category']:<4} {label:<16} ",
                end="",
                flush=True,
            )
            record = verify_candidate(candidate, args.runs, args.timeout)
            results.append(record)
            if record["status"] == "KEEP":
                same_category = sum(1 for item in kept if item["category"] == record["category"])
                if same_category < args.target:
                    kept.append(record)
                    print("KEEP")
                else:
                    record["status"] = "EXTRA"
                    record["reason"] = "passed verification but category target was already filled"
                    print("PASS (extra)")
            else:
                print(f"REJECT - {record['reason']}")
    except GatewayUnavailable as exc:
        print(f"\n[error] {exc}")
        print("[error] verification aborted; demo_images.json was not modified")
        return 1
    except KeyboardInterrupt:
        print("\n[error] interrupted; demo_images.json was not modified")
        return 1

    report = format_report(results, kept, args.runs)
    print()
    print(report)
    try:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report, encoding="utf-8")
        print(f"Wrote {args.report}")
    except OSError as exc:
        print(f"[warn] could not write report: {exc}")

    hard = sum(1 for record in kept if record["category"] == "HARD")
    easy = sum(1 for record in kept if record["category"] == "EASY")
    if not kept:
        print("[error] no candidates were kept; demo_images.json was not modified")
        return 1

    payload = build_demo_images(kept, args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.output} ({hard} HARD, {easy} EASY)")
    if hard < args.target or easy < args.target:
        print(
            f"[warn] kept {hard} HARD and {easy} EASY; target was "
            f"{args.target} of each. demo/app.py will still load the available images."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
