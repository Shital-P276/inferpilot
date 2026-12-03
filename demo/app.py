#!/usr/bin/env python3
"""Offline demo GUI for InferPilot, using only the Python standard library."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import mimetypes
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = Path(__file__).resolve().parent
HOLD_OUT_LABELS = ROOT / "router" / "held_out_images.csv"
DEMO_IMAGES_JSON = DEMO_DIR / "demo_images.json"
CANDIDATES_JSON = DEMO_DIR / "candidates.json"

GATEWAY_URL = "http://localhost:8000"
GRAFANA_URL = "http://localhost:3000"
PROM_URL = "http://localhost:9090"
TIER_PORTS = {"fast": 8001, "balanced": 8002, "heavy": 8003}
COSTS = {"fast": 0.0367, "balanced": 0.1515, "heavy": 1.0}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ROUND_ROBIN_TIERS = ["fast", "balanced", "heavy"]
KNOWN_IMAGES = [
    "413",
    "25552",
    "24539",
    "24542",
    "8568",
    "13025",
]
MOCK = False
_MOCK_LOCK = threading.Lock()
_MOCK_COUNTER = {"round_robin": 0}


def normalize_path(value: str) -> str:
    return value.replace("\\", "/").strip()


def load_true_labels() -> tuple[dict[str, str], dict[str, str]]:
    by_path: dict[str, str] = {}
    by_name: dict[str, str] = {}
    try:
        import csv

        with HOLD_OUT_LABELS.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rel = normalize_path(row.get("image_path", ""))
                label = (row.get("true_label") or "").strip()
                if rel and label:
                    by_path[rel] = label
                    by_name[Path(rel).name] = label
    except OSError:
        pass
    return by_path, by_name


TRUE_BY_PATH, TRUE_BY_NAME = load_true_labels()


def image_url(path: str) -> str:
    return "/image?path=" + urllib.parse.quote(normalize_path(path), safe="")


def make_image_entry(
    image_path: str,
    true_label: str | None,
    category: str | None,
    extra: dict | None = None,
) -> dict:
    rel = normalize_path(image_path)
    entry = {
        "id": Path(rel).stem,
        "image_path": rel,
        "filename": Path(rel).name,
        "true_label": true_label or TRUE_BY_PATH.get(rel) or TRUE_BY_NAME.get(Path(rel).name),
        "category": category or "OTHER",
        "image_url": image_url(rel),
    }
    if extra:
        for key, value in extra.items():
            if key not in entry and key not in {"image_path", "true_label"}:
                entry[key] = value
    return entry


def load_images() -> dict:
    source = None
    payload = None
    for path in (DEMO_IMAGES_JSON, CANDIDATES_JSON):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            source = path.name
            break
        except (OSError, json.JSONDecodeError):
            continue

    images: list[dict] = []
    seen: set[str] = set()

    def add(entry: dict) -> None:
        rel = normalize_path(entry.get("image_path", ""))
        if not rel or rel in seen:
            return
        seen.add(rel)
        images.append(entry)

    if isinstance(payload, dict) and isinstance(payload.get("images"), list):
        for item in payload["images"]:
            if not isinstance(item, dict):
                continue
            rel = normalize_path(item.get("image_path", ""))
            if not rel:
                continue
            add(
                make_image_entry(
                    rel,
                    item.get("true_label"),
                    item.get("category") or item.get("expected_category"),
                    item,
                )
            )
    elif isinstance(payload, dict):
        for category_key, category in (("hard", "HARD"), ("easy", "EASY"), ("known", "KNOWN")):
            for item in payload.get(category_key, []) or []:
                if not isinstance(item, dict):
                    continue
                rel = normalize_path(item.get("image_path", ""))
                if not rel:
                    continue
                cat = item.get("expected_category") or item.get("category") or category
                add(make_image_entry(rel, item.get("true_label"), cat, item))
    elif isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            rel = normalize_path(item.get("image_path", ""))
            if rel:
                add(
                    make_image_entry(
                        rel,
                        item.get("true_label"),
                        item.get("category") or item.get("expected_category"),
                        item,
                    )
                )

    if not images:
        for image_id in KNOWN_IMAGES:
            rel = f"data/iwildcam_final_holdout_subset/images/{image_id}.jpg"
            if (ROOT / rel).is_file():
                category = "HARD" if image_id in {"413", "25552", "24539", "24542", "8568"} else "EASY"
                add(make_image_entry(rel, TRUE_BY_PATH.get(rel), category))

    return {"source": source, "count": len(images), "images": images}


IMAGES_CACHE = load_images()


def lookup_true_label(image_path: str, filename: str) -> str | None:
    rel = normalize_path(image_path)
    if rel in TRUE_BY_PATH:
        return TRUE_BY_PATH[rel]
    name = Path(normalize_path(filename)).name
    if name in TRUE_BY_NAME:
        return TRUE_BY_NAME[name]
    return TRUE_BY_NAME.get(Path(rel).name)


def category_for(image_path: str, filename: str) -> str:
    rel = normalize_path(image_path)
    name = Path(normalize_path(filename)).name
    for item in IMAGES_CACHE["images"]:
        if item["image_path"] == rel or item["filename"] == name:
            return str(item.get("category") or "OTHER")
    return "OTHER"


def resolve_local_image(path_value: str) -> Path | None:
    if not path_value:
        return None
    raw = Path(normalize_path(path_value))
    candidate = raw.resolve() if raw.is_absolute() else (ROOT / raw).resolve()
    allowed = [(ROOT / "data").resolve(), DEMO_DIR.resolve()]
    for base in allowed:
        try:
            candidate.relative_to(base)
        except ValueError:
            continue
        if candidate.is_file():
            return candidate
    return None


def http_json(url: str, timeout: float = 5.0) -> tuple[int, dict | None, str]:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(65536).decode("utf-8", "replace")
            try:
                return response.status, json.loads(body), body
            except json.JSONDecodeError:
                return response.status, None, body
    except urllib.error.HTTPError as exc:
        body = exc.read(65536).decode("utf-8", "replace")
        try:
            return exc.code, json.loads(body), body
        except json.JSONDecodeError:
            return exc.code, None, body


def probe_health(name: str, url: str) -> dict:
    started = time.perf_counter()
    try:
        status, body, raw = http_json(url, timeout=2.5)
        elapsed = round((time.perf_counter() - started) * 1000, 1)
        ok = 200 <= status < 300
        return {
            "name": name,
            "ok": ok,
            "status": status,
            "latency_ms": elapsed,
            "detail": body if body is not None else raw[:300],
        }
    except Exception as exc:
        elapsed = round((time.perf_counter() - started) * 1000, 1)
        return {"name": name, "ok": False, "status": None, "latency_ms": elapsed, "error": str(exc)}


def health_snapshot() -> dict:
    jobs = [("gateway", GATEWAY_URL + "/health")]
    jobs += [(name, f"http://localhost:{port}/health") for name, port in TIER_PORTS.items()]
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {pool.submit(probe_health, name, url): name for name, url in jobs}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results[result["name"]] = result
    down = [name for name, result in results.items() if not result.get("ok")]
    return {
        "ok": not down,
        "down": down,
        "gateway": results.get("gateway", {}),
        "tiers": {name: results.get(name, {}) for name in TIER_PORTS},
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def sanitize_filename(filename: str) -> str:
    name = Path(normalize_path(filename)).name or "image.jpg"
    return "".join(ch for ch in name if ch.isalnum() or ch in "._- ").strip() or "image.jpg"


def post_to_gateway(body: bytes, filename: str, strategy: str, content_type: str) -> dict:
    boundary = "----InferPilotDemo" + uuid.uuid4().hex
    safe_name = sanitize_filename(filename)
    payload = b"".join(
        [
            f"--{boundary}\r\n".encode("ascii"),
            (
                f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
            ).encode("utf-8"),
            f"Content-Type: {content_type or 'application/octet-stream'}\r\n\r\n".encode("ascii"),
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
        with urllib.request.urlopen(request, timeout=240) as response:
            raw = response.read(4 * 1024 * 1024).decode("utf-8", "replace")
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read(2 * 1024 * 1024).decode("utf-8", "replace")
        try:
            detail = json.loads(raw)
        except json.JSONDecodeError:
            detail = {"detail": raw[:1500]}
        raise DemoError(exc.code, f"Gateway returned HTTP {exc.code}", detail)
    except urllib.error.URLError as exc:
        raise DemoError(
            503,
            "Cannot reach the gateway at http://localhost:8000. Is Docker running?",
            {"detail": str(exc.reason)},
        )
    except json.JSONDecodeError as exc:
        raise DemoError(502, "Gateway returned a non-JSON response", {"detail": str(exc)})


class DemoError(Exception):
    def __init__(self, status: int, message: str, detail: dict | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.detail = detail or {}


def mock_result(strategy: str, true_label: str | None, image_path: str, filename: str) -> dict:
    category = category_for(image_path, filename)
    hard = category == "HARD"
    fast_conf = 0.22 if hard else 0.91
    tier = "fast"
    predicted = true_label or "unknown"
    fallback_from = None
    degraded = False
    fast_used = None

    if strategy == "always_fast":
        fast_used = fast_conf
        predicted = "camelus dromedarius" if hard else (true_label or "unknown")
    elif strategy == "always_heavy":
        tier = "heavy"
    elif strategy == "round_robin":
        with _MOCK_LOCK:
            index = _MOCK_COUNTER["round_robin"]
            _MOCK_COUNTER["round_robin"] = (index + 1) % len(ROUND_ROBIN_TIERS)
        tier = ROUND_ROBIN_TIERS[index]
    elif strategy in {"rule_based", "hybrid_gate", "hybrid_dumb", "ml_router"}:
        fast_used = fast_conf
        tier = "heavy" if hard or strategy == "hybrid_dumb" else "fast"
    elif strategy in {"correctness_gate_router", "correctness_gate_v3_router", "correctness_gate_v3a_router"}:
        if hard:
            tier = "heavy"
        else:
            tier = "balanced" if strategy.endswith("v3_router") else "fast"
    elif strategy == "single_shot_router":
        tier = "heavy" if hard else "fast"
    else:
        tier = "fast"

    if tier == "fast" and hard:
        predicted = "camelus dromedarius"
    if tier == "balanced" and hard:
        predicted = "papio anubis"
        fallback_from = "balanced"
        degraded = True

    base_latency = {"fast": 18.0, "balanced": 31.0, "heavy": 73.0}[tier]
    latency = base_latency + (7.0 if not hard else 11.0)
    gateway_latency = latency + 6.0
    if tier == "heavy":
        gateway_latency += 210.0

    return {
        "tier": tier,
        "predicted_class": predicted,
        "confidence": 0.985 if tier == "heavy" else (0.93 if not hard else 0.41),
        "latency_ms": round(latency, 2),
        "routed_tier": tier,
        "strategy": strategy,
        "fast_confidence_used_for_routing": fast_used,
        "estimated_load_stage": "light",
        "gateway_latency_ms": round(gateway_latency, 2),
        "timings_ms": {
            "gateway_total": round(gateway_latency, 2),
            "tier_inference": round(latency, 2),
        },
        "fallback_from": fallback_from,
        "degraded_routing": degraded,
        "mock": True,
    }


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>InferPilot Demo</title>
<style>
:root {
  --bg: #f4f7fb;
  --panel: #ffffff;
  --ink: #172033;
  --muted: #5f6b7f;
  --line: #dce3ee;
  --blue: #1769e0;
  --blue-soft: #e8f0fe;
  --green: #138a4b;
  --green-soft: #e5f7ed;
  --red: #c62828;
  --red-soft: #fdeaea;
  --amber: #a76400;
  --amber-soft: #fff4dc;
  --purple: #6a3fd1;
  --purple-soft: #f0eaff;
  --shadow: 0 10px 30px rgba(24, 39, 75, .08);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: "Segoe UI", Inter, system-ui, -apple-system, sans-serif;
  font-size: 18px;
}
body.mock { padding-top: 54px; }
.mock-banner {
  position: fixed; inset: 0 0 auto 0; z-index: 100;
  background: #b00020; color: #fff; text-align: center;
  font-size: clamp(18px, 2.2vw, 30px); font-weight: 900; letter-spacing: .08em;
  padding: 11px 16px; box-shadow: 0 4px 18px rgba(0,0,0,.2);
}
header {
  display: flex; align-items: center; justify-content: space-between; gap: 24px;
  padding: 24px 38px 16px;
}
h1 { margin: 0; font-size: clamp(26px, 2.6vw, 42px); letter-spacing: -.03em; }
.sub { color: var(--muted); font-size: 16px; margin-top: 5px; }
.status {
  display: flex; align-items: center; gap: 12px; background: var(--panel);
  border: 1px solid var(--line); border-radius: 999px; padding: 12px 18px;
  box-shadow: var(--shadow); font-weight: 700; white-space: nowrap;
}
.light { width: 15px; height: 15px; border-radius: 50%; background: #b8c1cf; box-shadow: 0 0 0 4px #eef2f7; }
.status.ok .light { background: var(--green); box-shadow: 0 0 0 4px var(--green-soft), 0 0 14px var(--green); }
.status.bad .light { background: var(--red); box-shadow: 0 0 0 4px var(--red-soft), 0 0 14px var(--red); }
.status small { display: block; color: var(--muted); font-size: 12px; font-weight: 600; }
main { padding: 0 38px 46px; max-width: 1680px; margin: 0 auto; }
.layout { display: grid; grid-template-columns: minmax(360px, 460px) minmax(0, 1fr); gap: 24px; align-items: start; }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 22px; box-shadow: var(--shadow); }
.controls { padding: 24px; position: sticky; top: 18px; }
body.mock .controls { top: 72px; }
.label { display: block; color: var(--muted); font-size: 14px; font-weight: 800; text-transform: uppercase; letter-spacing: .08em; margin: 0 0 9px; }
select, input[type=file] {
  width: 100%; border: 1.5px solid var(--line); border-radius: 13px; padding: 14px 15px;
  background: #fbfdff; color: var(--ink); font: inherit; font-size: 17px;
}
select:focus { outline: 3px solid var(--blue-soft); border-color: var(--blue); }
.filebox { border: 2px dashed #b9c7dc; border-radius: 15px; padding: 15px; text-align: center; background: #fbfdff; color: var(--muted); }
.filebox input { border: 0; background: transparent; padding: 0; }
.preview {
  margin: 17px 0; border-radius: 17px; overflow: hidden; background: #edf1f7;
  border: 1px solid var(--line); min-height: 210px; display: grid; place-items: center;
}
.preview img { width: 100%; height: 300px; object-fit: contain; display: block; background: #dfe5ee; }
.preview .empty { color: var(--muted); font-weight: 700; padding: 60px 20px; text-align: center; }
.image-meta { display: flex; justify-content: space-between; gap: 12px; color: var(--muted); font-size: 15px; margin: -7px 0 17px; }
.image-meta strong { color: var(--ink); }
.buttons { display: grid; gap: 11px; }
.row { display: grid; grid-template-columns: 1fr 1fr; gap: 11px; }
button {
  border: 0; border-radius: 13px; padding: 15px 18px; font: inherit; font-weight: 800;
  cursor: pointer; transition: transform .08s, filter .15s; color: var(--ink); background: #e9eef6;
}
button:hover { filter: brightness(.97); }
button:active { transform: translateY(1px); }
button:disabled { opacity: .45; cursor: not-allowed; }
button.primary { background: var(--blue); color: #fff; }
button.dark { background: #24344f; color: #fff; }
button.ghost { background: #fff; border: 1.5px solid var(--line); }
button.warn { background: var(--amber-soft); color: var(--amber); }
.links { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 17px; }
.links a { text-decoration: none; text-align: center; border: 1.5px solid var(--line); border-radius: 11px; padding: 11px 8px; color: var(--blue); font-size: 14px; font-weight: 800; background: #fff; }
.results { min-height: 560px; padding: 24px; }
.results-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; gap: 16px; }
h2 { margin: 0; font-size: clamp(20px, 1.8vw, 28px); }
.hint { color: var(--muted); font-size: 15px; }
.cards { display: grid; gap: 18px; }
.cards.compare { grid-template-columns: repeat(3, minmax(0, 1fr)); align-items: start; }
.card { border: 1px solid var(--line); border-radius: 18px; padding: 20px; background: #fcfdff; }
.card h3 { margin: 0 0 13px; font-size: 18px; display: flex; align-items: center; justify-content: space-between; gap: 10px; }
.badge { display: inline-block; border-radius: 999px; padding: 5px 11px; font-size: 13px; font-weight: 900; text-transform: uppercase; letter-spacing: .04em; }
.badge.fast { background: var(--green-soft); color: var(--green); }
.badge.balanced { background: var(--amber-soft); color: var(--amber); }
.badge.heavy { background: var(--purple-soft); color: var(--purple); }
.badge.gray { background: #edf1f7; color: var(--muted); }
.verdict { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 10px 0 14px; }
.kv { background: #f1f5fa; border-radius: 12px; padding: 11px 13px; min-width: 0; }
.kv span { display: block; font-size: 12px; text-transform: uppercase; letter-spacing: .07em; color: var(--muted); font-weight: 800; margin-bottom: 4px; }
.kv strong { display: block; font-size: 16px; overflow-wrap: anywhere; }
.correct { color: var(--green); }
.wrong { color: var(--red); }
.metrics { display: grid; grid-template-columns: repeat(2, 1fr); gap: 9px; }
.metric { border-top: 1px solid var(--line); padding-top: 9px; }
.metric span { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .07em; font-weight: 800; }
.metric b { display: block; font-size: 17px; margin-top: 2px; }
.note { margin-top: 12px; padding: 10px 12px; border-radius: 10px; background: var(--amber-soft); color: var(--amber); font-size: 14px; font-weight: 700; }
.empty-state { display: grid; place-items: center; min-height: 460px; text-align: center; color: var(--muted); }
.empty-state .big { font-size: 54px; color: #c8d3e3; margin-bottom: 10px; }
.session { margin-top: 24px; padding: 24px; }
.session-top { display: flex; justify-content: space-between; gap: 18px; align-items: start; margin-bottom: 16px; }
.summary { display: flex; flex-wrap: wrap; gap: 10px; justify-content: flex-end; }
.stat { background: #f1f5fa; border-radius: 13px; padding: 10px 14px; min-width: 120px; }
.stat span { display: block; color: var(--muted); font-size: 12px; text-transform: uppercase; font-weight: 800; letter-spacing: .06em; }
.stat b { font-size: 20px; }
.bar { display: flex; height: 24px; border-radius: 999px; overflow: hidden; background: #edf1f7; margin: 14px 0 9px; }
.bar div { min-width: 2px; }
.bar .fast { background: #3cb371; }
.bar .balanced { background: #e7a72e; }
.bar .heavy { background: #8060d8; }
.legend { display: flex; gap: 18px; flex-wrap: wrap; color: var(--muted); font-size: 14px; font-weight: 700; }
.dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }
.dot.fast { background: #3cb371; } .dot.balanced { background: #e7a72e; } .dot.heavy { background: #8060d8; }
.table-wrap { overflow-x: auto; margin-top: 18px; }
table { width: 100%; border-collapse: collapse; font-size: 15px; }
th, td { text-align: left; padding: 10px 9px; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }
td.pred { max-width: 230px; overflow: hidden; text-overflow: ellipsis; }
.error { margin-bottom: 16px; border: 1px solid #f3b6b6; background: var(--red-soft); color: var(--red); padding: 14px 16px; border-radius: 13px; font-weight: 700; }
.spinner { display: inline-block; width: 17px; height: 17px; border: 3px solid rgba(255,255,255,.35); border-top-color: #fff; border-radius: 50%; animation: spin .8s linear infinite; vertical-align: -3px; margin-right: 7px; }
@keyframes spin { to { transform: rotate(360deg); } }
details { margin-top: 13px; }
summary { cursor: pointer; color: var(--blue); font-size: 14px; font-weight: 800; }
pre { background: #111827; color: #d7e2f3; padding: 14px; border-radius: 12px; overflow: auto; font-size: 12px; line-height: 1.45; max-height: 340px; }
@media (max-width: 1120px) {
  .layout { grid-template-columns: 1fr; }
  .controls { position: static; }
  .cards.compare { grid-template-columns: 1fr; }
}
@media (max-width: 680px) {
  header { padding: 18px 18px 12px; flex-direction: column; align-items: stretch; }
  main { padding: 0 14px 30px; }
  .links { grid-template-columns: 1fr; }
  .summary { justify-content: flex-start; }
}
</style>
</head>
<body>
<div id="mockBanner" class="mock-banner" style="display:none">MOCK DATA - NOT REAL</div>
<header>
  <div>
    <h1>InferPilot live routing demo</h1>
    <div class="sub">Pick a held-out image, choose a strategy, and compare what the gateway actually does.</div>
  </div>
  <div id="status" class="status"><span class="light"></span><span><b id="statusText">Checking stack...</b><small id="statusSub">gateway:8000 + tiers:8001-8003</small></span></div>
</header>
<main>
  <div class="layout">
    <section class="panel controls">
      <label class="label" for="imageSelect">Demo image</label>
      <select id="imageSelect"><option value="">Loading images...</option></select>
      <div class="preview" id="preview"><div class="empty">Select a demo image or upload one below.</div></div>
      <div class="image-meta"><span id="imageName">No image selected</span><strong id="imageLabel"></strong></div>
      <label class="label">Or upload a local image</label>
      <div class="filebox"><input id="fileInput" type="file" accept="image/*"><div style="margin-top:7px;font-size:13px">Raw bytes are sent to the gateway as multipart/form-data.</div></div>
      <div style="height:17px"></div>
      <label class="label" for="strategy">Routing strategy</label>
      <select id="strategy"></select>
      <div style="height:15px"></div>
      <div class="buttons">
        <button class="primary" id="sendBtn">Send through gateway</button>
        <div class="row">
          <button class="dark" id="compareBtn">Compare 3 strategies</button>
          <button class="warn" id="warmBtn">Warm-up only</button>
        </div>
      </div>
      <div class="links">
        <a id="grafanaLink" href="#" target="_blank" rel="noopener">Grafana</a>
        <a id="promLink" href="#" target="_blank" rel="noopener">Prometheus</a>
        <a id="swaggerLink" href="#" target="_blank" rel="noopener">Swagger</a>
      </div>
    </section>
    <section class="panel results">
      <div class="results-head"><h2 id="resultTitle">Result</h2><span class="hint" id="resultHint">No request yet</span></div>
      <div id="errorBox"></div>
      <div id="cards" class="cards"><div class="empty-state"><div><div class="big">→</div><div>Choose an image and send it through the gateway.</div></div></div></div>
    </section>
  </div>
  <section class="panel session">
    <div class="session-top">
      <div><h2>Session</h2><div class="hint">Send and Compare requests are logged. Warm-up is deliberately excluded.</div></div>
      <div class="summary">
        <div class="stat"><span>Requests</span><b id="statRequests">0</b></div>
        <div class="stat"><span>Normalized cost</span><b id="statCost">0.000</b></div>
        <div class="stat"><span>Always-heavy baseline</span><b id="statBase">0.000</b></div>
        <div class="stat"><span>Savings</span><b id="statSave">0%</b></div>
        <div class="stat"><span>Heavy share</span><b id="statHeavy">0%</b></div>
        <button class="ghost" id="resetBtn">Reset</button>
      </div>
    </div>
    <div class="bar" id="tierBar"><div class="fast" style="flex:0"></div><div class="balanced" style="flex:0"></div><div class="heavy" style="flex:0"></div></div>
    <div class="legend"><span><i class="dot fast"></i>Fast</span><span><i class="dot balanced"></i>Balanced</span><span><i class="dot heavy"></i>Heavy</span></div>
    <div class="table-wrap"><table><thead><tr><th>#</th><th>Image</th><th>Strategy</th><th>Tier</th><th>Prediction</th><th>True label</th><th>Verdict</th><th>Confidence</th><th>Latency</th><th>Cost</th></tr></thead><tbody id="sessionBody"><tr><td colspan="10" style="color:#5f6b7f">No requests logged yet.</td></tr></tbody></table></div>
  </section>
</main>
<script>
const CONFIG = __CONFIG__;
const COSTS = CONFIG.costs;
const STRATEGIES = CONFIG.strategies;
const state = { images: [], current: null, session: [], busy: false, mock: CONFIG.mock };
const $ = (id) => document.getElementById(id);
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const norm = (value) => String(value ?? '').trim().toLowerCase();

function init() {
  if (state.mock) {
    document.body.classList.add('mock');
    $('mockBanner').style.display = 'block';
  }
  $('grafanaLink').href = CONFIG.grafana;
  $('promLink').href = CONFIG.prometheus;
  $('swaggerLink').href = CONFIG.gateway + '/docs';
  const select = $('strategy');
  for (const [value, label] of Object.entries(STRATEGIES)) {
    const option = document.createElement('option');
    option.value = value;
    option.textContent = label;
    if (value === 'correctness_gate_router') option.selected = true;
    select.appendChild(option);
  }
  $('imageSelect').addEventListener('change', onSelectImage);
  $('fileInput').addEventListener('change', onFile);
  $('sendBtn').addEventListener('click', onSend);
  $('compareBtn').addEventListener('click', onCompare);
  $('warmBtn').addEventListener('click', onWarmup);
  $('resetBtn').addEventListener('click', resetSession);
  loadImages();
  pollHealth();
  setInterval(pollHealth, 5000);
}

async function loadImages() {
  try {
    const response = await fetch('/api/images', { cache: 'no-store' });
    const data = await response.json();
    state.images = data.images || [];
    const select = $('imageSelect');
    select.innerHTML = '';
    if (!state.images.length) {
      select.innerHTML = '<option value="">No images found</option>';
      return;
    }
    const groups = { HARD: [], EASY: [], KNOWN: [], OTHER: [] };
    state.images.forEach((image, index) => {
      const key = groups[image.category] ? image.category : 'OTHER';
      groups[key].push({ image, index });
    });
    for (const [category, items] of Object.entries(groups)) {
      if (!items.length) continue;
      const optgroup = document.createElement('optgroup');
      optgroup.label = category + ' (' + items.length + ')';
      for (const { image, index } of items) {
        const option = document.createElement('option');
        option.value = String(index);
        option.textContent = image.filename + ' — ' + (image.true_label || 'unknown');
        optgroup.appendChild(option);
      }
      select.appendChild(optgroup);
    }
    select.value = String(state.images.findIndex((image) => image.category === 'HARD')) >= 0
      ? String(state.images.findIndex((image) => image.category === 'HARD'))
      : '0';
    onSelectImage();
  } catch (error) {
    showError('Could not load demo images: ' + error.message);
  }
}

function onSelectImage() {
  const index = Number($('imageSelect').value);
  const image = state.images[index];
  if (!image) return;
  $('fileInput').value = '';
  state.current = { name: image.filename, path: image.image_path, label: image.true_label, category: image.category, source: 'demo', url: image.image_url };
  $('preview').innerHTML = '<img alt="' + esc(image.filename) + '" src="' + esc(image.image_url) + '">';
  $('imageName').textContent = image.filename + '  ·  ' + image.category;
  $('imageLabel').textContent = image.true_label || '';
}

function onFile(event) {
  const file = event.target.files && event.target.files[0];
  if (!file) return;
  $('imageSelect').value = '';
  const url = URL.createObjectURL(file);
  state.current = { name: file.name, path: '', label: null, category: 'OTHER', source: 'upload', url, blob: file };
  $('preview').innerHTML = '<img alt="' + esc(file.name) + '" src="' + url + '">';
  $('imageName').textContent = file.name + '  ·  local upload';
  $('imageLabel').textContent = 'true label unknown';
}

async function currentBlob() {
  if (!state.current) throw new Error('Choose or upload an image first.');
  if (state.current.blob) return state.current.blob;
  const response = await fetch(state.current.url, { cache: 'no-store' });
  if (!response.ok) throw new Error('Could not read the selected image.');
  return await response.blob();
}

async function routeOnce(strategy) {
  const blob = await currentBlob();
  const headers = {
    'Content-Type': blob.type || 'application/octet-stream',
    'X-Image-Path': encodeURIComponent(state.current.path || ''),
    'X-Image-Name': encodeURIComponent(state.current.name || 'image.jpg')
  };
  const response = await fetch('/api/route?strategy=' + encodeURIComponent(strategy), { method: 'POST', headers, body: blob });
  let data;
  try { data = await response.json(); } catch (error) { throw new Error('Server returned an invalid response.'); }
  if (!response.ok || !data.ok) {
    const detail = data.detail ? ' — ' + JSON.stringify(data.detail) : '';
    throw new Error((data.error || ('HTTP ' + response.status)) + detail);
  }
  data._local = { true_label: data.true_label || state.current.label, image_name: state.current.name, category: state.current.category };
  return data;
}

async function onSend() {
  if (state.busy) return;
  clearError();
  state.busy = true;
  setBusy(true, $('sendBtn'));
  try {
    const strategy = $('strategy').value;
    const data = await routeOnce(strategy);
    addToSession(data, STRATEGIES[strategy] || strategy);
    renderCards([{ title: STRATEGIES[strategy] || strategy, data }], false);
    $('resultTitle').textContent = 'Result';
    $('resultHint').textContent = new Date().toLocaleTimeString();
  } catch (error) {
    showError(error.message);
  } finally {
    state.busy = false;
    setBusy(false, $('sendBtn'));
  }
}

async function onCompare() {
  if (state.busy) return;
  clearError();
  state.busy = true;
  setBusy(true, $('compareBtn'));
  try {
    const chosen = $('strategy').value;
    const names = ['always_fast', 'always_heavy', chosen];
    const unique = [...new Set(names)];
    $('resultHint').textContent = 'Running ' + unique.length + ' live requests...';
    const results = await Promise.all(unique.map((strategy) => routeOnce(strategy)));
    const cards = results.map((data, index) => ({ title: STRATEGIES[unique[index]] || unique[index], data }));
    for (const item of cards) addToSession(item.data, item.title);
    renderCards(cards, true);
    $('resultTitle').textContent = 'Side-by-side comparison';
    $('resultHint').textContent = new Date().toLocaleTimeString();
  } catch (error) {
    showError(error.message);
  } finally {
    state.busy = false;
    setBusy(false, $('compareBtn'));
  }
}

async function onWarmup() {
  if (state.busy) return;
  if (!state.current) { showError('Choose or upload an image first.'); return; }
  clearError();
  state.busy = true;
  setBusy(true, $('warmBtn'));
  try {
    const sequence = ['always_fast', 'round_robin', 'round_robin', 'round_robin', 'always_heavy'];
    const data = [];
    for (const strategy of sequence) data.push(await routeOnce(strategy));
    const cards = data.map((item, index) => ({
      title: (index + 1) + '. ' + (STRATEGIES[sequence[index]] || sequence[index]),
      data: item,
      noSession: true
    }));
    renderCards(cards, true);
    $('resultTitle').textContent = 'Warm-up sequence (not logged)';
    $('resultHint').textContent = 'Cache, connection pool, and load signal warm-up';
  } catch (error) {
    showError(error.message);
  } finally {
    state.busy = false;
    setBusy(false, $('warmBtn'));
  }
}

function setBusy(busy, button) {
  for (const id of ['sendBtn', 'compareBtn', 'warmBtn']) $(id).disabled = busy;
  if (busy) button.innerHTML = '<span class="spinner"></span>' + button.textContent;
  else button.textContent = button.textContent.replace(/^\s+/, '');
}

function tierOf(data) {
  return (data.result && (data.result.routed_tier || data.result.tier)) || 'unknown';
}

function costOf(result) {
  const tier = result.routed_tier || result.tier || 'fast';
  const final = COSTS[tier] ?? 0;
  const fastUsed = result.fast_confidence_used_for_routing;
  if (fastUsed !== null && fastUsed !== undefined && tier !== 'fast') return COSTS.fast + final;
  return final;
}

function cardHtml(title, data, noSession) {
  const result = data.result || {};
  const tier = tierOf(data);
  const trueLabel = data._local?.true_label || data.true_label || '';
  const predicted = result.predicted_class || '—';
  const correct = trueLabel ? norm(predicted) === norm(trueLabel) : null;
  const verdict = correct === null ? '<span class="badge gray">No true label</span>' : (correct ? '<span class="correct">CORRECT</span>' : '<span class="wrong">WRONG</span>');
  const cost = costOf(result);
  const savings = Math.max(0, COSTS.heavy - cost);
  const notes = [];
  if (result.fallback_from) notes.push('Fallback from ' + esc(result.fallback_from));
  if (result.degraded_routing) notes.push('Degraded routing');
  if (result.mock) notes.push('Mock response');
  if (noSession) notes.push('Warm-up: not logged');
  return '<article class="card"><h3><span>' + esc(title) + '</span><span class="badge ' + esc(tier) + '">' + esc(tier) + '</span></h3>'
    + '<div class="verdict">'
    + '<div class="kv"><span>Prediction</span><strong>' + esc(predicted) + '</strong></div>'
    + '<div class="kv"><span>True label</span><strong>' + esc(trueLabel || 'unknown') + '</strong></div>'
    + '<div class="kv"><span>Verdict</span><strong>' + verdict + '</strong></div>'
    + '<div class="kv"><span>Savings vs heavy</span><strong>' + savings.toFixed(3) + '</strong></div>'
    + '</div>'
    + '<div class="metrics">'
    + '<div class="metric"><span>Confidence</span><b>' + (result.confidence !== undefined && result.confidence !== null ? (Number(result.confidence) * 100).toFixed(1) + '%' : '—') + '</b></div>'
    + '<div class="metric"><span>Tier latency</span><b>' + (result.latency_ms ?? '—') + ' ms</b></div>'
    + '<div class="metric"><span>End-to-end</span><b>' + (result.gateway_latency_ms ?? '—') + ' ms</b></div>'
    + '<div class="metric"><span>Normalized cost</span><b>' + cost.toFixed(4) + '</b></div>'
    + '</div>'
    + (notes.length ? '<div class="note">' + notes.join(' · ') + '</div>' : '')
    + '<details><summary>Raw JSON</summary><pre>' + esc(JSON.stringify(data, null, 2)) + '</pre></details>'
    + '</article>';
}

function renderCards(items, compare) {
  const container = $('cards');
  container.className = 'cards' + (compare ? ' compare' : '');
  container.innerHTML = items.map((item) => cardHtml(item.title, item.data, item.noSession)).join('');
}

function addToSession(data, title) {
  const result = data.result || {};
  const tier = tierOf(data);
  const trueLabel = data._local?.true_label || data.true_label || '';
  const correct = trueLabel ? norm(result.predicted_class) === norm(trueLabel) : null;
  state.session.push({
    image: data._local?.image_name || '—',
    strategy: title,
    tier,
    predicted: result.predicted_class || '—',
    trueLabel: trueLabel || 'unknown',
    correct,
    confidence: result.confidence,
    latency: result.gateway_latency_ms ?? result.latency_ms,
    cost: costOf(result)
  });
  renderSession();
}

function renderSession() {
  const rows = state.session;
  const body = $('sessionBody');
  if (!rows.length) {
    body.innerHTML = '<tr><td colspan="10" style="color:#5f6b7f">No requests logged yet.</td></tr>';
  } else {
    body.innerHTML = rows.map((row, index) => {
      const verdict = row.correct === null ? '<span class="badge gray">unknown</span>' : (row.correct ? '<span class="correct">CORRECT</span>' : '<span class="wrong">WRONG</span>');
      return '<tr><td>' + (index + 1) + '</td><td>' + esc(row.image) + '</td><td>' + esc(row.strategy) + '</td>'
        + '<td><span class="badge ' + esc(row.tier) + '">' + esc(row.tier) + '</span></td>'
        + '<td class="pred">' + esc(row.predicted) + '</td><td>' + esc(row.trueLabel) + '</td><td>' + verdict + '</td>'
        + '<td>' + (row.confidence !== undefined && row.confidence !== null ? (Number(row.confidence) * 100).toFixed(1) + '%' : '—') + '</td>'
        + '<td>' + (row.latency ?? '—') + ' ms</td><td>' + row.cost.toFixed(4) + '</td></tr>';
    }).join('');
  }
  const totalCost = rows.reduce((sum, row) => sum + row.cost, 0);
  const baseline = rows.length * COSTS.heavy;
  const counts = { fast: 0, balanced: 0, heavy: 0 };
  for (const row of rows) if (counts[row.tier] !== undefined) counts[row.tier] += 1;
  $('statRequests').textContent = String(rows.length);
  $('statCost').textContent = totalCost.toFixed(3);
  $('statBase').textContent = baseline.toFixed(3);
  $('statSave').textContent = baseline > 0 ? Math.round((1 - totalCost / baseline) * 100) + '%' : '0%';
  $('statHeavy').textContent = rows.length ? Math.round(counts.heavy / rows.length * 100) + '%' : '0%';
  const bar = $('tierBar');
  bar.children[0].style.flex = String(counts.fast);
  bar.children[1].style.flex = String(counts.balanced);
  bar.children[2].style.flex = String(counts.heavy);
}

function resetSession() {
  state.session = [];
  renderSession();
}

async function pollHealth() {
  const status = $('status');
  try {
    const response = await fetch('/api/health', { cache: 'no-store' });
    const data = await response.json();
    status.classList.toggle('ok', Boolean(data.ok));
    status.classList.toggle('bad', !data.ok);
    $('statusText').textContent = data.ok ? 'All systems healthy' : 'Stack degraded';
    $('statusSub').textContent = data.ok ? 'gateway + fast + balanced + heavy' : 'DOWN: ' + (data.down || []).join(', ');
  } catch (error) {
    status.classList.remove('ok');
    status.classList.add('bad');
    $('statusText').textContent = 'Demo server unreachable';
    $('statusSub').textContent = error.message;
  }
}

function showError(message) {
  $('errorBox').innerHTML = '<div class="error">' + esc(message) + '</div>';
}

function clearError() {
  $('errorBox').innerHTML = '';
}

init();
</script>
</body>
</html>
"""


def build_config() -> dict:
    strategies = {
        "always_fast": "Always Fast",
        "always_heavy": "Always Heavy",
        "round_robin": "Round Robin",
        "rule_based": "Rule-based (0.7)",
        "single_shot_router": "Single-shot router",
        "correctness_gate_router": "V2b gate (ours)",
        "correctness_gate_v3_router": "V3 gate",
        "correctness_gate_v3a_router": "V3a gate",
        "hybrid_gate": "Hybrid gate",
        "hybrid_dumb": "Hybrid dumb",
        "ml_router": "ML router (slow under load)",
    }
    return {
        "mock": MOCK,
        "gateway": GATEWAY_URL,
        "grafana": GRAFANA_URL,
        "prometheus": PROM_URL,
        "costs": COSTS,
        "strategies": strategies,
    }


def render_html() -> bytes:
    config = json.dumps(build_config()).replace("</", "<\\/")
    return HTML.replace("__CONFIG__", config).encode("utf-8")


class DemoHandler(BaseHTTPRequestHandler):
    server_version = "InferPilotDemo/1.0"

    def log_message(self, format: str, *args) -> None:
        print(f"[demo] {self.address_string()} {format % args}")

    def send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: dict | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_json(self, status: int, payload: dict) -> None:
        self.send_bytes(status, json.dumps(payload).encode("utf-8"), "application/json")

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        if path in {"/", "/index.html"}:
            self.send_bytes(200, render_html(), "text/html; charset=utf-8")
            return
        if path == "/favicon.ico":
            svg = (
                b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
                b'<rect width="64" height="64" rx="14" fill="#1769e0"/>'
                b'<path d="M17 44V20h7v24zm12 0V20h18v7H36v3h10v7H36v7z" fill="white"/>'
                b"</svg>"
            )
            self.send_bytes(200, svg, "image/svg+xml")
            return
        if path == "/api/images":
            self.send_json(200, IMAGES_CACHE)
            return
        if path == "/api/health":
            self.send_json(200, health_snapshot())
            return
        if path == "/health":
            status, body, raw = http_json(GATEWAY_URL + "/health", timeout=3.0)
            if body is not None:
                merged: dict[str, object] = {}
                if isinstance(body, dict):
                    merged.update(body)
                else:
                    merged["gateway"] = body
                merged["ok"] = 200 <= status < 300
                self.send_json(status if 200 <= status < 300 else 503, merged)
            else:
                self.send_json(503 if not (200 <= status < 300) else 200, {"ok": 200 <= status < 300, "raw": raw})
            return
        if path == "/image":
            query = urllib.parse.parse_qs(parsed.query)
            requested = (query.get("path") or [""])[0]
            image = resolve_local_image(requested)
            if image is None:
                self.send_json(404, {"ok": False, "error": "Image not found or path not allowed"})
                return
            content_type = mimetypes.guess_type(image.name)[0] or "application/octet-stream"
            try:
                data = image.read_bytes()
            except OSError as exc:
                self.send_json(500, {"ok": False, "error": str(exc)})
                return
            self.send_bytes(200, data, content_type)
            return
        self.send_json(404, {"ok": False, "error": "Not found"})

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/route":
            self.send_json(404, {"ok": False, "error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            self.send_json(400, {"ok": False, "error": "Empty upload"})
            return
        if length > MAX_UPLOAD_BYTES:
            self.send_json(413, {"ok": False, "error": "Upload too large (max 25 MB)"})
            return
        body = self.rfile.read(length)
        query = urllib.parse.parse_qs(parsed.query)
        strategy = (query.get("strategy") or ["correctness_gate_router"])[0]
        valid = set(build_config()["strategies"])
        if strategy not in valid:
            self.send_json(400, {"ok": False, "error": f"Unknown strategy: {strategy}"})
            return
        image_path = urllib.parse.unquote(self.headers.get("X-Image-Path", ""))
        filename = urllib.parse.unquote(self.headers.get("X-Image-Name", "")) or Path(image_path).name or "upload.jpg"
        content_type = self.headers.get("Content-Type", "application/octet-stream")
        true_label = lookup_true_label(image_path, filename)
        image_label = normalize_path(image_path) or Path(filename).name
        try:
            if MOCK:
                time.sleep(0.18)
                result = mock_result(strategy, true_label, image_path, filename)
            else:
                result = post_to_gateway(body, filename, strategy, content_type)
        except DemoError as exc:
            self.send_json(
                exc.status,
                {"ok": False, "error": exc.message, "detail": exc.detail, "strategy": strategy},
            )
            return
        except Exception as exc:
            self.send_json(500, {"ok": False, "error": f"Demo server error: {exc}", "strategy": strategy})
            return
        self.send_json(
            200,
            {
                "ok": True,
                "result": result,
                "true_label": true_label,
                "image_label": image_label,
                "strategy": strategy,
            },
        )


def main() -> int:
    global MOCK
    parser = argparse.ArgumentParser(description="InferPilot offline demo GUI")
    parser.add_argument("--mock", action="store_true", help="Use realistic fake responses without the stack")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    MOCK = args.mock

    source = IMAGES_CACHE.get("source") or "built-in known-image fallback"
    print(f"[demo] {IMAGES_CACHE['count']} demo images loaded from {source}")
    print(f"[demo] gateway: {GATEWAY_URL}  mode: {'MOCK' if MOCK else 'LIVE'}")
    if MOCK:
        print("[demo] MOCK DATA - NOT REAL")

    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    url = f"http://{'localhost' if args.host in {'127.0.0.1', '0.0.0.0'} else args.host}:{args.port}/"
    print(f"[demo] open {url}")
    if not args.no_browser:
        threading.Timer(0.9, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[demo] stopping")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
