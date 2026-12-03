#!/usr/bin/env python3
"""InferPilot live demo, v2 (stdlib only).

Run from Windows:   python demo\\app_v2.py            (or: py demo\\app_v2.py)
Options:            --mock        fake gateway responses, for rehearsing the UI
                    --no-browser  do not open the browser automatically
                    --port 5000

Needs: demo/demo_images.json (written by demo/verify_images.py) and the gateway
running at http://localhost:8000.  Nothing here modifies the gateway.
"""
import argparse
import csv
import json
import mimetypes
import os
import random
import sys
import time
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlrequest
from urllib.parse import parse_qs, urlparse

DEMO_DIR = Path(__file__).resolve().parent
ROOT = DEMO_DIR.parent

GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://localhost:8000")
FAST_URL = os.environ.get("FAST_URL", "http://localhost:8001")
BALANCED_URL = os.environ.get("BALANCED_URL", "http://localhost:8002")
HEAVY_URL = os.environ.get("HEAVY_URL", "http://localhost:8003")
GRAFANA_URL = os.environ.get("GRAFANA_URL", "http://localhost:3000")
PROM_URL = os.environ.get("PROM_URL", "http://localhost:9090")

STRATEGIES = {
    "always_fast", "always_heavy", "round_robin", "rule_based", "single_shot_router",
    "correctness_gate_router", "correctness_gate_v3_router", "correctness_gate_v3a_router",
    "hybrid_gate", "hybrid_dumb", "ml_router",
}
PRE_CALL = {"ml_router", "rule_based", "hybrid_gate", "hybrid_dumb"}

CTX = {"mock": False, "images": [], "held": {}, "warn": ""}
_rr = {"n": 0}


# --------------------------------------------------------------------------- data
def load_images():
    p = DEMO_DIR / "demo_images.json"
    if not p.exists():
        return [], "demo_images.json not found. Run demo\\verify_images.py first."
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [], "Could not read demo_images.json: %s" % e
    imgs = []
    for it in data.get("images", []):
        path = ROOT / it["image_path"]
        imgs.append({
            "file": Path(it["image_path"]).name,
            "path": str(path),
            "label": it.get("true_label", ""),
            "category": it.get("category", "EASY"),
            "v2b_tier": it.get("v2b_tier", ""),
            "missing": not path.exists(),
        })
    imgs.sort(key=lambda x: 0 if x["category"] == "EASY" else 1)  # stable
    for i, im in enumerate(imgs):
        im["i"] = i
    return imgs, ""


def load_held():
    p = ROOT / "router" / "held_out_images.csv"
    out = {}
    if p.exists():
        try:
            with p.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    out[Path(row["image_path"]).name] = row["true_label"]
        except (OSError, KeyError, ValueError):
            pass
    return out


# --------------------------------------------------------------------------- gateway
def post_gateway(strategy, filename, data):
    boundary = "----inferpilot" + uuid.uuid4().hex
    safe = "".join(c for c in filename if c.isalnum() or c in "._-") or "image.jpg"
    ctype = mimetypes.guess_type(safe)[0] or "image/jpeg"
    head = (
        "--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"%s\"\r\n"
        "Content-Type: %s\r\n\r\n" % (boundary, safe, ctype)
    ).encode()
    body = head + data + ("\r\n--%s--\r\n" % boundary).encode()
    req = urlrequest.Request(
        "%s/route?strategy=%s" % (GATEWAY_URL, strategy), data=body, method="POST",
        headers={"Content-Type": "multipart/form-data; boundary=" + boundary},
    )
    try:
        with urlrequest.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))
    except urlerror.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8")[:200]
        except Exception:
            pass
        raise RuntimeError("Gateway answered HTTP %s. %s" % (e.code, detail))
    except urlerror.URLError:
        raise RuntimeError("Cannot reach the gateway at %s. Is Docker running and the stack healthy?" % GATEWAY_URL)
    except (TimeoutError, OSError):
        raise RuntimeError("The gateway took too long to answer (60 s).")


def mock_route(strategy, truth, category):
    hard = category == "HARD"
    if strategy == "always_fast":
        tier = "fast"
    elif strategy == "always_heavy":
        tier = "heavy"
    elif strategy == "round_robin":
        tier = ["fast", "balanced", "heavy"][_rr["n"] % 3]
        _rr["n"] += 1
    elif strategy in PRE_CALL:
        tier = "heavy" if hard else "fast"
    else:
        tier = "heavy" if hard else random.choice(["fast", "balanced"])
    right = tier == "heavy" or not hard
    pred = truth if (right and truth) else "camelus dromedarius"
    time.sleep(random.uniform(0.05, 0.2))
    return {
        "tier": tier, "predicted_class": pred, "confidence": round(random.uniform(0.6, 1.0), 4),
        "latency_ms": round(random.uniform(5, 25), 2), "routed_tier": tier, "strategy": strategy,
        "fast_confidence_used_for_routing": round(random.uniform(0.4, 0.9), 4) if strategy in PRE_CALL else None,
        "estimated_load_stage": "light", "gateway_latency_ms": round(random.uniform(60, 260), 2),
        "timings_ms": {}, "fallback_from": None, "degraded_routing": None,
    }


def check_health(url):
    try:
        with urlrequest.urlopen(url + "/health", timeout=1.5) as r:
            return r.status == 200
    except Exception:
        return False


def health():
    if CTX["mock"]:
        return {k: True for k in ("gateway", "fast", "balanced", "heavy")}
    urls = {"gateway": GATEWAY_URL, "fast": FAST_URL, "balanced": BALANCED_URL, "heavy": HEAVY_URL}
    with ThreadPoolExecutor(4) as ex:
        futs = {k: ex.submit(check_health, u) for k, u in urls.items()}
        return {k: f.result() for k, f in futs.items()}


# --------------------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    server_version = "InferPilotDemo/2"

    def log_message(self, *a):
        pass

    def _send(self, status, body, ctype):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, obj, status=200):
        self._send(status, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        u = urlparse(self.path)
        try:
            if u.path in ("/", "/index.html"):
                cfg = {
                    "images": [{k: im[k] for k in ("i", "file", "label", "category", "v2b_tier", "missing")} for im in CTX["images"]],
                    "urls": {"grafana": GRAFANA_URL, "prom": PROM_URL, "swagger": GATEWAY_URL + "/docs"},
                    "mock": CTX["mock"], "warn": CTX["warn"],
                }
                page = PAGE.replace("__CFG__", json.dumps(cfg).replace("</", "<\\/"))
                self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            elif u.path == "/api/health":
                self._json(health())
            elif u.path.startswith("/img/"):
                try:
                    im = CTX["images"][int(u.path[5:])]
                    data = Path(im["path"]).read_bytes()
                except (ValueError, IndexError, OSError):
                    return self._send(404, b"not found", "text/plain")
                self._send(200, data, mimetypes.guess_type(im["file"])[0] or "image/jpeg")
            else:
                self._send(404, b"not found", "text/plain")
        except Exception as e:  # never kill the server
            self._json({"error": str(e)}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/api/send":
            return self._send(404, b"not found", "text/plain")
        try:
            q = parse_qs(u.query)
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            strategy = (q.get("strategy") or [""])[0]
            if strategy not in STRATEGIES:
                return self._json({"error": "Unknown strategy '%s'." % strategy}, 400)
            demo = (q.get("demo") or [None])[0]
            if demo is not None:
                try:
                    im = CTX["images"][int(demo)]
                except (ValueError, IndexError):
                    return self._json({"error": "Unknown demo image."}, 400)
                try:
                    data = Path(im["path"]).read_bytes()
                except OSError:
                    return self._json({"error": "Image file missing: %s" % im["path"]}, 404)
                name, truth, cat = im["file"], im["label"], im["category"]
            else:
                name = (q.get("name") or ["upload.jpg"])[0]
                data, cat = body, "UPLOAD"
                truth = CTX["held"].get(Path(name).name)
                if not data:
                    return self._json({"error": "The uploaded file was empty."}, 400)
            t0 = time.time()
            try:
                g = mock_route(strategy, truth, cat) if CTX["mock"] else post_gateway(strategy, name, data)
            except RuntimeError as e:
                return self._json({"error": str(e)}, 502)
            self._json({"gateway": g, "truth": truth, "image": name, "wall_ms": round((time.time() - t0) * 1000, 1)})
        except Exception as e:
            self._json({"error": "Unexpected error: %s" % e}, 500)


# --------------------------------------------------------------------------- page
PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>InferPilot - live routing demo</title>
<style>
:root{
  --bg:#080c14; --bg2:#0d1422; --card:#111a2b; --card2:#182540;
  --line:rgba(148,163,184,.14); --line2:rgba(148,163,184,.28);
  --text:#eaf0fa; --muted:#93a1ba; --dim:#5d6b86;
  --fast:#34d399; --bal:#fbbf24; --heavy:#fb7185; --accent:#7aa2ff; --ok:#34d399; --bad:#fb7185;
  --r:18px;
  --font:"Segoe UI Variable Display","Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif;
  --mono:"Cascadia Mono","Cascadia Code",Consolas,ui-monospace,monospace;
}
*{box-sizing:border-box}
html{font-size:clamp(14px,.8vw + 6px,19px)}
body{margin:0;min-height:100vh;font-family:var(--font);color:var(--text);line-height:1.45;-webkit-font-smoothing:antialiased;
  background:radial-gradient(1100px 560px at 88% -12%,rgba(122,162,255,.13),transparent 60%),radial-gradient(900px 520px at -8% 108%,rgba(52,211,153,.07),transparent 60%),var(--bg)}
button,select,input{font:inherit;color:inherit}
.app{max-width:110rem;margin:0 auto;padding:.8rem 1.6rem 5rem;display:flex;flex-direction:column;gap:.8rem}
.mock{background:#b91c1c;color:#fff;text-align:center;font-weight:800;letter-spacing:.12em;padding:.55rem;font-size:1rem}
.err{position:fixed;top:1rem;left:50%;transform:translateX(-50%);max-width:44rem;background:#3a1620;border:1px solid var(--bad);color:#ffd9e0;padding:.75rem 1.2rem;border-radius:12px;z-index:50;display:none;box-shadow:0 1rem 3rem rgba(0,0,0,.5)}
.err.show{display:block}

header.top{display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:.85rem}
.brand svg{width:2.4rem;height:2.4rem}
.brand h1{margin:0;font-size:1.55rem;letter-spacing:-.02em;font-weight:650;line-height:1.1}
.brand small{display:block;color:var(--muted);font-size:.82rem;margin-top:.2rem}
.tools{display:flex;align-items:center;gap:.5rem;flex-wrap:wrap}
.chip{display:inline-flex;align-items:center;gap:.45rem;padding:.35rem .75rem;border-radius:999px;background:var(--card);border:1px solid var(--line);font-size:.8rem;color:var(--muted)}
.dot{width:.55rem;height:.55rem;border-radius:50%;background:var(--dim)}
.dot.ok{background:var(--ok);box-shadow:0 0 0 .2rem rgba(52,211,153,.16)}
.dot.bad{background:var(--bad);box-shadow:0 0 0 .2rem rgba(251,113,133,.2)}
a.link{color:var(--text);text-decoration:none;padding:.4rem .85rem;border-radius:999px;border:1px solid var(--line2);font-size:.82rem}
a.link:hover{background:var(--card2)}

.flow{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap}
.flow .sp{flex:1}
.step{display:inline-flex;align-items:center;gap:.6rem;padding:.5rem 1.05rem .5rem .5rem;border-radius:999px;background:var(--card);border:1px solid var(--line);cursor:pointer;font-size:.92rem;transition:background .15s,border-color .15s}
.step .n{width:1.65rem;height:1.65rem;border-radius:50%;display:grid;place-items:center;background:var(--card2);font-size:.8rem;color:var(--muted);font-weight:700}
.step:hover{border-color:var(--line2);background:var(--card2)}
.step.done .n{background:var(--ok);color:#052018}
.step:disabled,.btn:disabled{opacity:.45;cursor:not-allowed}
.ghost{background:transparent;border:1px solid var(--line);border-radius:999px;padding:.5rem 1rem;cursor:pointer;color:var(--muted);font-size:.85rem}
.ghost:hover{color:var(--text);border-color:var(--line2)}

.panel{background:linear-gradient(180deg,var(--card),var(--bg2));border:1px solid var(--line);border-radius:var(--r);padding:1rem 1.2rem}
.controls{display:flex;flex-direction:column;gap:.9rem}
.row{display:flex;align-items:center;gap:1rem;flex-wrap:wrap}
.lbl{flex:0 0 5.2rem;font-size:.8rem;color:var(--muted);font-weight:600}
.film{display:flex;gap:.7rem;overflow-x:auto;padding:.3rem .25rem;flex:1}
.thumb{position:relative;flex:0 0 auto;width:7.4rem;border-radius:12px;overflow:hidden;border:2px solid transparent;background:var(--card2);padding:0;cursor:pointer;text-align:left}
.thumb img{display:block;width:100%;height:4rem;object-fit:cover;background:#000}
.thumb .cap{display:block;padding:.3rem .55rem;font-size:.74rem;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.thumb.sel{border-color:var(--accent);box-shadow:0 0 0 .25rem rgba(122,162,255,.2)}
.thumb:hover{border-color:var(--line2)}
.thumb.sel:hover{border-color:var(--accent)}
.tag{position:absolute;top:.35rem;left:.35rem;font-size:.64rem;font-weight:800;letter-spacing:.08em;padding:.12rem .45rem;border-radius:6px;background:rgba(0,0,0,.7)}
.tag.EASY{color:var(--fast)} .tag.HARD{color:var(--heavy)} .tag.UPLOAD{color:var(--accent)}
.thumb.up{display:grid;place-items:center;width:6.5rem;min-height:5.6rem;border:2px dashed var(--line2);background:transparent;color:var(--muted);font-size:.85rem;text-align:center;cursor:pointer}
.thumb.up:hover{color:var(--text);border-color:var(--accent)}
.seg{display:inline-flex;background:var(--bg);border:1px solid var(--line);border-radius:999px;padding:.25rem;gap:.15rem;flex-wrap:wrap}
.seg button{border:0;background:transparent;color:var(--muted);padding:.5rem 1.05rem;border-radius:999px;cursor:pointer;font-size:.92rem}
.seg button:hover{color:var(--text)}
.seg button.on{background:var(--card2);color:var(--text);box-shadow:inset 0 0 0 1px var(--line2)}
.seg button.hero.on{background:linear-gradient(135deg,#3b6cf0,#6a8dff);color:#fff;box-shadow:0 .4rem 1.2rem rgba(79,124,255,.35)}
select.more{background:var(--bg);border:1px solid var(--line);border-radius:999px;padding:.55rem 1rem;color:var(--muted);cursor:pointer;font-size:.88rem}
select.more.on{color:var(--text);border-color:var(--accent)}
.grow{flex:1}
.btn{padding:.7rem 1.5rem;border-radius:12px;border:1px solid var(--line2);background:var(--card2);cursor:pointer;font-weight:650}
.btn:hover{border-color:var(--accent)}
.btn.primary{background:linear-gradient(135deg,#3b6cf0,#6a8dff);border:0;color:#fff;box-shadow:0 .5rem 1.4rem rgba(79,124,255,.35)}
.btn.primary:hover{filter:brightness(1.08)}

.stage{display:grid;grid-template-columns:minmax(15rem,21rem) 1fr;gap:1rem;align-items:start}
@media (max-width:1000px){.stage{grid-template-columns:1fr}}
.imgcard{padding:0;overflow:hidden}
.pic{background:#04060a;display:grid;place-items:center;aspect-ratio:16/10}
.pic img{max-width:100%;max-height:100%;display:block}
.meta{padding:.95rem 1.2rem 1.1rem}
.meta .k{font-size:.78rem;color:var(--muted)}
.meta .v{font-size:1.3rem;font-weight:650;letter-spacing:-.01em}
.sci{font-style:italic;color:var(--muted);font-size:.9rem}

.ladder{display:grid;grid-template-columns:1fr auto 1fr auto 1fr;align-items:stretch;gap:.5rem}
.arrow{align-self:center;color:var(--dim);font-size:1.5rem}
.node{--c:var(--accent);position:relative;padding:1.05rem 1.15rem;border-radius:16px;border:1px solid var(--line);background:var(--bg2);transition:opacity .35s,border-color .35s,box-shadow .35s,transform .35s,background .35s}
.node[data-tier=fast]{--c:var(--fast)} .node[data-tier=balanced]{--c:var(--bal)} .node[data-tier=heavy]{--c:var(--heavy)}
.node .tn{display:flex;align-items:center;gap:.5rem;font-weight:650;font-size:1.15rem}
.node .tn i{width:.7rem;height:.7rem;border-radius:50%;background:var(--c)}
.node .mod{font-family:var(--mono);font-size:.78rem;color:var(--muted);margin:.35rem 0 .75rem}
.node dl{margin:0;display:grid;grid-template-columns:auto 1fr;gap:.2rem .8rem;font-size:.82rem}
.node dt{color:var(--dim)} .node dd{margin:0;text-align:right;font-variant-numeric:tabular-nums}
.node.dim{opacity:.34}
.node.on{border-color:var(--c);background:linear-gradient(180deg,rgba(255,255,255,.06),var(--bg2));box-shadow:0 0 0 1px var(--c),0 1rem 3rem -.5rem var(--c);transform:translateY(-.2rem)}
.node .chosen{position:absolute;top:-.72rem;right:1rem;background:var(--c);color:#06101c;font-size:.68rem;font-weight:800;letter-spacing:.12em;padding:.2rem .65rem;border-radius:999px;opacity:0;transform:translateY(.3rem);transition:.3s}
.node.on .chosen{opacity:1;transform:none}
.node.scan{animation:scan 1.1s ease-in-out infinite}
.node:nth-child(3).scan{animation-delay:.18s} .node:nth-child(5).scan{animation-delay:.36s}
@keyframes scan{0%,100%{border-color:var(--line);box-shadow:none}50%{border-color:var(--c);box-shadow:0 0 1.4rem -.2rem var(--c)}}
@media (prefers-reduced-motion:reduce){.node,.node.scan{animation:none;transition:none}}
.note{font-size:.76rem;color:var(--dim);margin-top:.7rem}
.why{margin-top:.95rem;padding:.8rem 1.1rem;border-radius:12px;background:var(--bg2);border:1px solid var(--line);color:var(--muted);min-height:2.9rem}
.why b{color:var(--text);font-weight:650}

.res{display:grid;grid-template-columns:1.15fr 1fr;gap:1rem;margin-top:1rem}
@media (max-width:1200px){.res{grid-template-columns:1fr}}
.card{background:var(--bg2);border:1px solid var(--line);border-radius:16px;padding:1rem 1.2rem}
.card .h{font-size:.8rem;color:var(--muted);font-weight:600;margin-bottom:.55rem}
.big{font-size:2rem;font-weight:650;letter-spacing:-.02em;line-height:1.15;overflow-wrap:anywhere}
.verdict{display:inline-flex;align-items:center;gap:.4rem;margin-top:.8rem;padding:.4rem .95rem;border-radius:999px;font-weight:800;font-size:.9rem;letter-spacing:.04em}
.verdict.ok{background:rgba(52,211,153,.15);color:var(--ok)}
.verdict.bad{background:rgba(251,113,133,.16);color:var(--bad)}
.verdict.na{background:var(--card2);color:var(--muted)}
.truth{margin-top:.6rem;font-size:.88rem;color:var(--muted)}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:.9rem}
.stat .v{font-size:1.65rem;font-weight:650;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.stat .s{font-size:.76rem;color:var(--muted)}
.bar{height:.5rem;border-radius:999px;background:var(--card2);overflow:hidden;margin-top:.9rem}
.bar i{display:block;height:100%;border-radius:999px;background:var(--c,var(--accent));transition:width .5s}
.placeholder{color:var(--dim)}

.cmp{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem}
@media (max-width:1200px){.cmp{grid-template-columns:1fr}}
.cc{--c:var(--dim);background:var(--bg2);border:1px solid var(--line);border-top:3px solid var(--c);border-radius:16px;padding:1rem 1.2rem}
.cc[data-tier=fast]{--c:var(--fast)} .cc[data-tier=balanced]{--c:var(--bal)} .cc[data-tier=heavy]{--c:var(--heavy)}
.cc .top{display:flex;justify-content:space-between;align-items:center;margin-bottom:.8rem}
.cc .nm{font-weight:650;font-size:1.05rem}
.badge{font-size:.72rem;font-weight:800;letter-spacing:.1em;padding:.22rem .7rem;border-radius:999px;background:var(--c);color:#06101c}
.cc .big{font-size:1.45rem}
.cc .kv{display:flex;justify-content:space-between;margin-top:.7rem;font-size:.85rem;color:var(--muted)}
.cc .kv b{color:var(--text);font-variant-numeric:tabular-nums}
.take{margin-top:1rem;padding:.9rem 1.2rem;border-radius:14px;background:rgba(122,162,255,.09);border:1px solid rgba(122,162,255,.3);font-size:1.02rem}

.ledger{position:fixed;left:0;right:0;bottom:0;z-index:20;background:rgba(8,12,20,.94);backdrop-filter:blur(10px);border-top:1px solid var(--line2)}
.ledger .in{max-width:110rem;margin:0 auto;padding:.7rem 1.6rem}
.ledger .sum{display:flex;align-items:center;gap:1rem;min-height:2.2rem}
.ledger .sum .t{flex:1;color:var(--muted);font-size:.92rem}
.ledger .sum .t b{color:var(--text)}
.ledger .body{display:none;max-height:46vh;overflow:auto;margin-top:.7rem}
.ledger.open .body{display:block}
table{width:100%;border-collapse:collapse;font-size:.88rem}
th{text-align:left;color:var(--muted);font-weight:600;font-size:.76rem;padding:.4rem .6rem;border-bottom:1px solid var(--line)}
td{padding:.5rem .6rem;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
tr.hero td{background:rgba(122,162,255,.08)}
.mix{display:flex;height:.55rem;border-radius:999px;overflow:hidden;width:7rem;background:var(--card2)}
.mix i{display:block;height:100%}
.foot{color:var(--dim);font-size:.76rem;margin-top:.6rem}
.recent{display:flex;gap:.4rem;flex-wrap:wrap;margin-top:.7rem}
.pill{font-size:.74rem;padding:.2rem .6rem;border-radius:999px;background:var(--card2);color:var(--muted)}
.pill.ok{color:var(--ok)} .pill.bad{color:var(--bad)}
.hint{position:fixed;right:1.2rem;bottom:.2rem;font-size:.68rem;color:var(--dim);z-index:30}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
</style>
</head>
<body>
<div id="mockbar"></div>
<div class="err" id="err"></div>
<div class="app">
  <header class="top">
    <div class="brand">
      <svg viewBox="0 0 40 40" aria-hidden="true"><rect x="4" y="25" width="14" height="9" rx="3" fill="#34d399"/><rect x="4" y="15" width="24" height="9" rx="3" fill="#fbbf24"/><rect x="4" y="5" width="32" height="9" rx="3" fill="#fb7185"/></svg>
      <div><h1>InferPilot</h1><small>Sends each image to the cheapest model likely to get it right</small></div>
    </div>
    <div class="tools">
      <span class="chip"><span class="dot" id="h_gateway"></span>Gateway</span>
      <span class="chip"><span class="dot" id="h_fast"></span>Fast</span>
      <span class="chip"><span class="dot" id="h_balanced"></span>Balanced</span>
      <span class="chip"><span class="dot" id="h_heavy"></span>Heavy</span>
      <a class="link" id="l_graf" target="_blank" rel="noopener">Grafana</a>
      <a class="link" id="l_prom" target="_blank" rel="noopener">Prometheus</a>
      <a class="link" id="l_swag" target="_blank" rel="noopener">API docs</a>
    </div>
  </header>

  <div class="flow">
    <button class="step" data-s="1"><span class="n">1</span>Easy image</button>
    <button class="step" data-s="2"><span class="n">2</span>Hard image</button>
    <button class="step" data-s="3"><span class="n">3</span>Hard image, cheap model</button>
    <button class="step" data-s="4"><span class="n">4</span>Compare policies</button>
    <span class="sp"></span>
    <button class="ghost" id="warm">Warm up models</button>
    <button class="ghost" id="reset">Reset session</button>
  </div>

  <section class="panel controls">
    <div class="row">
      <div class="lbl">Image</div>
      <div class="film" id="film"></div>
    </div>
    <div class="row">
      <div class="lbl">Policy</div>
      <div class="seg" id="seg"></div>
      <select class="more" id="more"></select>
      <span class="grow"></span>
      <button class="btn" id="cmpbtn">Compare 3 policies</button>
      <button class="btn primary" id="send">Send image</button>
    </div>
  </section>

  <section class="stage">
    <div class="panel imgcard">
      <div class="pic"><img id="pic" alt="Selected camera-trap image"></div>
      <div class="meta">
        <div class="k">Ground truth</div>
        <div class="v" id="truthName">-</div>
        <div class="sci" id="truthSci"></div>
      </div>
    </div>
    <div class="panel" id="result"></div>
  </section>
</div>

<div class="ledger" id="ledger">
  <div class="in">
    <div class="sum"><div class="t" id="sumtxt"></div><button class="ghost" id="tog">Session details</button></div>
    <div class="body" id="lbody"></div>
  </div>
</div>
<div class="hint">Enter: send &middot; C: compare &middot; 1-4: steps</div>

<script>
const CFG = __CFG__;
const $ = id => document.getElementById(id);
const TIERS = {
  fast:{name:'Fast', model:'MobileNetV3-Small', params:'1.7 M', cost:0.0367, acc:'49.8%'},
  balanced:{name:'Balanced', model:'ResNet-18', params:'11.3 M', cost:0.1515, acc:'58.1%'},
  heavy:{name:'Heavy', model:'ConvNeXt-Base', params:'87.8 M', cost:1.0, acc:'75.6%'}
};
const TCOL = {fast:'var(--fast)', balanced:'var(--bal)', heavy:'var(--heavy)'};
const STRATS = {
  always_fast:{label:'Always Fast', kind:'fixed', tier:'fast'},
  always_heavy:{label:'Always Heavy', kind:'fixed', tier:'heavy'},
  correctness_gate_router:{label:'V2b gate (ours)', kind:'router'},
  correctness_gate_v3_router:{label:'V3 gate', kind:'router'},
  correctness_gate_v3a_router:{label:'V3a gate', kind:'router'},
  single_shot_router:{label:'Single-shot router', kind:'router'},
  round_robin:{label:'Round robin', kind:'rr'},
  rule_based:{label:'Rule-based cascade', kind:'cascade'},
  hybrid_gate:{label:'Hybrid gate', kind:'cascade'},
  hybrid_dumb:{label:'Hybrid, always escalate', kind:'cascade'},
  ml_router:{label:'ML router (slow under load)', kind:'cascade'}
};
const PRIMARY = ['always_fast','always_heavy','correctness_gate_router'];
const GATE = 'correctness_gate_router';
const COMMON = {
  'loxodonta africana':'African elephant','giraffa camelopardalis':'Giraffe','camelus dromedarius':'Dromedary camel',
  'equus quagga':'Plains zebra','panthera onca':'Jaguar','puma concolor':'Puma','syncerus caffer':'African buffalo',
  'leopardus pardalis':'Ocelot','myrmecophaga tridactyla':'Giant anteater','helarctos malayanus':'Sun bear',
  'tamandua mexicana':'Northern tamandua','prionodon linsang':'Banded linsang'
};
const norm = s => String(s||'').replace(/\s+/g,' ').trim().toLowerCase();
const cap = s => s.charAt(0).toUpperCase()+s.slice(1);
function nice(n){ const k=norm(n); if(!k) return ''; if(k==='empty') return 'Empty frame (no animal)'; return COMMON[k]||cap(k); }
function sci(n){ const k=norm(n); return COMMON[k]?k:''; }
const sleep = ms => new Promise(r=>setTimeout(r,ms));
const esc = s => String(s).replace(/[&<>"]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

const S = {images:CFG.images, sel:CFG.images.length?0:null, upload:null, upUrl:null, strat:GATE, busy:false, log:[], done:new Set(), view:null, scanning:false};

function showErr(m){ const e=$('err'); e.textContent=m; e.classList.add('show'); clearTimeout(showErr.t); showErr.t=setTimeout(()=>e.classList.remove('show'),9000); }

/* ---------- controls ---------- */
function renderFilm(){
  let h = S.images.map(im => `<button class="thumb ${S.sel===im.i?'sel':''}" data-i="${im.i}" title="${esc(im.file)}"><img src="/img/${im.i}" alt=""><span class="tag ${im.category}">${im.category}</span><span class="cap">${esc(nice(im.label))}</span></button>`).join('');
  if(S.upload) h += `<button class="thumb ${S.sel==='upload'?'sel':''}" data-i="upload"><img src="${S.upUrl}" alt=""><span class="tag UPLOAD">YOURS</span><span class="cap">${esc(S.upload.name)}</span></button>`;
  h += `<label class="thumb up">+ Upload<br>your image<input type="file" id="file" accept="image/*" hidden></label>`;
  $('film').innerHTML = h;
  $('file').addEventListener('change', e => { const f=e.target.files[0]; if(!f) return; S.upload=f; if(S.upUrl) URL.revokeObjectURL(S.upUrl); S.upUrl=URL.createObjectURL(f); S.sel='upload'; renderAll(); });
}
function renderStrat(){
  $('seg').innerHTML = PRIMARY.map(k => `<button data-s="${k}" class="${S.strat===k?'on':''} ${k===GATE?'hero':''}">${STRATS[k].label}</button>`).join('');
  const rest = Object.keys(STRATS).filter(k => !PRIMARY.includes(k));
  const inMore = rest.includes(S.strat);
  $('more').className = 'more' + (inMore?' on':'');
  $('more').innerHTML = `<option value="">Other policies...</option>` + rest.map(k => `<option value="${k}" ${S.strat===k?'selected':''}>${STRATS[k].label}</option>`).join('');
}
function curImage(){ return S.sel==='upload' ? {file:S.upload.name, label:null, category:'UPLOAD', src:S.upUrl} : (S.images[S.sel] ? Object.assign({src:'/img/'+S.sel}, S.images[S.sel]) : null); }
function renderImage(){
  const im = curImage();
  if(!im){ $('pic').removeAttribute('src'); $('truthName').textContent='No demo images found'; $('truthSci').textContent=''; return; }
  $('pic').src = im.src;
  $('truthName').textContent = im.label ? nice(im.label) : 'Not labelled';
  $('truthSci').textContent = im.label ? sci(im.label) : (im.category==='UPLOAD' ? 'Shown after sending if the file is in the held-out set' : '');
}

/* ---------- gateway ---------- */
async function callGateway(strategy){
  const q = new URLSearchParams({strategy});
  const init = {method:'POST'};
  if(S.sel==='upload'){ q.set('name', S.upload.name); init.body = S.upload; } else q.set('demo', S.sel);
  let res, j;
  try { res = await fetch('/api/send?'+q, init); j = await res.json(); }
  catch(e){ throw new Error('The demo app itself is not responding. Is the PowerShell window still running?'); }
  if(!res.ok || j.error) throw new Error(j.error || ('HTTP '+res.status));
  return toResult(j, strategy);
}
function toResult(j, strategy){
  const g=j.gateway||{}; const tier=String(g.tier||g.routed_tier||'').toLowerCase();
  const tc=(TIERS[tier]||TIERS.heavy).cost; const pre=g.fast_confidence_used_for_routing!=null;
  const cost = pre ? (tier==='fast' ? TIERS.fast.cost : TIERS.fast.cost+tc) : tc;
  const truth=j.truth||null; const pred=g.predicted_class||'';
  return {strategy, tier, pred, conf:g.confidence, ms:g.gateway_latency_ms, modelMs:g.latency_ms, fb:g.fallback_from, deg:g.degraded_routing, pre, cost,
          truth, correct: truth ? norm(pred)===norm(truth) : null, image:j.image};
}
function lock(b){ S.busy=b; document.querySelectorAll('.step,#send,#cmpbtn,#warm').forEach(x=>x.disabled=b); }

async function runSingle(strategy){
  if(S.busy || !curImage()) return;
  lock(true); S.scanning=true; S.view={mode:'single', r:null}; renderResult();
  try{
    const [r] = await Promise.all([callGateway(strategy), sleep(450)]);
    S.log.push(r); S.view={mode:'single', r};
    if(r.truth && S.sel==='upload'){ $('truthName').textContent=nice(r.truth); $('truthSci').textContent=sci(r.truth); }
    return r;
  }catch(e){ S.view=null; showErr(e.message); }
  finally{ S.scanning=false; lock(false); renderAll(); $('result').scrollIntoView({behavior:'smooth',block:'end'}); }
}
async function runCompare(){
  if(S.busy || !curImage()) return;
  lock(true);
  const order=['always_fast','always_heavy',GATE];
  S.view={mode:'compare', order, rs:[null,null,null]}; renderResult();
  try{
    for(let i=0;i<3;i++){
      const r = await callGateway(order[i]);
      S.log.push(r); S.view.rs[i]=r; renderResult(); renderLedger();
      await sleep(200);
    }
    return true;
  }catch(e){ showErr(e.message); }
  finally{ lock(false); renderAll(); }
}

/* ---------- result rendering ---------- */
function ladderHTML(chosen, scanning){
  let h='<div class="ladder">';
  ['fast','balanced','heavy'].forEach((k,i)=>{
    const t=TIERS[k]; const cls = scanning?'scan':(chosen?(chosen===k?'on':'dim'):'');
    h+=`<div class="node ${cls}" data-tier="${k}"><span class="chosen">CHOSEN</span><div class="tn"><i></i>${t.name}</div><div class="mod">${t.model}</div><dl><dt>Size</dt><dd>${t.params} params</dd><dt>Relative cost</dt><dd>${t.cost.toFixed(2)}</dd><dt>Accuracy</dt><dd>${t.acc}</dd></dl></div>`;
    if(i<2) h+='<div class="arrow">&rsaquo;</div>';
  });
  return h+'</div><div class="note">Accuracy is out-of-distribution test accuracy on unseen camera sites. Cost is normalised so Heavy = 1.00.</div>';
}
function whyText(r){
  if(!r) return 'Pick an image and a policy, then press <b>Send image</b>.';
  const s=STRATS[r.strategy]||{label:r.strategy,kind:''}; const T=TIERS[r.tier]?TIERS[r.tier].name:r.tier; let t='';
  if(s.kind==='fixed') t=`<b>${s.label}</b> is a fixed policy. Every image goes to ${T}, with no routing.`;
  else if(s.kind==='rr') t=`<b>Round robin</b> rotates through the tiers and ignores the image.`;
  else if(s.kind==='cascade') t=`<b>${s.label}</b> runs Fast first and bills it. ${r.tier==='fast'?"Fast's answer was kept.":'It then escalated to '+T+'.'}`;
  else t = r.tier==='fast' ? `<b>${s.label}</b> judged the cheapest model sufficient.` : r.tier==='balanced' ? `<b>${s.label}</b> chose the mid-size model.` : `<b>${s.label}</b> escalated to the largest model.`;
  if(r.fb) t+=` Fell back from ${esc(r.fb)} because that tier was unavailable.`;
  if(r.deg) t+=` Routing degraded from ${esc(r.deg)} to the gate because Fast was down.`;
  return t;
}
function costSub(r){
  const s=1-r.cost; if(Math.abs(s)<0.005) return 'same as Heavy';
  return s>0 ? Math.round(s*100)+'% cheaper than Heavy' : Math.round(-s*100)+'% more than Heavy'+(r.pre?' (Fast pre-call billed)':'');
}
function fmtMs(n){ n=+n; return Number.isFinite(n)?Math.round(n)+' ms':'-'; }
function verdictHTML(r){
  if(r.correct===true) return '<span class="verdict ok">&#10003; CORRECT</span>';
  if(r.correct===false) return '<span class="verdict bad">&#10007; WRONG</span>';
  return '<span class="verdict na">Not labelled</span>';
}
function renderResult(){
  const v=S.view; const box=$('result');
  if(v && v.mode==='compare'){ box.innerHTML = compareHTML(v); return; }
  const r = v?v.r:null;
  let h = ladderHTML(r?r.tier:null, S.scanning);
  h += `<div class="why" id="why">${S.scanning?'Routing...':whyText(r)}</div>`;
  if(r){
    h += `<div class="res"><div class="card"><div class="h">Prediction</div><div class="big">${esc(nice(r.pred))}</div><div class="sci">${esc(sci(r.pred))}</div>${verdictHTML(r)}${r.truth&&r.correct===false?`<div class="truth">Actually: <b style="color:var(--text)">${esc(nice(r.truth))}</b></div>`:''}</div>
      <div class="card" style="--c:${TCOL[r.tier]||'var(--accent)'}"><div class="h">What it cost</div><div class="stats">
        <div class="stat"><div class="v">${r.cost.toFixed(2)}</div><div class="s">${costSub(r)}</div></div>
        <div class="stat"><div class="v">${fmtMs(r.ms)}</div><div class="s">model ${fmtMs(r.modelMs)}</div></div>
        <div class="stat"><div class="v">${r.conf!=null?Math.round(r.conf*100)+'%':'-'}</div><div class="s">confidence</div></div></div>
        <div class="bar"><i style="width:${Math.min(r.cost,1)*100}%"></i></div></div></div>`;
  } else {
    h += `<div class="res"><div class="card"><div class="h">Prediction</div><div class="big placeholder">-</div></div><div class="card"><div class="h">What it cost</div><div class="big placeholder">-</div></div></div>`;
  }
  box.innerHTML = h;
}
function compareHTML(v){
  let h='<div class="cmp">';
  v.order.forEach((k,i)=>{
    const r=v.rs[i];
    if(!r){ h+=`<div class="cc"><div class="top"><span class="nm">${STRATS[k].label}</span></div><div class="placeholder">${i===v.rs.findIndex(x=>!x)?'Routing...':'Waiting'}</div></div>`; return; }
    h+=`<div class="cc" data-tier="${r.tier}"><div class="top"><span class="nm">${STRATS[k].label}</span><span class="badge">${(TIERS[r.tier]||{name:r.tier}).name.toUpperCase()}</span></div>
      <div class="big">${esc(nice(r.pred))}</div><div class="sci">${esc(sci(r.pred))}</div>${verdictHTML(r)}
      <div class="kv"><span>Relative cost</span><b>${r.cost.toFixed(2)}</b></div><div class="bar" style="margin-top:.4rem"><i style="width:${Math.min(r.cost,1)*100}%;background:${TCOL[r.tier]}"></i></div>
      <div class="kv"><span>Response time</span><b>${fmtMs(r.ms)}</b></div></div>`;
  });
  h+='</div>';
  const [f,hv,g]=v.rs;
  if(f&&hv&&g){
    const pct=Math.round(g.cost/hv.cost*100); let t='';
    if(g.correct===true && f.correct===false) t=`Fast alone gets this wrong. The gate chose <b>${TIERS[g.tier].name}</b> and got it right, at <b>${pct}%</b> of Heavy's cost.`;
    else if(g.correct===true && f.correct===true) t=`Every policy gets this one right, so the gate paid only <b>${pct}%</b> of Heavy's cost.`;
    else if(g.correct===false) t=`The gate is not perfect. Here it chose ${TIERS[g.tier].name} and was wrong.`;
    else t=`The gate chose <b>${TIERS[g.tier].name}</b> at <b>${pct}%</b> of Heavy's cost.`;
    h+=`<div class="take">${t}</div>`;
  }
  return h;
}

/* ---------- session ledger ---------- */
function agg(){
  const m={};
  for(const r of S.log){
    const a=m[r.strategy]||(m[r.strategy]={n:0,fast:0,balanced:0,heavy:0,cost:0,ok:0,known:0});
    a.n++; a[r.tier]=(a[r.tier]||0)+1; a.cost+=r.cost;
    if(r.correct!==null){ a.known++; if(r.correct) a.ok++; }
  }
  return m;
}
function renderLedger(){
  const m=agg(); const g=m[GATE];
  $('sumtxt').innerHTML = S.log.length===0 ? 'Session: no requests yet.' :
    `Session: <b>${S.log.length}</b> requests` + (g?` &middot; V2b gate sent <b>${Math.round(g.heavy/g.n*100)}%</b> to Heavy at <b>${Math.round((1-g.cost/g.n)*100)}%</b> lower cost than always-Heavy`:'') + ` <span style="color:var(--dim)">(hand-picked images)</span>`;
  $('tog').textContent = $('ledger').classList.contains('open') ? 'Hide details' : 'Session details';
  let h='<table><thead><tr><th>Policy</th><th>Requests</th><th>Tier mix</th><th>Heavy share</th><th>Avg cost</th><th>vs always-Heavy</th><th>Correct</th></tr></thead><tbody>';
  Object.keys(m).forEach(k=>{
    const a=m[k]; const sv=Math.round((1-a.cost/a.n)*100);
    h+=`<tr class="${k===GATE?'hero':''}"><td>${STRATS[k]?STRATS[k].label:k}</td><td>${a.n}</td><td><div class="mix"><i style="width:${a.fast/a.n*100}%;background:var(--fast)"></i><i style="width:${a.balanced/a.n*100}%;background:var(--bal)"></i><i style="width:${a.heavy/a.n*100}%;background:var(--heavy)"></i></div></td><td>${Math.round(a.heavy/a.n*100)}%</td><td>${(a.cost/a.n).toFixed(2)}</td><td>${sv>0?sv+'% cheaper':(sv===0?'same':(-sv)+'% more')}</td><td>${a.known?a.ok+' / '+a.known:'-'}</td></tr>`;
  });
  h+='</tbody></table>';
  h+='<div class="recent">'+S.log.slice(-10).reverse().map(r=>`<span class="pill ${r.correct===true?'ok':(r.correct===false?'bad':'')}">${esc(r.image)} &middot; ${STRATS[r.strategy]?STRATS[r.strategy].label:r.strategy} &middot; ${TIERS[r.tier]?TIERS[r.tier].name:r.tier}</span>`).join('')+'</div>';
  h+='<div class="foot">These images are hand-picked to show the contrast, so the counts here are not a representative sample. Measured accuracy and cost over the full 3,556-image holdout are in the report.</div>';
  $('lbody').innerHTML = S.log.length?h:'<div class="foot">Nothing sent yet.</div>';
}

/* ---------- scenes, warm-up, health ---------- */
function pick(cat, pref){ const l=S.images.filter(i=>i.category===cat); return (l.find(i=>i.v2b_tier===pref)||l[0]||{}).i; }
function markDone(n){ S.done.add(n); document.querySelectorAll('.step').forEach(b=>b.classList.toggle('done',S.done.has(b.dataset.s))); }
async function scene(n){
  if(S.busy) return; if(!S.images.length){ showErr('No demo images loaded. Run demo\\verify_images.py first.'); return; }
  if(n===1){ S.sel=pick('EASY','fast'); S.strat=GATE; renderAll(); if(await runSingle(GATE)) markDone('1'); }
  else if(n===2){ S.sel=pick('HARD'); S.strat=GATE; renderAll(); if(await runSingle(GATE)) markDone('2'); }
  else if(n===3){ const c=curImage(); if(!c||c.category!=='HARD') S.sel=pick('HARD'); S.strat='always_fast'; renderAll(); if(await runSingle('always_fast')) markDone('3'); }
  else if(n===4){ if(await runCompare()) markDone('4'); }
}
async function warmup(){
  if(S.busy || !S.images.length) return;
  const prev=S.sel; S.sel=0; lock(true); const b=$('warm'); const seq=['always_fast','round_robin','round_robin','round_robin','always_heavy'];
  try{ for(let i=0;i<seq.length;i++){ b.textContent=`Warming up ${i+1}/${seq.length}`; await callGateway(seq[i]); } b.textContent='Models warm'; }
  catch(e){ showErr(e.message); b.textContent='Warm up models'; }
  finally{ S.sel=prev; lock(false); setTimeout(()=>{b.textContent='Warm up models';},3000); renderAll(); }
}
async function pollHealth(){
  try{
    const h = await (await fetch('/api/health')).json();
    ['gateway','fast','balanced','heavy'].forEach(k=>{ $('h_'+k).className='dot '+(h[k]?'ok':'bad'); });
  }catch(e){ ['gateway','fast','balanced','heavy'].forEach(k=>$('h_'+k).className='dot bad'); }
}

/* ---------- wiring ---------- */
function renderAll(){ renderFilm(); renderStrat(); renderImage(); renderResult(); renderLedger(); }
document.addEventListener('click', e=>{
  const t=e.target.closest('.thumb[data-i]'); if(t && !S.busy){ const v=t.dataset.i; S.sel = v==='upload'?'upload':+v; S.view=null; renderAll(); return; }
  const s=e.target.closest('#seg button'); if(s){ S.strat=s.dataset.s; renderStrat(); return; }
  const st=e.target.closest('.step'); if(st){ scene(+st.dataset.s); return; }
});
$('more').addEventListener('change', e=>{ if(e.target.value){ S.strat=e.target.value; renderStrat(); } });
$('send').addEventListener('click', ()=>runSingle(S.strat));
$('cmpbtn').addEventListener('click', runCompare);
$('warm').addEventListener('click', warmup);
$('reset').addEventListener('click', ()=>{ if(S.busy) return; S.log=[]; S.done.clear(); S.view=null; document.querySelectorAll('.step').forEach(b=>b.classList.remove('done')); renderAll(); });
$('tog').addEventListener('click', ()=>{ $('ledger').classList.toggle('open'); renderLedger(); });
document.addEventListener('keydown', e=>{
  if(['SELECT','INPUT','TEXTAREA'].includes(document.activeElement.tagName) || e.ctrlKey||e.metaKey||e.altKey) return;
  if(e.key==='Enter'){ e.preventDefault(); runSingle(S.strat); }
  else if(e.key==='c'||e.key==='C') runCompare();
  else if('1234'.includes(e.key) && e.key) scene(+e.key);
});
$('l_graf').href=CFG.urls.grafana; $('l_prom').href=CFG.urls.prom; $('l_swag').href=CFG.urls.swagger;
if(CFG.mock) $('mockbar').innerHTML='<div class="mock">MOCK DATA - NOT REAL</div>';
if(CFG.warn) showErr(CFG.warn);
renderAll(); pollHealth(); setInterval(pollHealth, 4000);
</script>
</body>
</html>
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--port", type=int, default=5000)
    a = ap.parse_args()
    CTX["mock"] = a.mock
    CTX["images"], CTX["warn"] = load_images()
    CTX["held"] = load_held()
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    except OSError as e:
        print("Could not start on port %d (%s). Is the old demo still running? Close it or use --port 5001." % (a.port, e))
        sys.exit(1)
    url = "http://localhost:%d" % a.port
    print("InferPilot demo %s%s" % (url, "  [MOCK DATA]" if a.mock else ""))
    print("Gateway: %s   (Ctrl+C to stop)" % GATEWAY_URL)
    if CTX["warn"]:
        print("WARNING: " + CTX["warn"])
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
