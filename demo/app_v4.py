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
<meta name="color-scheme" content="light">
<title>InferPilot - live routing demo</title>
<style>
:root{
  --bg:#f1eee6; --paper:#faf8f3; --sunk:#e8e4d9; --white:#fffefa;
  --ink:#1c1b18; --text:#1c1b18; --muted:#58544a; --dim:#6b665a;
  --line:rgba(28,27,24,.14); --line2:rgba(28,27,24,.42);
  --fast:#3a86a6; --bal:#b3851a; --heavy:#8f3d20;
  --ok:#1d6b46; --bad:#b0201f; --accent:#1c1b18;
  --r:8px; --r-s:5px;
  --font:"Segoe UI Variable Text","Segoe UI Variable","Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif;
  --serif:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,"Times New Roman",serif;
  --mono:"Cascadia Mono","Cascadia Code",Consolas,ui-monospace,monospace;
  --ease:cubic-bezier(.2,.7,.2,1);
}
*{box-sizing:border-box}
html{font-size:clamp(14px,min(.7vw + 5px,1.55vh + 1.2px),23px)}
body{margin:0;min-height:100vh;display:flex;flex-direction:column;background:var(--bg);color:var(--ink);font-family:var(--font);line-height:1.4;-webkit-font-smoothing:antialiased}
body::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;opacity:.05;
  background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.8' numOctaves='2' stitchTiles='stitch'/><feColorMatrix values='0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  0 0 0 .7 0'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>")}
button,select,input{font:inherit;color:inherit}
.app{position:relative;z-index:1;width:100%;max-width:120rem;margin:0 auto;padding:.8rem 2rem .8rem;flex:1;display:flex;flex-direction:column;gap:.8rem}
.micro{font-size:max(12px,.8rem);letter-spacing:.12em;text-transform:uppercase;font-weight:650;color:var(--dim);line-height:1.2}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
:focus-visible{outline:2px solid var(--ink);outline-offset:3px}

/* mock banner + toast */
#mockbar{position:relative;z-index:2}
.mock{background:#8f1d1d;color:#fff;text-align:center;font-weight:700;letter-spacing:.2em;padding:.45rem;font-size:.9rem}
.err{position:fixed;bottom:4.2rem;right:1.5rem;z-index:50;max-width:34rem;background:var(--white);border:1px solid var(--line2);border-left:4px solid var(--bad);border-radius:var(--r-s);padding:.8rem 1.1rem .9rem;font-size:1rem;line-height:1.45;box-shadow:0 2px 10px rgba(28,27,24,.12);opacity:0;visibility:hidden;transform:translateY(.5rem);transition:opacity .2s var(--ease),transform .2s var(--ease),visibility 0s .2s;cursor:pointer}
.err::before{content:"Something needs attention";display:block;margin-bottom:.25rem;font-size:max(12px,.78rem);letter-spacing:.12em;text-transform:uppercase;font-weight:700;color:var(--bad)}
.err.show{opacity:1;visibility:visible;transform:none;transition-delay:0s}

/* header */
header.top{display:flex;align-items:center;justify-content:space-between;gap:1.5rem;flex-wrap:wrap;padding-bottom:.65rem;border-bottom:1px solid var(--line2)}
.brand{display:flex;align-items:center;gap:.95rem}
.mark{width:2.2rem;height:2.2rem;flex:none}
.mark .s{fill:var(--ink)} .mark .o{fill:none;stroke:var(--ink);stroke-width:1.6}
.brand h1{margin:0;font:600 1.65rem/1 var(--serif);letter-spacing:-.01em}
.brand p{margin:.3rem 0 0;color:var(--muted);font-size:.98rem}
.tools{display:flex;align-items:center;gap:1.5rem;flex-wrap:wrap}
.status{display:flex;border:1px solid var(--line);border-radius:var(--r);background:var(--paper)}
.st{display:flex;align-items:center;gap:.55rem;padding:.45rem .95rem;font-size:.9rem;color:var(--muted)}
.st+.st{border-left:1px solid var(--line)}
.dot{width:.7rem;height:.7rem;flex:none;border-radius:50%;border:2px solid var(--dim)}
.dot.ok{background:var(--ok);border-color:var(--ok)}
.dot.bad{background:var(--bad);border-color:var(--bad);border-radius:1px;transform:rotate(45deg) scale(.92)}
.links{display:flex;gap:1.2rem;font-size:.95rem}
.links a{color:var(--muted);text-decoration:none;border-bottom:1px solid var(--line2);padding-bottom:1px;transition:color .15s,border-color .15s}
.links a:hover{color:var(--ink);border-color:var(--ink)}

/* run of show */
.flow{display:flex;align-items:center;gap:1rem;flex-wrap:wrap}
.flow .sp{flex:1}
.steps{display:inline-flex;flex-wrap:wrap;border:1px solid var(--line2);border-radius:var(--r);background:var(--paper);overflow:hidden}
.step{display:inline-flex;align-items:baseline;gap:.7rem;padding:.6rem 1.2rem;border:0;background:transparent;cursor:pointer;font-size:1rem;transition:background .15s}
.step+.step{border-left:1px solid var(--line)}
.step .n{font-family:var(--mono);font-size:.85rem;color:var(--dim)}
.step:hover{background:var(--sunk)}
.step:active{background:#ddd8ca}
.step.done .n{color:var(--ok);font-weight:700}
.step.done .n::after{content:" \2713"}
.step:disabled,.btn:disabled,.quiet:disabled{opacity:.4;cursor:not-allowed}
.step:disabled:hover{background:transparent}
.quiet{background:none;border:0;border-bottom:1px solid var(--line2);padding:.15rem 0;color:var(--muted);cursor:pointer;font-size:.95rem;transition:color .15s,border-color .15s}
.quiet:hover:not(:disabled){color:var(--ink);border-color:var(--ink)}

/* controls */
.panel{background:var(--paper);border:1px solid var(--line);border-radius:var(--r)}
.controls{padding:.65rem 1.2rem .7rem;display:flex;flex-direction:column;gap:.5rem}
.row{display:flex;align-items:center;gap:1rem;flex-wrap:wrap}
.lbl{flex:0 0 4.4rem}
.film{display:flex;gap:.7rem;overflow-x:auto;padding:.25rem .3rem .35rem;flex:1;min-width:0;scrollbar-width:thin}
.thumb{flex:0 0 auto;width:8rem;padding:0;border:1px solid var(--line2);border-radius:var(--r-s);overflow:hidden;background:var(--paper);cursor:pointer;text-align:left;display:flex;flex-direction:column;transition:box-shadow .15s}
.thumb .ph{display:block;height:3rem;background:var(--sunk)}
.thumb img{display:block;width:100%;height:100%;object-fit:cover}
.thumb .cap{display:block;padding:.22rem .55rem .3rem;border-top:1px solid var(--line)}
.tag{display:block;font-size:max(11px,.7rem);letter-spacing:.14em;font-weight:700;color:var(--dim);line-height:1.25}
.tag.HARD{color:var(--ink)}
.thumb .nm{display:block;font-size:.9rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;line-height:1.3}
.thumb:hover{box-shadow:0 0 0 1px var(--ink)}
.thumb.sel{border-color:var(--ink);box-shadow:0 0 0 2px var(--ink)}
.thumb.sel .cap{background:var(--ink);color:var(--paper);border-top-color:var(--ink)}
.thumb.sel .tag{color:#d6d1c4}
label.thumb.up{width:7.6rem;min-height:5rem;display:grid;place-items:center;text-align:center;border-style:dashed;background:transparent;color:var(--muted);font-size:.92rem;line-height:1.3}
label.thumb.up:hover{color:var(--ink)}
label.thumb.up:focus-within{outline:2px solid var(--ink);outline-offset:3px}
.seg{display:inline-flex;flex-wrap:wrap;border:1px solid var(--line2);border-radius:var(--r);background:var(--paper);overflow:hidden}
.seg button{border:0;background:transparent;padding:.62rem 1.2rem;cursor:pointer;font-size:1rem;color:var(--muted);transition:background .15s,color .15s}
.seg button+button{border-left:1px solid var(--line)}
.seg button:hover{background:var(--sunk);color:var(--ink)}
.seg button.on{background:var(--ink);color:var(--paper);font-weight:650}
.seg button.on:hover{background:var(--ink)}
select.more{appearance:none;-webkit-appearance:none;border:1px solid var(--line2);border-radius:var(--r);background:var(--paper) url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='12' height='8' viewBox='0 0 12 8'><path d='M1 1.5 6 6.5 11 1.5' fill='none' stroke='%231c1b18' stroke-width='1.6'/></svg>") no-repeat right .9rem center;padding:.62rem 2.4rem .62rem 1rem;color:var(--muted);cursor:pointer;font-size:1rem}
select.more:hover{color:var(--ink)}
select.more.on{color:var(--paper);background-color:var(--ink);background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='12' height='8' viewBox='0 0 12 8'><path d='M1 1.5 6 6.5 11 1.5' fill='none' stroke='%23faf8f3' stroke-width='1.6'/></svg>");border-color:var(--ink);font-weight:650}
select.more option{color:var(--ink);background:var(--paper)}
.grow{flex:1}
.btn{padding:.7rem 1.35rem;border-radius:var(--r);border:1px solid var(--line2);background:var(--paper);cursor:pointer;font-weight:600;font-size:1rem;transition:background .15s,border-color .15s}
.btn:hover:not(:disabled){background:var(--sunk);border-color:var(--ink)}
.btn:active:not(:disabled){transform:translateY(1px)}
.btn.primary{background:var(--ink);border-color:var(--ink);color:var(--paper)}
.btn.primary:hover:not(:disabled){background:#38352f}
.btn kbd{font-family:var(--mono);font-size:.76rem;font-weight:500;border:1px solid currentColor;border-radius:4px;padding:0 .35rem;margin-left:.7rem;opacity:.7}

/* stage */
.stage{display:grid;grid-template-columns:minmax(17rem,23rem) 1fr;gap:1rem;align-items:start}
@media (max-width:1050px){.stage{grid-template-columns:1fr}}
.specimen{margin:0;overflow:hidden}
.pic{margin:.7rem .7rem 0;aspect-ratio:4/3;background:var(--sunk);border:1px solid var(--line2);display:grid;place-items:center;overflow:hidden}
.pic img{width:100%;height:100%;object-fit:contain;display:block}
.pic img:not([src]){visibility:hidden}
.specimen figcaption{padding:.8rem 1.1rem 1rem}
.capline{display:flex;justify-content:space-between;align-items:baseline;gap:.8rem;padding-bottom:.6rem;margin-bottom:.7rem;border-bottom:1px solid var(--line)}
.fig{font-family:var(--mono);font-size:.82rem;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.capline .tag{display:inline-block;flex:none}
.specimen .v{font:600 1.55rem/1.15 var(--serif);margin-top:.3rem;overflow-wrap:anywhere}
.sci{font:italic 1.02rem/1.3 var(--serif);color:var(--muted)}

.result{padding:.85rem 1.5rem 1rem;min-width:0}

/* the ladder */
.rhead,.rung{display:grid;grid-template-columns:2.4rem 12.5rem 10.5rem 1fr 4.4rem;column-gap:1rem;align-items:center;padding:0 .9rem 0 .5rem}
.rhead{padding-bottom:.3rem}
.rungs{--rh:3.1rem;position:relative;display:grid;grid-auto-rows:var(--rh)}
.rungs::before{content:"";position:absolute;left:1.7rem;top:calc(var(--rh)/2);bottom:calc(var(--rh)/2);width:1px;background:var(--line2)}
.rungs::after{content:"";position:absolute;z-index:1;left:calc(1.7rem - 1px);top:calc(var(--rh)/2);height:calc(var(--i)*var(--rh));width:3px;background:var(--ink);opacity:0;transform-origin:top}
.rungs.locked::after{opacity:1;animation:spine .4s var(--ease) both}
.rung{--c:var(--ink);position:relative;border-radius:6px;transition:background .25s var(--ease)}
[data-tier=fast]{--c:var(--fast)} [data-tier=balanced]{--c:var(--bal)} [data-tier=heavy]{--c:var(--heavy)}
.ng{position:relative;z-index:2;display:grid;place-items:center;width:2.4rem;height:2.4rem}
.ng svg{width:1.5rem;height:1.5rem;fill:var(--c);background:var(--paper);border-radius:50%}
.rung.on .ng svg{background:var(--white)}
.rt b{font-size:1.25rem;font-weight:650;letter-spacing:-.005em}
.rt small{display:block;font:.82rem var(--mono);color:var(--muted);margin-top:.1rem}
.chosen{margin-left:.7rem;font-size:max(12px,.72rem);letter-spacing:.14em;text-transform:uppercase;font-weight:700;background:var(--ink);color:var(--paper);padding:.14rem .5rem;border-radius:3px;vertical-align:.2em;animation:lock .3s var(--ease) both}
.rm{display:flex;flex-direction:column;font:.86rem/1.4 var(--mono);color:var(--muted)}
.rbar{height:.85rem;background:var(--sunk);border:1px solid var(--line);border-radius:3px;overflow:hidden}
.rbar i{display:block;height:100%;min-width:3px;background:var(--c);opacity:.3;border-radius:2px;transform-origin:left}
.rv{font:600 1.5rem var(--mono);text-align:right;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.rung.on{background:var(--white);box-shadow:inset 0 0 0 1px var(--ink)}
.rung.on .rbar i{opacity:1;animation:grow .45s var(--ease) both}
.rung.dim .rt b,.rung.dim .rv,.rung.dim .rt small,.rung.dim .rm{color:var(--dim)}
.rung.dim .rbar i{background:var(--dim);opacity:.35}
.rung.dim .ng svg{fill:var(--dim)}
.rung.scan .rbar i{animation:pulse 1.1s ease-in-out infinite}
.rung:nth-child(2).scan .rbar i{animation-delay:.18s}
.rung:nth-child(3).scan .rbar i{animation-delay:.36s}
.note{margin-top:.4rem;font-size:.84rem;color:var(--dim)}
@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes spine{from{transform:scaleY(0)}to{transform:scaleY(1)}}
@keyframes lock{from{opacity:0;transform:translateX(-.4rem)}to{opacity:1;transform:none}}
@keyframes pulse{0%,100%{opacity:.25}50%{opacity:.8}}

.why{display:flex;gap:1.2rem;align-items:baseline;margin-top:.6rem;padding-top:.6rem;border-top:1px solid var(--line);color:var(--muted);min-height:2.3rem;font-size:1rem}
.why .micro{flex:0 0 5.6rem}
.why b{color:var(--ink);font-weight:650}

.res{display:grid;grid-template-columns:1fr 1.15fr;min-height:10.4rem;margin-top:.4rem;border-top:1px solid var(--line)}
.blk{padding:.8rem 1.5rem .2rem 0;min-width:0}
.blk+.blk{border-left:1px solid var(--line);padding:.8rem 0 .2rem 1.5rem}
.big{font:600 2.45rem/1.08 var(--serif);letter-spacing:-.015em;margin-top:.35rem;overflow-wrap:anywhere}
.big.placeholder,.num.placeholder{color:var(--dim);font-weight:400}
.verdict{display:inline-flex;align-items:center;gap:.6rem;margin-top:.7rem;padding:.1rem 0 .1rem .9rem;border-left:5px solid currentColor;font-weight:800;font-size:1.6rem;letter-spacing:.12em;line-height:1.2;text-transform:uppercase}
.verdict.ok{color:var(--ok)} .verdict.bad{color:var(--bad)}
.verdict.na{color:var(--muted);font-size:1.15rem;font-weight:650;letter-spacing:.06em;border-left-width:3px;text-transform:none}
.vi{width:1.5rem;height:1.5rem;fill:none;stroke:currentColor;stroke-width:3.2;stroke-linecap:square;flex:none}
.truth{margin-top:.55rem;font-size:1.02rem;color:var(--muted)}
.truth b{color:var(--ink);font-weight:650}
.mh{display:flex;align-items:center;justify-content:space-between;gap:1rem}
.tc{display:inline-flex;align-items:center;gap:.45rem;font-weight:650}
.tc svg{width:1.1rem;height:1.1rem;fill:var(--c)}
.stats{display:grid;grid-template-columns:1.7fr 1fr 1fr;gap:1.2rem;margin-top:.45rem}
.stat .micro{display:block;margin-bottom:.3rem}
.num{font:600 2.45rem/1.05 var(--mono);letter-spacing:-.03em;font-variant-numeric:tabular-nums}
.num.sm{font-size:1.6rem;letter-spacing:-.02em;padding-top:.45rem}
.stat .s{color:var(--muted);font-size:.9rem;margin-top:.2rem}
.save{margin-top:.3rem;font-size:1.05rem;font-weight:650;white-space:nowrap}
.meter{height:.75rem;margin-top:.7rem;background:var(--sunk);border:1px solid var(--line);border-radius:3px;overflow:hidden}
.meter i{display:block;height:100%;min-width:3px;background:var(--c,var(--ink));border-radius:2px;transform-origin:left;animation:grow .5s var(--ease) both}
.mscale{display:flex;justify-content:space-between;margin-top:.3rem;font:.8rem var(--mono);color:var(--dim)}
.sk{height:1.3rem;margin-top:.8rem;background:var(--sunk);border-radius:3px;animation:pulse 1.2s ease-in-out infinite}
.sk.h{height:2.8rem;width:70%;margin-top:.6rem} .sk.m{width:45%} .sk.s{width:30%;height:1.8rem}

/* compare sheet */
.sheetwrap{overflow-x:auto}
table.sheet{width:100%;border-collapse:collapse;table-layout:fixed}
.sheet th.rl{width:10.5rem;text-align:left;padding:.5rem .5rem .5rem 0;vertical-align:middle;font-weight:650}
.sheet thead th{text-align:left;vertical-align:bottom;padding:.2rem 1.1rem .7rem;border-bottom:2px solid var(--ink)}
.sheet thead .pn{display:block;font:600 1.35rem/1.2 var(--serif);margin-top:.25rem;color:var(--ink)}
.sheet thead th.rl{padding-left:0}
.sheet td{padding:.4rem 1.1rem;border-bottom:1px solid var(--line);vertical-align:middle;height:3.3rem}
.sheet tbody tr:last-child td,.sheet tbody tr:last-child th{border-bottom:0}
.sheet tbody th.rl{border-bottom:1px solid var(--line)}
.sheet .best{background:var(--white);box-shadow:inset 2px 0 0 var(--ink),inset -2px 0 0 var(--ink)}
.sheet thead th.best{box-shadow:inset 2px 0 0 var(--ink),inset -2px 0 0 var(--ink),inset 0 2px 0 var(--ink)}
.sheet .pbig{font:600 1.55rem/1.1 var(--serif);overflow-wrap:anywhere}
.sheet .cnum{font:600 1.7rem/1 var(--mono);letter-spacing:-.02em}
.sheet .rnum{font:600 1.35rem var(--mono)}
.sheet .meter{margin-top:.4rem;height:.6rem}
.sheet .verdict{font-size:1.2rem;margin-top:0}
.sheet .sv b{font-size:1.1rem}
.sheet .sv small{display:block;font-size:.85rem;color:var(--muted)}
.sheet .best .sv.gain b{background:var(--ink);color:var(--paper);padding:.1rem .55rem;border-radius:4px}
.sheet .pend{color:var(--dim)}
.sheet .sk{margin-top:0;width:60%}
.take{margin-top:.8rem;padding:.2rem 0 .2rem 1.1rem;border-left:3px solid var(--ink);font:1.25rem/1.45 var(--serif)}
.take b{font-weight:700}

/* ledger (in flow, never overlays) */
.ledger{margin-top:auto;border-top:1px solid var(--line2);padding-top:.55rem}
.ledger .sum{display:flex;align-items:center;gap:1.4rem;min-height:2rem;flex-wrap:wrap}
.ledger .sum .t{flex:1;min-width:16rem;color:var(--muted);font-size:1rem}
.ledger .sum .t b{color:var(--ink);font-weight:650}
.keys{display:flex;gap:1rem;color:var(--dim);font-size:.86rem}
kbd{font-family:var(--mono);font-size:.78rem;border:1px solid var(--line2);border-radius:4px;padding:0 .35rem;color:var(--muted);background:var(--paper)}
.ledger .body{display:none;max-height:36vh;overflow:auto;margin-top:.8rem}
.ledger.open .body{display:block}
table.lt{width:100%;border-collapse:collapse;font-size:.95rem}
.lt th{text-align:left;color:var(--dim);font-weight:650;font-size:max(12px,.76rem);letter-spacing:.1em;text-transform:uppercase;padding:.4rem .7rem;border-bottom:1px solid var(--ink)}
.lt td{padding:.5rem .7rem;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
.lt td:not(:first-child){font-family:var(--mono)}
.lt tr.hero td{background:var(--white)}
.lt tr.hero td:first-child{box-shadow:inset 3px 0 0 var(--ink);font-weight:650}
.mix{display:inline-flex;height:.6rem;width:6.5rem;border:1px solid var(--line);border-radius:2px;overflow:hidden;background:var(--sunk);vertical-align:middle}
.mix i{display:block;height:100%}
.mixn{margin-left:.6rem;color:var(--muted);font-size:.85rem}
.foot{color:var(--dim);font-size:.88rem;margin-top:.7rem;max-width:70rem}
.recent{display:flex;gap:.45rem;flex-wrap:wrap;margin-top:.8rem}
.pill{font-size:.84rem;padding:.15rem .6rem;border:1px solid var(--line2);border-radius:4px;color:var(--muted)}
.pill.ok{color:var(--ok)} .pill.bad{color:var(--bad)}
.pill.ok::before{content:"\2713\00a0"} .pill.bad::before{content:"\2717\00a0"}

@media (max-width:1250px){.rhead,.rung{grid-template-columns:2.4rem 11rem 1fr 4rem}.rm{display:none}.rhead .rmh{display:none}}
@media (max-height:800px){.app{gap:.6rem}.rungs{--rh:2.8rem}.thumb .ph{height:2.4rem}label.thumb.up{min-height:4.6rem}.res{min-height:9.4rem}.sheet td{height:2.9rem;padding:.28rem 1.1rem}.take{margin-top:.6rem}.blk{padding-top:.6rem}.blk+.blk{padding-top:.6rem}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important;scroll-behavior:auto!important}}
</style>
</head>
<body>
<div id="mockbar"></div>
<div class="err" id="err" role="alert"></div>
<div class="app">
  <header class="top">
    <div class="brand">
      <svg class="mark" viewBox="0 0 32 32" aria-hidden="true"><rect class="s" x="4" y="5" width="9" height="5.5"/><rect class="o" x="4.8" y="14.3" width="17" height="4.4"/><rect class="o" x="4.8" y="22.3" width="23" height="4.4"/></svg>
      <div><h1>InferPilot</h1><p>Sends each image to the cheapest model likely to get it right.</p></div>
    </div>
    <div class="tools">
      <div class="status" role="group" aria-label="Service health">
        <span class="st"><span class="dot" id="h_gateway"></span>Gateway</span>
        <span class="st"><span class="dot" id="h_fast"></span>Fast</span>
        <span class="st"><span class="dot" id="h_balanced"></span>Balanced</span>
        <span class="st"><span class="dot" id="h_heavy"></span>Heavy</span>
      </div>
      <nav class="links">
        <a id="l_graf" target="_blank" rel="noopener">Grafana</a>
        <a id="l_prom" target="_blank" rel="noopener">Prometheus</a>
        <a id="l_swag" target="_blank" rel="noopener">API docs</a>
      </nav>
    </div>
  </header>

  <div class="flow">
    <div class="steps" role="group" aria-label="Demo steps">
      <button class="step" data-s="1"><span class="n">01</span>Easy image</button>
      <button class="step" data-s="2"><span class="n">02</span>Hard image</button>
      <button class="step" data-s="3"><span class="n">03</span>Hard image, cheap model</button>
      <button class="step" data-s="4"><span class="n">04</span>Compare policies</button>
    </div>
    <span class="sp"></span>
    <button class="quiet" id="warm">Warm up models</button>
    <button class="quiet" id="reset">Reset session</button>
  </div>

  <section class="panel controls">
    <div class="row">
      <div class="lbl micro">Image</div>
      <div class="film" id="film"></div>
    </div>
    <div class="row">
      <div class="lbl micro">Policy</div>
      <div class="seg" id="seg"></div>
      <select class="more" id="more" aria-label="Other policies"></select>
      <span class="grow"></span>
      <button class="btn" id="cmpbtn">Compare 3 policies<kbd>C</kbd></button>
      <button class="btn primary" id="send">Send image<kbd>Enter</kbd></button>
    </div>
  </section>

  <section class="stage">
    <figure class="panel specimen">
      <div class="pic"><img id="pic" alt="Selected camera-trap image"></div>
      <figcaption>
        <div class="capline"><span class="fig" id="picFile">-</span><span class="tag" id="picCat"></span></div>
        <div class="micro">Ground truth</div>
        <div class="v" id="truthName">-</div>
        <div class="sci" id="truthSci"></div>
      </figcaption>
    </figure>
    <div class="panel result" id="result" aria-live="polite"></div>
  </section>

  <div class="ledger" id="ledger">
    <div class="sum">
      <div class="t" id="sumtxt"></div>
      <div class="keys"><span><kbd>Enter</kbd> send</span><span><kbd>C</kbd> compare</span><span><kbd>1</kbd>-<kbd>4</kbd> steps</span></div>
      <button class="quiet" id="tog">Session details</button>
    </div>
    <div class="body" id="lbody"></div>
  </div>
</div>

<script>
const CFG = __CFG__;
const $ = id => document.getElementById(id);
const RM = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const TIERS = {
  fast:{name:'Fast', size:'Small', model:'MobileNetV3-Small', params:'1.7 M', cost:0.0367, acc:'49.8%'},
  balanced:{name:'Balanced', size:'Medium', model:'ResNet-18', params:'11.3 M', cost:0.1515, acc:'58.1%'},
  heavy:{name:'Heavy', size:'Large', model:'ConvNeXt-Base', params:'87.8 M', cost:1.0, acc:'75.6%'}
};
const TCOL = {fast:'var(--fast)', balanced:'var(--bal)', heavy:'var(--heavy)'};
const SHAPE = {
  fast:'<svg viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="4"/></svg>',
  balanced:'<svg viewBox="0 0 20 20" aria-hidden="true"><rect x="4.5" y="4.5" width="11" height="11"/></svg>',
  heavy:'<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 1.5 18.5 10 10 18.5 1.5 10Z"/></svg>'
};
const ICO_OK = '<svg class="vi" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12.5 9.5 18 20 6.5"/></svg>';
const ICO_BAD = '<svg class="vi" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 5 19 19M19 5 5 19"/></svg>';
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
const tierName = t => (TIERS[t]||{name:t||'-'}).name;
const sleep = ms => new Promise(r=>setTimeout(r,ms));
const esc = s => String(s).replace(/[&<>"]/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

const S = {images:CFG.images, sel:CFG.images.length?0:null, upload:null, upUrl:null, strat:GATE, busy:false, log:[], done:new Set(), view:null, scanning:false};

function showErr(m){ const e=$('err'); e.textContent=m; e.classList.add('show'); clearTimeout(showErr.t); showErr.t=setTimeout(()=>e.classList.remove('show'),9000); }
$('err').addEventListener('click', ()=>$('err').classList.remove('show'));

/* ---------- controls ---------- */
function renderFilm(){
  const f=$('film'); const sl=f.scrollLeft;
  let h = S.images.map(im => `<button class="thumb ${S.sel===im.i?'sel':''}" data-i="${im.i}" title="${esc(im.file)}"><span class="ph"><img src="/img/${im.i}" alt=""></span><span class="cap"><span class="tag ${im.category}">${im.category}</span><span class="nm">${esc(nice(im.label))}</span></span></button>`).join('');
  if(S.upload) h += `<button class="thumb ${S.sel==='upload'?'sel':''}" data-i="upload" title="${esc(S.upload.name)}"><span class="ph"><img src="${S.upUrl}" alt=""></span><span class="cap"><span class="tag UPLOAD">YOURS</span><span class="nm">${esc(S.upload.name)}</span></span></button>`;
  h += `<label class="thumb up">+ Upload<br>your image<input type="file" id="file" accept="image/*" class="sr"></label>`;
  f.innerHTML = h; f.scrollLeft = sl;
  const sel=f.querySelector('.thumb.sel'); if(sel) sel.scrollIntoView({inline:'nearest',block:'nearest'});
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
  if(!im){ $('pic').removeAttribute('src'); $('picFile').textContent='No image'; $('picCat').textContent=''; $('picCat').className='tag'; $('truthName').textContent='No demo images found'; $('truthSci').textContent='Run demo\\verify_images.py first.'; return; }
  $('pic').src = im.src;
  $('picFile').textContent = im.file;
  $('picCat').textContent = im.category==='UPLOAD' ? 'YOURS' : im.category;
  $('picCat').className = 'tag '+im.category;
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
  finally{ S.scanning=false; lock(false); renderAll(); $('result').scrollIntoView({behavior:RM?'auto':'smooth',block:'nearest'}); }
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
  const keys=['fast','balanced','heavy']; const idx=keys.indexOf(chosen);
  let h='<div class="rhead micro"><span></span><span>Tier</span><span class="rmh">Size &middot; accuracy</span><span>Cost, scaled to Heavy</span><span></span></div>';
  h+=`<div class="rungs ${idx>=0&&!scanning?'locked':''}" style="--i:${Math.max(idx,0)}">`;
  keys.forEach(k=>{
    const t=TIERS[k]; const cls = scanning?'scan':(chosen?(chosen===k?'on':'dim'):'');
    h+=`<div class="rung ${cls}" data-tier="${k}"><span class="ng">${SHAPE[k]}</span><div class="rt"><b>${t.name}</b>${(!scanning&&chosen===k)?'<span class="chosen">Chosen</span>':''}<small>${t.size} &middot; ${t.model}</small></div><div class="rm"><span>${t.params} params</span><span>${t.acc} accuracy</span></div><div class="rbar"><i style="width:${t.cost*100}%"></i></div><div class="rv">${t.cost.toFixed(2)}</div></div>`;
  });
  return h+'</div><div class="note">Accuracy is out-of-distribution test accuracy on unseen camera sites. Cost is normalised so Heavy = 1.00.</div>';
}
function whyText(r){
  if(!r) return 'Choose an image and a policy, then press <b>Send image</b>. The ladder shows which model the policy picked and what it cost.';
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
  if(r.correct===true) return `<span class="verdict ok">${ICO_OK}Correct</span>`;
  if(r.correct===false) return `<span class="verdict bad">${ICO_BAD}Wrong</span>`;
  return '<span class="verdict na">Not labelled</span>';
}
function renderResult(){
  const v=S.view; const box=$('result');
  if(v && v.mode==='compare'){ box.innerHTML = compareHTML(v); return; }
  const r = v?v.r:null;
  let h = ladderHTML(r?r.tier:null, S.scanning);
  const why = S.scanning ? 'Routing with <b>'+esc((STRATS[S.strat]||{label:S.strat}).label)+'</b>&hellip;' : whyText(r);
  h += `<div class="why"><span class="micro">Decision</span><div id="why">${why}</div></div>`;
  if(r){
    h += `<div class="res"><div class="blk"><div class="micro">Prediction</div><div class="big">${esc(nice(r.pred))}</div><div class="sci">${esc(sci(r.pred))}</div>${verdictHTML(r)}${r.truth&&r.correct===false?`<div class="truth">Actually: <b>${esc(nice(r.truth))}</b></div>`:''}</div>
      <div class="blk" data-tier="${esc(r.tier)}"><div class="mh"><span class="micro">Cost &amp; speed</span><span class="tc">${SHAPE[r.tier]||''}${esc(tierName(r.tier))}</span></div>
        <div class="stats">
          <div class="stat"><span class="micro">Relative cost</span><div class="num">${r.cost.toFixed(2)}</div><div class="save">${costSub(r)}</div></div>
          <div class="stat"><span class="micro">Response</span><div class="num sm">${fmtMs(r.ms)}</div><div class="s">model ${fmtMs(r.modelMs)}</div></div>
          <div class="stat"><span class="micro">Confidence</span><div class="num sm">${r.conf!=null?Math.round(r.conf*100)+'%':'-'}</div></div></div>
        <div class="meter"><i style="width:${Math.min(r.cost,1)*100}%"></i></div><div class="mscale"><span>0</span><span>Heavy = 1.00</span></div></div></div>`;
  } else if(S.scanning){
    h += `<div class="res"><div class="blk"><div class="micro">Prediction</div><div class="sk h"></div><div class="sk m"></div><div class="sk s"></div></div><div class="blk"><div class="micro">Cost &amp; speed</div><div class="sk h"></div><div class="sk"></div><div class="sk m"></div></div></div>`;
  } else {
    h += `<div class="res"><div class="blk"><div class="micro">Prediction</div><div class="big placeholder">&ndash;</div></div><div class="blk"><div class="micro">Cost &amp; speed</div><div class="num placeholder">&ndash;</div></div></div>`;
  }
  box.innerHTML = h;
}
function saveHTML(r){
  const s=1-r.cost;
  if(Math.abs(s)<0.005) return '<span class="sv"><b>Baseline</b><small>1.00, no saving</small></span>';
  return s>0 ? `<span class="sv gain"><b>${Math.round(s*100)}% cheaper</b><small>than always-Heavy</small></span>`
             : `<span class="sv"><b>${Math.round(-s*100)}% more</b><small>than always-Heavy${r.pre?' (Fast pre-call billed)':''}</small></span>`;
}
function compareHTML(v){
  const next = v.rs.findIndex(x=>!x); let win=[];
  if(next===-1){
    const okI=v.rs.map((r,i)=>r.correct!==false?i:-1).filter(i=>i>=0);
    if(okI.length){ const m=Math.min(...okI.map(i=>v.rs[i].cost)); win=okI.filter(i=>v.rs[i].cost-m<0.005); if(win.length===3) win=[]; }
  }
  const rows=[
    ['Routed to', r=>`<span class="tc" data-tier="${esc(r.tier)}">${SHAPE[r.tier]||''}${esc(tierName(r.tier))}</span>`],
    ['Prediction', r=>`<div class="pbig">${esc(nice(r.pred))}</div><div class="sci">${esc(sci(r.pred))}</div>`],
    ['Verdict', r=>verdictHTML(r)],
    ['Relative cost', r=>`<div class="cnum">${r.cost.toFixed(2)}</div><div class="meter" style="--c:${TCOL[r.tier]||'var(--ink)'}"><i style="width:${Math.min(r.cost,1)*100}%"></i></div>`],
    ['Saving vs Heavy', saveHTML],
    ['Response time', r=>`<span class="rnum">${fmtMs(r.ms)}</span>`]
  ];
  let h='<div class="sheetwrap"><table class="sheet"><thead><tr><th class="rl"><span class="micro">Same image</span></th>';
  v.order.forEach((k,i)=>{ h+=`<th scope="col" class="${win.includes(i)?'best':''}"><span class="micro">${win.includes(i)?'Cheapest correct':(k===GATE?'Router':'Baseline')}</span><span class="pn">${STRATS[k].label}</span></th>`; });
  h+='</tr></thead><tbody>';
  rows.forEach((row,ri)=>{
    h+=`<tr><th scope="row" class="rl micro">${row[0]}</th>`;
    v.order.forEach((k,i)=>{
      const r=v.rs[i]; const cls=win.includes(i)?'best':'';
      if(r) h+=`<td class="${cls}">${row[1](r)}</td>`;
      else h+=`<td class="pend ${cls}">${ri===0 ? (i===next?'Routing&hellip;':'Waiting') : '<div class="sk"></div>'}</td>`;
    });
    h+='</tr>';
  });
  h+='</tbody></table></div>';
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
    `Session: <b>${S.log.length}</b> request${S.log.length===1?'':'s'}` + (g?` &middot; V2b gate sent <b>${Math.round(g.heavy/g.n*100)}%</b> to Heavy at <b>${Math.round((1-g.cost/g.n)*100)}%</b> lower cost than always-Heavy`:'') + ` <span style="color:var(--dim)">(hand-picked images)</span>`;
  $('tog').textContent = $('ledger').classList.contains('open') ? 'Hide details' : 'Session details';
  let h='<table class="lt"><thead><tr><th>Policy</th><th>Requests</th><th>Tier mix (S / M / L)</th><th>Heavy share</th><th>Avg cost</th><th>vs always-Heavy</th><th>Correct</th></tr></thead><tbody>';
  Object.keys(m).forEach(k=>{
    const a=m[k]; const sv=Math.round((1-a.cost/a.n)*100);
    h+=`<tr class="${k===GATE?'hero':''}"><td>${STRATS[k]?STRATS[k].label:k}</td><td>${a.n}</td><td><span class="mix"><i style="width:${a.fast/a.n*100}%;background:var(--fast)"></i><i style="width:${a.balanced/a.n*100}%;background:var(--bal)"></i><i style="width:${a.heavy/a.n*100}%;background:var(--heavy)"></i></span><span class="mixn">${a.fast} / ${a.balanced} / ${a.heavy}</span></td><td>${Math.round(a.heavy/a.n*100)}%</td><td>${(a.cost/a.n).toFixed(2)}</td><td>${sv>0?sv+'% cheaper':(sv===0?'same':(-sv)+'% more')}</td><td>${a.known?a.ok+' / '+a.known:'-'}</td></tr>`;
  });
  h+='</tbody></table>';
  h+='<div class="recent">'+S.log.slice(-10).reverse().map(r=>`<span class="pill ${r.correct===true?'ok':(r.correct===false?'bad':'')}">${esc(r.image)} &middot; ${STRATS[r.strategy]?STRATS[r.strategy].label:r.strategy} &middot; ${TIERS[r.tier]?TIERS[r.tier].name:r.tier}</span>`).join('')+'</div>';
  h+='<div class="foot">These images are hand-picked to show the contrast, so the counts here are not a representative sample. Measured accuracy and cost over the full 3,556-image holdout are in the report.</div>';
  $('lbody').innerHTML = S.log.length?h:'<div class="foot">Nothing sent yet. Each request you send will be tallied here.</div>';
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
    ['gateway','fast','balanced','heavy'].forEach(k=>{ $('h_'+k).className='dot '+(h[k]?'ok':'bad'); $('h_'+k).title = h[k]?'Healthy':'Not responding'; });
  }catch(e){ ['gateway','fast','balanced','heavy'].forEach(k=>{ $('h_'+k).className='dot bad'; $('h_'+k).title='Not responding'; }); }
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
$('tog').addEventListener('click', ()=>{ const l=$('ledger'); l.classList.toggle('open'); renderLedger(); if(l.classList.contains('open')) l.scrollIntoView({behavior:RM?'auto':'smooth',block:'nearest'}); });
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
