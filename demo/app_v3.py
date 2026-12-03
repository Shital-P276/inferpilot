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
<meta name="color-scheme" content="dark">
<title>InferPilot - live routing demo</title>
<style>
:root{
  color-scheme:dark;
  --bg:#121110; --panel:#181715; --panel2:#201e1b;
  --line:rgba(239,233,220,.11); --line2:rgba(239,233,220,.24);
  --text:#EFE9DC; --muted:#A8A090; --dim:#8A8375; --accent:#F1E9D8; --ink:#16140f;
  --fast:#6DB3DA; --bal:#E2B64A; --heavy:#E4735A;
  --ok:#8CC69A; --bad:#F2655A;
  --r:8px; --r2:6px;
  --font:"Segoe UI Variable Text","Segoe UI Variable","Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif;
  --serif:"Iowan Old Style","Palatino Linotype",Palatino,Cambria,Georgia,serif;
  --mono:"Cascadia Mono","Cascadia Code",Consolas,ui-monospace,monospace;
  --ease:cubic-bezier(.2,.7,.2,1);
}
*{box-sizing:border-box}
[hidden]{display:none!important}
html{font-size:clamp(15px,.5vw + 9px,20px);height:100%}
body{margin:0;height:100%;display:flex;flex-direction:column;font-family:var(--font);color:var(--text);background:var(--bg);line-height:1.45;-webkit-font-smoothing:antialiased;overflow:hidden}
body::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;opacity:.05;
  background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2' stitchTiles='stitch'/><feColorMatrix values='0 0 0 0 1 0 0 0 0 1 0 0 0 0 1 0 0 0 .6 0'/></filter><rect width='100%25' height='100%25' filter='url(%23n)'/></svg>")}
button,select,input{font:inherit;color:inherit}
button{-webkit-tap-highlight-color:transparent}
kbd{font-family:var(--mono);font-size:.78rem;padding:.05rem .4rem;border:1px solid var(--line2);border-radius:4px;color:var(--text);background:var(--panel2)}
.ml{font-size:.78rem;letter-spacing:.14em;text-transform:uppercase;color:var(--muted);font-weight:600}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}

.mock{flex:none;position:relative;z-index:3;background:#A93A28;color:#fff;text-align:center;font-weight:700;letter-spacing:.2em;padding:.4rem;font-size:.95rem}
.err{position:fixed;top:1rem;left:50%;transform:translateX(-50%);max-width:46rem;width:calc(100% - 2rem);background:var(--panel2);border:1px solid var(--line2);border-left:4px solid var(--bad);border-radius:var(--r);padding:.8rem 1.2rem;z-index:50;display:none;cursor:pointer;box-shadow:0 .5rem 1.4rem rgba(0,0,0,.4)}
.err.show{display:block;animation:rise .25s var(--ease)}
.err b{display:block;font-size:.78rem;letter-spacing:.14em;text-transform:uppercase;color:var(--bad);margin-bottom:.15rem}
.err span{font-size:1rem}
.err small{display:block;margin-top:.3rem;color:var(--dim);font-size:.8rem}

.app{flex:1;min-height:0;overflow-y:auto;overflow-x:hidden;position:relative;z-index:1}
.wrap{max-width:112rem;margin:0 auto;padding:1rem 1.6rem 1.2rem;display:flex;flex-direction:column;gap:.9rem}

header.top{display:flex;align-items:center;justify-content:space-between;gap:1.5rem;flex-wrap:wrap;padding-bottom:.9rem;border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:.9rem}
.brand svg{width:2.4rem;height:2.4rem;color:var(--accent);flex:none}
.brand h1{margin:0;font-size:1.55rem;font-weight:600;letter-spacing:.03em;line-height:1.1}
.brand small{display:block;color:var(--muted);font-size:.92rem;margin-top:.2rem}
.tools{display:flex;align-items:center;gap:1.8rem;flex-wrap:wrap}
.strip{display:flex;gap:1.2rem;flex-wrap:wrap}
.hs{display:inline-flex;align-items:center;gap:.5rem;font-size:.82rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);font-weight:600}
.hs[data-s=down]::after{content:"down";color:var(--bad);letter-spacing:.06em}
.dot{width:.7rem;height:.7rem;border-radius:50%;border:2px solid var(--dim);flex:none}
.dot.ok{background:var(--ok);border-color:var(--ok)}
.dot.bad{background:transparent;border-color:var(--bad)}
.links{display:flex;gap:1.2rem}
a.link{color:var(--muted);text-decoration:none;font-size:.92rem;border-bottom:1px solid var(--line2);padding-bottom:1px}
a.link::after{content:" \2197";font-size:.85em}
a.link:hover{color:var(--text);border-color:var(--text)}

.flow{display:flex;align-items:center;gap:.5rem;flex-wrap:wrap}
.flow .sp{flex:1}
.step{display:inline-flex;align-items:center;gap:.7rem;padding:.55rem 1.05rem .55rem .75rem;background:transparent;border:1px solid var(--line);border-radius:var(--r);cursor:pointer;color:var(--muted);font-size:.95rem;transition:color .15s,border-color .15s,background .15s}
.step .n{font-family:var(--mono);font-size:.85rem;color:var(--dim);min-width:1.1rem;text-align:center}
.step:hover{color:var(--text);border-color:var(--line2);background:var(--panel)}
.step.done{color:var(--text)}
.step.done .n{font-size:0}
.step.done .n::after{content:"\2713";font-size:1rem;color:var(--ok);font-family:var(--font)}
.step:disabled,.btn:disabled,.ghost:disabled{opacity:.45;cursor:not-allowed}
.ghost{background:transparent;border:1px solid var(--line);border-radius:var(--r);padding:.5rem 1rem;cursor:pointer;color:var(--muted);font-size:.9rem;transition:color .15s,border-color .15s}
.ghost:hover:not(:disabled){color:var(--text);border-color:var(--line2)}

.panel{background:var(--panel);border:1px solid var(--line);border-radius:var(--r)}
.controls{padding:.9rem 1.2rem;display:flex;flex-direction:column;gap:.8rem}
.row{display:flex;align-items:center;gap:1.2rem;flex-wrap:wrap}
.lbl{flex:0 0 4.5rem}
.film{display:flex;gap:.6rem;overflow-x:auto;padding:.3rem .3rem .45rem;flex:1;min-width:0;scrollbar-width:thin;scrollbar-color:var(--line2) transparent}
.thumb{flex:0 0 auto;width:8.8rem;padding:0;background:var(--panel2);border:1px solid var(--line);border-radius:var(--r2);cursor:pointer;text-align:left;overflow:hidden;color:inherit;transition:border-color .15s}
.thumb img{display:block;width:100%;height:3.8rem;object-fit:cover;background:#000}
.thumb .cap{display:flex;gap:.5rem;align-items:baseline;padding:.35rem .55rem;font-size:.85rem;color:var(--muted);white-space:nowrap;overflow:hidden}
.thumb .nmx{overflow:hidden;text-overflow:ellipsis}
.tag{font-size:.75rem;font-weight:700;letter-spacing:.12em;flex:none}
.tag.EASY{color:var(--dim)} .tag.HARD{color:var(--text)} .tag.UPLOAD{color:var(--accent)}
.thumb:hover{border-color:var(--line2)}
.thumb.sel{border-color:var(--accent);box-shadow:0 0 0 1px var(--accent)}
.thumb.sel .cap{color:var(--text)}
.thumb.up{display:grid;place-items:center;width:7rem;min-height:5.6rem;border:1px dashed var(--line2);background:transparent;color:var(--muted);font-size:.88rem;text-align:center;line-height:1.3}
.thumb.up:hover,.thumb.up:focus-within{color:var(--text);border-color:var(--accent)}
.vh{position:absolute;width:1px;height:1px;opacity:0;overflow:hidden}
.seg{display:inline-flex;border:1px solid var(--line2);border-radius:var(--r);overflow:hidden;flex-wrap:wrap}
.seg button{border:0;background:transparent;color:var(--muted);padding:.55rem 1.15rem;cursor:pointer;font-size:.95rem;transition:color .15s,background .15s}
.seg button+button{border-left:1px solid var(--line)}
.seg button:hover{color:var(--text);background:var(--panel2)}
.seg button.on{background:var(--panel2);color:var(--text);box-shadow:inset 0 -2px 0 var(--accent)}
.seg button.hero.on{background:var(--accent);color:var(--ink);box-shadow:none;font-weight:650}
select.more{background:transparent;border:1px solid var(--line);border-radius:var(--r);padding:.55rem .9rem;color:var(--muted);cursor:pointer;font-size:.92rem}
select.more:hover{border-color:var(--line2);color:var(--text)}
select.more.on{color:var(--text);border-color:var(--accent)}
select.more option{background:var(--panel);color:var(--text)}
.grow{flex:1}
.btn{padding:.65rem 1.4rem;border-radius:var(--r);border:1px solid var(--line2);background:transparent;cursor:pointer;font-weight:600;font-size:.95rem;transition:border-color .15s,background .15s,filter .15s}
.btn:hover:not(:disabled){border-color:var(--text);background:var(--panel2)}
.btn.primary{background:var(--accent);border-color:var(--accent);color:var(--ink);font-weight:700}
.btn.primary:hover:not(:disabled){background:var(--accent);filter:brightness(1.07)}

.stage{display:grid;grid-template-columns:minmax(16rem,24rem) 1fr;gap:.9rem;align-items:start}
@media (max-width:1000px){.stage{grid-template-columns:1fr}}
.spec{margin:0;overflow:hidden}
.pic{margin:.8rem;aspect-ratio:3/2;display:grid;place-items:center;background:#0b0a09;border:1px solid var(--line2)}
.pic img{max-width:100%;max-height:100%;display:block;object-fit:contain}
.pic.empty::after{content:"No image selected";color:var(--dim);font-size:.95rem}
.meta{padding:.1rem 1.2rem 1.1rem}
.fig{display:flex;justify-content:space-between;gap:1rem;font-family:var(--mono);font-size:.85rem;color:var(--muted);padding-bottom:.7rem;border-bottom:1px solid var(--line);margin-bottom:.8rem}
.fig span:first-child{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.cat{font-family:var(--font);letter-spacing:.14em;font-size:.78rem;font-weight:700;text-transform:uppercase;flex:none}
.cat.HARD{color:var(--text)} .cat.EASY{color:var(--dim)} .cat.UPLOAD{color:var(--accent)}
.meta .v{font-family:var(--serif);font-size:1.75rem;line-height:1.15;margin-top:.2rem;overflow-wrap:anywhere}
.sci{font-family:var(--serif);font-style:italic;color:var(--muted);font-size:1.05rem;min-height:1.4em}

#result{padding:1.1rem 1.4rem 0}
.ladder{position:relative;--rowh:4.3rem;--hh:2rem;--c:var(--line2)}
.lh,.node{display:grid;grid-template-columns:2.2rem minmax(10rem,1.3fr) 6rem minmax(9rem,2.6fr) 6.5rem;align-items:center;column-gap:.8rem}
.lh{height:var(--hh);font-size:.75rem;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);font-weight:600;border-bottom:1px solid var(--line)}
.lh .ra,.node .ac{text-align:right}
.node{--c:var(--accent);height:var(--rowh);border-bottom:1px solid var(--line);transition:opacity .3s,background .3s}
.node[data-tier=fast]{--c:var(--fast)} .node[data-tier=balanced]{--c:var(--bal)} .node[data-tier=heavy]{--c:var(--heavy)}
.node .mk{display:grid;place-items:center;position:relative;z-index:1}
.node .mk svg{width:1.25rem;height:1.25rem;fill:var(--panel);stroke:var(--c);stroke-width:1.8;transition:fill .3s}
.node.on .mk svg{fill:var(--c)}
.node .nm{font-size:1.3rem;font-weight:600;display:flex;align-items:center;gap:.7rem;line-height:1.2}
.node .sel{font-size:.75rem;letter-spacing:.14em;text-transform:uppercase;color:var(--c);border:1px solid var(--c);padding:.08rem .45rem;border-radius:4px;font-weight:700;opacity:0;transform:translateX(-.3rem);transition:opacity .3s var(--ease),transform .3s var(--ease)}
.node.on .sel{opacity:1;transform:none}
.node .mod{font-family:var(--mono);font-size:.8rem;color:var(--muted);margin-top:.15rem}
.node .pm,.node .ac{font-family:var(--mono);font-size:1rem;font-variant-numeric:tabular-nums}
.node .cb{display:flex;align-items:center;gap:.8rem}
.track{flex:1;height:.7rem;background:rgba(239,233,220,.07);border-radius:2px;overflow:hidden}
.track i{display:block;height:100%;background:var(--c);border-radius:2px;transform-origin:left;transition:width .5s var(--ease),opacity .3s}
.node .track i{opacity:.55}
.node.on .track i{opacity:1}
.node .cv{font-family:var(--mono);font-size:1.1rem;width:3.6rem;text-align:right;font-variant-numeric:tabular-nums}
.node.on{background:rgba(239,233,220,.045)}
.node.dim{opacity:.4}
.rail{position:absolute;left:calc(1.1rem - 1px);top:calc(var(--hh) + var(--rowh)/2);height:calc(var(--rowh)*2);width:2px;background:var(--line2)}
.rail i{position:absolute;left:0;top:0;width:2px;height:calc(var(--idx)*var(--rowh));background:var(--c);transform-origin:top;animation:draw .45s var(--ease) both}
.node.scan .mk svg{animation:pulse 1.2s ease-in-out infinite}
.node:nth-of-type(4).scan .mk svg{animation-delay:.2s} .node:nth-of-type(5).scan .mk svg{animation-delay:.4s}
@keyframes pulse{0%,100%{opacity:.35}45%{opacity:1}}
@keyframes draw{from{transform:scaleY(0)}to{transform:scaleY(1)}}
@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes rise{from{opacity:0;transform:translate(-50%,-.4rem)}to{opacity:1;transform:translate(-50%,0)}}
@keyframes fade{from{opacity:0;transform:translateY(.3rem)}to{opacity:1;transform:none}}
@keyframes shimmer{0%,100%{opacity:.5}50%{opacity:1}}
.note{font-size:.82rem;color:var(--dim);margin-top:.6rem}
.why{margin-top:.8rem;padding:.2rem 0 .2rem 1rem;border-left:2px solid var(--line2);color:var(--muted);font-size:1.05rem;min-height:2.4rem;display:flex;align-items:center}
.why b{color:var(--text);font-weight:650}

.res{display:grid;grid-template-columns:1.1fr 1fr;margin:1rem -1.4rem 0;border-top:1px solid var(--line)}
@media (max-width:1200px){.res{grid-template-columns:1fr}}
.pred,.cst{padding:1.1rem 1.4rem 1.2rem;animation:fade .35s var(--ease)}
.pred{border-right:1px solid var(--line)}
@media (max-width:1200px){.pred{border-right:0;border-bottom:1px solid var(--line)}}
.big{font-family:var(--serif);font-size:2.4rem;font-weight:500;line-height:1.1;margin-top:.45rem;overflow-wrap:anywhere}
.verdict{display:flex;align-items:center;gap:.7rem;margin-top:.9rem;font-size:1.9rem;font-weight:700;letter-spacing:.16em;text-transform:uppercase;line-height:1}
.verdict svg{width:1.9rem;height:1.9rem;fill:none;stroke:currentColor;stroke-width:3;stroke-linecap:square;flex:none}
.verdict.ok{color:var(--ok)} .verdict.bad{color:var(--bad)}
.verdict.na{color:var(--muted);font-size:1rem;letter-spacing:.12em;font-weight:600}
.verdict.sm{font-size:1rem;margin-top:0;gap:.5rem;letter-spacing:.12em}
.verdict.sm svg{width:1.1rem;height:1.1rem}
.truth{margin-top:.7rem;font-size:1rem;color:var(--muted)}
.truth b{font-family:var(--serif);font-size:1.25rem;font-weight:600;color:var(--text)}
.cnum{display:flex;align-items:baseline;gap:.7rem;margin-top:.35rem}
.cnum .num{font-family:var(--mono);font-size:3.2rem;font-weight:500;letter-spacing:-.03em;line-height:1;font-variant-numeric:tabular-nums}
.cnum .unit{font-size:.78rem;letter-spacing:.12em;text-transform:uppercase;color:var(--muted)}
.save{font-size:1.1rem;color:var(--muted);margin:.5rem 0 .9rem}
.save b{color:var(--accent);font-size:1.45rem;font-weight:650}
.meter .track{height:.6rem}
.meter .track i{animation:grow .5s var(--ease) both;opacity:1}
.meter .ms{display:flex;justify-content:space-between;margin-top:.35rem;font-family:var(--mono);font-size:.8rem;color:var(--dim)}
.kv2{display:flex;gap:2.6rem;margin-top:1rem}
.kv2 .v{font-family:var(--mono);font-size:1.6rem;font-variant-numeric:tabular-nums;line-height:1.1;margin-top:.25rem}
.sk{height:1rem;border-radius:3px;background:rgba(239,233,220,.08);margin-top:.7rem}
.sk.live{animation:shimmer 1.4s ease-in-out infinite}
.empty-note{color:var(--dim);font-size:.95rem;margin-top:.8rem}

.sheet{display:flex;flex-direction:column;margin:0 -1.4rem}
.sh-t{padding:0 1.4rem .7rem}
.sr{display:grid;grid-template-columns:minmax(9rem,1.1fr) minmax(9rem,1.5fr) 8.5rem minmax(10rem,1.6fr) 5.5rem;column-gap:1.2rem;align-items:center;padding:1rem 1.4rem;border-top:1px solid var(--line);position:relative;animation:fade .3s var(--ease)}
.sr.head{padding:.45rem 1.4rem;font-size:.75rem;letter-spacing:.12em;text-transform:uppercase;color:var(--muted);font-weight:600;animation:none}
.sr .ra{text-align:right}
.sr.win{background:rgba(239,233,220,.05)}
.sr.win::before{content:"";position:absolute;left:0;top:0;bottom:0;width:3px;background:var(--accent)}
.pn{font-size:1.15rem;font-weight:600}
.tt{display:inline-flex;align-items:center;gap:.45rem;font-size:.85rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);font-weight:600;margin-top:.2rem}
.tt svg{width:.9rem;height:.9rem;fill:var(--c);stroke:var(--c);stroke-width:1.5}
.best{font-size:.75rem;letter-spacing:.12em;text-transform:uppercase;color:var(--accent);font-weight:700;margin-top:.35rem}
.sr .big{font-size:1.5rem;margin-top:0}
.sr .sci{font-size:.95rem}
.cn{font-family:var(--mono);font-size:1.9rem;line-height:1;font-variant-numeric:tabular-nums}
.cs{font-size:.88rem;color:var(--muted);margin:.3rem 0 .45rem}
.cs b{color:var(--text);font-weight:650}
.sr.win .cs b{color:var(--accent);font-size:1.1rem}
.tm{font-family:var(--mono);font-size:1.05rem;text-align:right;font-variant-numeric:tabular-nums}
.take{margin:0 1.4rem 1.2rem;padding:.2rem 0 .2rem 1.1rem;border-left:3px solid var(--accent);font-family:var(--serif);font-size:1.35rem;line-height:1.4}
.take b{color:var(--accent);font-weight:700}

.ledger{flex:none;position:relative;z-index:2;background:var(--panel);border-top:1px solid var(--line2)}
.ledger .in{max-width:112rem;margin:0 auto;padding:.5rem 1.6rem}
.ledger .sum{display:flex;align-items:center;gap:1.4rem;min-height:2.4rem}
.ledger .sum .t{flex:1;min-width:0;color:var(--muted);font-size:.95rem}
.ledger .sum .t b{color:var(--text);font-family:var(--mono);font-weight:600}
.keys{font-size:.82rem;color:var(--dim);white-space:nowrap}
.keys kbd{margin:0 .15rem 0 .5rem}
.ledger .body{display:none;max-height:34vh;overflow:auto;margin-top:.6rem;padding-bottom:.4rem;scrollbar-width:thin;scrollbar-color:var(--line2) transparent}
.ledger.open .body{display:block}
table{width:100%;border-collapse:collapse;font-size:.92rem}
th{text-align:left;color:var(--muted);font-weight:600;font-size:.75rem;letter-spacing:.12em;text-transform:uppercase;padding:.4rem .6rem;border-bottom:1px solid var(--line2)}
td{padding:.5rem .6rem;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
td:not(:first-child){font-family:var(--mono)}
tr.hero td{background:rgba(239,233,220,.05)}
.mix{display:flex;height:.55rem;border-radius:2px;overflow:hidden;width:7rem;background:rgba(239,233,220,.07)}
.mix i{display:block;height:100%}
.foot{color:var(--dim);font-size:.82rem;margin-top:.6rem}
.recent{display:flex;gap:.4rem;flex-wrap:wrap;margin-top:.7rem}
.pill{font-size:.8rem;padding:.15rem .6rem;border-radius:4px;border:1px solid var(--line);color:var(--muted)}
.pill.ok{color:var(--ok);border-color:rgba(140,198,154,.35)} .pill.bad{color:var(--bad);border-color:rgba(242,101,90,.4)}

@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important;scroll-behavior:auto!important}}
</style>
</head>
<body>
<div id="mockbar"></div>
<div class="err" id="err" role="alert"></div>
<div class="app">
<div class="wrap">
  <header class="top">
    <div class="brand">
      <svg viewBox="0 0 40 40" aria-hidden="true"><path d="M5 4v32" stroke="currentColor" stroke-width="1.5" fill="none"/><rect x="10" y="7" width="8" height="5" fill="currentColor"/><rect x="10" y="17.5" width="16" height="5" fill="currentColor"/><rect x="10" y="28" width="26" height="5" fill="currentColor"/></svg>
      <div><h1>InferPilot</h1><small>Sends each image to the cheapest model likely to get it right</small></div>
    </div>
    <div class="tools">
      <div class="strip" role="status" aria-label="Service health">
        <span class="hs" title="Gateway"><span class="dot" id="h_gateway"></span>Gateway</span>
        <span class="hs" title="Fast model"><span class="dot" id="h_fast"></span>Fast</span>
        <span class="hs" title="Balanced model"><span class="dot" id="h_balanced"></span>Balanced</span>
        <span class="hs" title="Heavy model"><span class="dot" id="h_heavy"></span>Heavy</span>
      </div>
      <div class="links">
        <a class="link" id="l_graf" target="_blank" rel="noopener">Grafana</a>
        <a class="link" id="l_prom" target="_blank" rel="noopener">Prometheus</a>
        <a class="link" id="l_swag" target="_blank" rel="noopener">API docs</a>
      </div>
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
      <div class="lbl ml">Image</div>
      <div class="film" id="film"></div>
    </div>
    <div class="row">
      <div class="lbl ml">Policy</div>
      <div class="seg" id="seg"></div>
      <select class="more" id="more" aria-label="Other policies"></select>
      <span class="grow"></span>
      <button class="btn" id="cmpbtn">Compare 3 policies</button>
      <button class="btn primary" id="send">Send image</button>
    </div>
  </section>

  <section class="stage">
    <figure class="panel spec">
      <div class="pic" id="picbox"><img id="pic" alt="Selected camera-trap image"></div>
      <figcaption class="meta">
        <div class="fig"><span id="picFile">-</span><span class="cat" id="picCat"></span></div>
        <div class="ml">Ground truth</div>
        <div class="v" id="truthName">-</div>
        <div class="sci" id="truthSci"></div>
      </figcaption>
    </figure>
    <div class="panel" id="result" aria-live="polite"></div>
  </section>
</div>
</div>

<div class="ledger" id="ledger">
  <div class="in">
    <div class="sum">
      <div class="t" id="sumtxt"></div>
      <span class="keys"><kbd>Enter</kbd>send<kbd>C</kbd>compare<kbd>1</kbd>-<kbd>4</kbd>scenes</span>
      <button class="ghost" id="tog" aria-expanded="false">Session details</button>
    </div>
    <div class="body" id="lbody"></div>
  </div>
</div>

<script>
const CFG = __CFG__;
const $ = id => document.getElementById(id);
const TIERS = {
  fast:{name:'Fast', size:'Small', model:'MobileNetV3-Small', params:'1.7 M', cost:0.0367, acc:'49.8%'},
  balanced:{name:'Balanced', size:'Medium', model:'ResNet-18', params:'11.3 M', cost:0.1515, acc:'58.1%'},
  heavy:{name:'Heavy', size:'Large', model:'ConvNeXt-Base', params:'87.8 M', cost:1.0, acc:'75.6%'}
};
const TCOL = {fast:'var(--fast)', balanced:'var(--bal)', heavy:'var(--heavy)'};
const SHAPE = {
  fast:'<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="5.2"/></svg>',
  balanced:'<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.6 14.4 8 8 14.4 1.6 8z"/></svg>',
  heavy:'<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="3" y="3" width="10" height="10"/></svg>'
};
const ICON_OK = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3.5 12.5l5.5 5.5L20.5 6.5"/></svg>';
const ICON_BAD = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 5l14 14M19 5L5 19"/></svg>';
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
const tname = t => TIERS[t] ? TIERS[t].name : String(t||'');
const tcol = t => TCOL[t] || 'var(--muted)';
const fmtCost = c => (+c) < 0.1 ? (+c).toFixed(3) : (+c).toFixed(2);

const S = {images:CFG.images, sel:CFG.images.length?0:null, upload:null, upUrl:null, strat:GATE, busy:false, log:[], done:new Set(), view:null, scanning:false};

function showErr(m, title){
  const e=$('err');
  e.innerHTML='<b>'+esc(title||'Something went wrong')+'</b><span>'+esc(m)+'</span><small>Click to dismiss</small>';
  e.classList.add('show'); clearTimeout(showErr.t); showErr.t=setTimeout(()=>e.classList.remove('show'),9000);
}

/* ---------- controls ---------- */
function renderFilm(){
  let h = S.images.map(im => `<button class="thumb ${S.sel===im.i?'sel':''}" data-i="${im.i}" title="${esc(im.file)}" aria-pressed="${S.sel===im.i}"><img src="/img/${im.i}" alt=""><span class="cap"><span class="tag ${im.category}">${im.category}</span><span class="nmx">${esc(nice(im.label))}</span></span></button>`).join('');
  if(S.upload) h += `<button class="thumb ${S.sel==='upload'?'sel':''}" data-i="upload" title="${esc(S.upload.name)}" aria-pressed="${S.sel==='upload'}"><img src="${S.upUrl}" alt=""><span class="cap"><span class="tag UPLOAD">YOURS</span><span class="nmx">${esc(S.upload.name)}</span></span></button>`;
  h += `<label class="thumb up">+ Upload<br>your image<input type="file" id="file" accept="image/*" class="vh"></label>`;
  $('film').innerHTML = h;
  $('file').addEventListener('change', e => { const f=e.target.files[0]; if(!f) return; S.upload=f; if(S.upUrl) URL.revokeObjectURL(S.upUrl); S.upUrl=URL.createObjectURL(f); S.sel='upload'; renderAll(); });
}
function renderStrat(){
  $('seg').innerHTML = PRIMARY.map(k => `<button data-s="${k}" aria-pressed="${S.strat===k}" class="${S.strat===k?'on':''} ${k===GATE?'hero':''}">${STRATS[k].label}</button>`).join('');
  const rest = Object.keys(STRATS).filter(k => !PRIMARY.includes(k));
  const inMore = rest.includes(S.strat);
  $('more').className = 'more' + (inMore?' on':'');
  $('more').innerHTML = `<option value="">Other policies...</option>` + rest.map(k => `<option value="${k}" ${S.strat===k?'selected':''}>${STRATS[k].label}</option>`).join('');
}
function curImage(){ return S.sel==='upload' ? {file:S.upload.name, label:null, category:'UPLOAD', src:S.upUrl} : (S.images[S.sel] ? Object.assign({src:'/img/'+S.sel}, S.images[S.sel]) : null); }
function renderImage(){
  const im = curImage(); const pic=$('pic'), box=$('picbox');
  if(!im){
    pic.hidden=true; pic.removeAttribute('src'); box.classList.add('empty');
    $('picFile').textContent='-'; $('picCat').textContent=''; $('picCat').className='cat';
    $('truthName').textContent='No demo images found'; $('truthSci').textContent=''; return;
  }
  pic.hidden=false; box.classList.remove('empty'); pic.src = im.src;
  $('picFile').textContent = im.file; $('picFile').title = im.file;
  $('picCat').textContent = im.category; $('picCat').className = 'cat '+im.category;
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
  finally{ S.scanning=false; lock(false); renderAll(); $('result').scrollIntoView({behavior:'auto',block:'nearest'}); }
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
  const keys=['fast','balanced','heavy']; const idx=chosen?keys.indexOf(chosen):-1;
  let h=`<div class="ladder" style="--idx:${Math.max(idx,0)};--c:${idx>=0?TCOL[chosen]:'var(--line2)'}">`;
  h+='<div class="rail"><i></i></div>';
  h+='<div class="lh"><span></span><span>Tier</span><span>Parameters</span><span>Relative cost &middot; Heavy = 1.00</span><span class="ra">OOD accuracy</span></div>';
  keys.forEach(k=>{
    const t=TIERS[k]; const cls = scanning?'scan':(chosen?(chosen===k?'on':'dim'):'');
    h+=`<div class="node ${cls}" data-tier="${k}"><span class="mk">${SHAPE[k]}</span><div><div class="nm">${t.name}<span class="sel">Selected</span></div><div class="mod">${t.size} &middot; ${t.model}</div></div><div class="pm">${t.params}</div><div class="cb"><div class="track"><i style="width:${Math.max(t.cost*100,1.5)}%"></i></div><span class="cv">${fmtCost(t.cost)}</span></div><div class="ac">${t.acc}</div></div>`;
  });
  return h+'</div><div class="note">OOD accuracy is out-of-distribution test accuracy on unseen camera sites. Cost is normalised so Heavy = 1.00.</div>';
}
function whyText(r){
  if(!r) return 'Choose an image and a policy, then press <b>Send image</b>. The router will pick one of three models for it.';
  const s=STRATS[r.strategy]||{label:r.strategy,kind:''}; const T=tname(r.tier); let t='';
  if(s.kind==='fixed') t=`<b>${s.label}</b> is a fixed policy. Every image goes to ${T}, with no routing.`;
  else if(s.kind==='rr') t=`<b>Round robin</b> rotates through the tiers and ignores the image.`;
  else if(s.kind==='cascade') t=`<b>${s.label}</b> runs Fast first and bills it. ${r.tier==='fast'?"Fast's answer was kept.":'It then escalated to '+T+'.'}`;
  else t = r.tier==='fast' ? `<b>${s.label}</b> judged the cheapest model sufficient.` : r.tier==='balanced' ? `<b>${s.label}</b> chose the mid-size model.` : `<b>${s.label}</b> escalated to the largest model.`;
  if(r.fb) t+=` Fell back from ${esc(r.fb)} because that tier was unavailable.`;
  if(r.deg) t+=` Routing degraded from ${esc(r.deg)} to the gate because Fast was down.`;
  return t;
}
function saving(r){
  const s=1-r.cost; if(Math.abs(s)<0.005) return 'Same cost as Heavy';
  return s>0 ? '<b>'+Math.round(s*100)+'% cheaper</b> than Heavy' : '<b>'+Math.round(-s*100)+'% more</b> than Heavy'+(r.pre?' (Fast pre-call billed)':'');
}
function fmtMs(n){ n=+n; return Number.isFinite(n)?Math.round(n)+' ms':'-'; }
function verdictHTML(r, sm){
  const c = sm?' sm':'';
  if(r.correct===true) return `<div class="verdict ok${c}">${ICON_OK}<span>Correct</span></div>`;
  if(r.correct===false) return `<div class="verdict bad${c}">${ICON_BAD}<span>Wrong</span></div>`;
  return `<div class="verdict na${c}"><span>Not labelled</span></div>`;
}
function skelHTML(live){
  const l = live?' live':'';
  return `<section class="pred"><div class="ml">Prediction</div><div class="sk${l}" style="width:68%;height:2.4rem;margin-top:.8rem"></div><div class="sk${l}" style="width:38%"></div><div class="sk${l}" style="width:30%;height:1.6rem;margin-top:1.2rem"></div></section>
    <section class="cst"><div class="ml">Cost</div><div class="sk${l}" style="width:34%;height:2.8rem;margin-top:.8rem"></div><div class="sk${l}" style="width:55%"></div><div class="sk${l}" style="width:100%;height:.6rem;margin-top:1.1rem"></div></section>`;
}
function resHTML(r){
  const pct = Math.min(r.cost,1)*100;
  return `<section class="pred"><div class="ml">Prediction</div><div class="big">${esc(nice(r.pred)) || '-'}</div><div class="sci">${esc(sci(r.pred))}</div>${verdictHTML(r)}${r.truth&&r.correct===false?`<div class="truth">Actually: <b>${esc(nice(r.truth))}</b></div>`:''}</section>
    <section class="cst" style="--c:${tcol(r.tier)}"><div class="ml">Cost</div>
      <div class="cnum"><span class="num">${fmtCost(r.cost)}</span><span class="unit">&times; Heavy</span></div>
      <div class="save">${saving(r)}</div>
      <div class="meter"><div class="track"><i style="width:${pct}%"></i></div><div class="ms"><span>0</span><span>Heavy = 1.00</span></div></div>
      <div class="kv2"><div><div class="ml">Response</div><div class="v">${fmtMs(r.ms)}</div></div><div><div class="ml">Model only</div><div class="v">${fmtMs(r.modelMs)}</div></div><div><div class="ml">Confidence</div><div class="v">${r.conf!=null?Math.round(r.conf*100)+'%':'-'}</div></div></div>
    </section>`;
}
function renderResult(){
  const v=S.view; const box=$('result');
  if(v && v.mode==='compare'){ box.innerHTML = compareHTML(v); return; }
  const r = v?v.r:null;
  let h = ladderHTML(r?r.tier:null, S.scanning);
  h += `<div class="why" id="why">${S.scanning?'Routing&hellip; choosing a model for this image.':whyText(r)}</div>`;
  h += '<div class="res">' + (r ? resHTML(r) : skelHTML(S.scanning)) + '</div>';
  box.innerHTML = h;
}
function compareHTML(v){
  const rs=v.rs; const done=rs.every(Boolean); let win=-1; let labelled=false;
  if(done){
    labelled = rs.some(r=>r.correct!==null);
    const pool=[0,1,2].filter(i=> labelled ? rs[i].correct===true : true);
    if(pool.length) win = pool.reduce((a,b)=> (rs[b].cost < rs[a].cost-1e-9 || (Math.abs(rs[b].cost-rs[a].cost)<1e-9 && v.order[b]===GATE)) ? b : a);
  }
  let h='<div class="sheet"><div class="sh-t ml">Same image &middot; three policies</div>';
  h+='<div class="sr head"><span>Policy</span><span>Prediction</span><span>Verdict</span><span>Relative cost</span><span class="ra">Time</span></div>';
  v.order.forEach((k,i)=>{
    const r=rs[i]; const L=STRATS[k].label;
    if(!r){
      const active = i===rs.findIndex(x=>!x);
      h+=`<div class="sr"><div><div class="pn">${L}</div><div class="tt">${active?'Routing&hellip;':'Queued'}</div></div><div><div class="sk${active?' live':''}" style="width:65%;height:1.6rem;margin:0"></div></div><div><div class="sk" style="width:60%;margin:0"></div></div><div><div class="sk" style="width:80%;height:1.6rem;margin:0"></div></div><div></div></div>`;
      return;
    }
    const c=tcol(r.tier); const pct=Math.min(r.cost,1)*100;
    h+=`<div class="sr${i===win?' win':''}" style="--c:${c}"><div><div class="pn">${L}</div><div class="tt">${SHAPE[r.tier]||''}${tname(r.tier)}</div>${i===win?`<div class="best">${labelled?'Lowest cost, correct':'Lowest cost'}</div>`:''}</div>
      <div><div class="big">${esc(nice(r.pred)) || '-'}</div><div class="sci">${esc(sci(r.pred))}</div></div>
      <div>${verdictHTML(r,true)}</div>
      <div><div class="cn">${fmtCost(r.cost)}</div><div class="cs">${saving(r)}</div><div class="track"><i style="width:${pct}%;background:${c}"></i></div></div>
      <div class="tm">${fmtMs(r.ms)}</div></div>`;
  });
  h+='</div>';
  const [f,hv,g]=rs;
  if(f&&hv&&g){
    const pct=Math.round(g.cost/hv.cost*100); let t='';
    if(g.correct===true && f.correct===false) t=`Fast alone gets this wrong. The gate chose <b>${tname(g.tier)}</b> and got it right, at <b>${pct}%</b> of Heavy's cost.`;
    else if(g.correct===true && f.correct===true) t=`Every policy gets this one right, so the gate paid only <b>${pct}%</b> of Heavy's cost.`;
    else if(g.correct===false) t=`The gate is not perfect. Here it chose ${tname(g.tier)} and was wrong.`;
    else t=`The gate chose <b>${tname(g.tier)}</b> at <b>${pct}%</b> of Heavy's cost.`;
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
  const m=agg(); const g=m[GATE]; const open=$('ledger').classList.contains('open');
  $('sumtxt').innerHTML = S.log.length===0 ? 'Session: no requests yet.' :
    `Session: <b>${S.log.length}</b> requests` + (g?` &middot; V2b gate sent <b>${Math.round(g.heavy/g.n*100)}%</b> to Heavy at <b>${Math.round((1-g.cost/g.n)*100)}%</b> lower cost than always-Heavy`:'') + ` <span style="color:var(--dim)">(hand-picked images)</span>`;
  $('tog').textContent = open ? 'Hide details' : 'Session details';
  $('tog').setAttribute('aria-expanded', open?'true':'false');
  let h='<table><thead><tr><th>Policy</th><th>Requests</th><th>Tier mix</th><th>Heavy share</th><th>Avg cost</th><th>vs always-Heavy</th><th>Correct</th></tr></thead><tbody>';
  Object.keys(m).forEach(k=>{
    const a=m[k]; const sv=Math.round((1-a.cost/a.n)*100);
    h+=`<tr class="${k===GATE?'hero':''}"><td>${STRATS[k]?STRATS[k].label:k}</td><td>${a.n}</td><td><div class="mix"><i style="width:${a.fast/a.n*100}%;background:var(--fast)"></i><i style="width:${a.balanced/a.n*100}%;background:var(--bal)"></i><i style="width:${a.heavy/a.n*100}%;background:var(--heavy)"></i></div></td><td>${Math.round(a.heavy/a.n*100)}%</td><td>${fmtCost(a.cost/a.n)}</td><td>${sv>0?sv+'% cheaper':(sv===0?'same':(-sv)+'% more')}</td><td>${a.known?a.ok+' / '+a.known:'-'}</td></tr>`;
  });
  h+='</tbody></table>';
  h+='<div class="recent">'+S.log.slice(-10).reverse().map(r=>`<span class="pill ${r.correct===true?'ok':(r.correct===false?'bad':'')}">${esc(r.image)} &middot; ${STRATS[r.strategy]?STRATS[r.strategy].label:r.strategy} &middot; ${tname(r.tier)}</span>`).join('')+'</div>';
  h+='<div class="foot">These images are hand-picked to show the contrast, so the counts here are not a representative sample. Measured accuracy and cost over the full 3,556-image holdout are in the report.</div>';
  $('lbody').innerHTML = S.log.length?h:'<div class="foot">Nothing sent yet. Requests you make will be tallied here, per policy.</div>';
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
function setHealth(k, ok){ const d=$('h_'+k); d.className='dot '+(ok?'ok':'bad'); d.parentNode.dataset.s = ok?'':'down'; }
async function pollHealth(){
  try{
    const h = await (await fetch('/api/health')).json();
    ['gateway','fast','balanced','heavy'].forEach(k=>setHealth(k, !!h[k]));
  }catch(e){ ['gateway','fast','balanced','heavy'].forEach(k=>setHealth(k,false)); }
}

/* ---------- wiring ---------- */
function renderAll(){ renderFilm(); renderStrat(); renderImage(); renderResult(); renderLedger(); }
document.addEventListener('click', e=>{
  const t=e.target.closest('.thumb[data-i]'); if(t && !S.busy){ const v=t.dataset.i; S.sel = v==='upload'?'upload':+v; S.view=null; renderAll(); return; }
  const s=e.target.closest('#seg button'); if(s){ S.strat=s.dataset.s; renderStrat(); return; }
  const st=e.target.closest('.step'); if(st){ scene(+st.dataset.s); return; }
});
$('err').addEventListener('click', ()=>$('err').classList.remove('show'));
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
  else if(e.key.length===1 && '1234'.includes(e.key)) scene(+e.key);
});
$('l_graf').href=CFG.urls.grafana; $('l_prom').href=CFG.urls.prom; $('l_swag').href=CFG.urls.swagger;
if(CFG.mock) $('mockbar').innerHTML='<div class="mock">MOCK DATA &mdash; NOT REAL</div>';
if(CFG.warn) showErr(CFG.warn, 'Setup notice');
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
