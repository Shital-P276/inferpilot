#!/usr/bin/env python3
"""Find HARD and EASY demo candidates from the concurrent experiment logs.

HARD  : always_fast wrong in every observation, always_heavy correct in every
        observation, and correctness_gate_router (V2b) routed to heavy and was
        correct in every observation.
EASY  : always_fast correct in every observation, and correctness_gate_router
        (V2b) routed to fast/balanced and was correct in every observation.

Run with the WSL venv (Pillow is needed only for this candidate-mining script):

    source ~/venv_inferpilot/bin/activate
    python demo/find_candidates.py

Outputs demo/candidates.json and prints the top 10 HARD/EASY tables.
"""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = ROOT / "demo"
HOLDOUT_DIR = ROOT / "data" / "iwildcam_final_holdout_subset"
HOLDOUT_IMAGES = HOLDOUT_DIR / "images"
HELD_OUT_LABELS = ROOT / "router" / "held_out_images.csv"

RAW_SOURCES = [
    ROOT / "router" / "concurrent_experiment_raw_results.csv",
    ROOT / "router" / "concurrent_experiment_raw_v3a_full11.csv",
]
SELECTION_CSV = ROOT / "reports" / "gradcam_iwildcam" / "selection.csv"
OUTPUT_JSON = DEMO_DIR / "candidates.json"

KNOWN_IDS = ["413", "25552", "24539", "24542", "8568", "13025"]

SPECIES_POINTS = {
    "loxodonta africana": 100,
    "giraffa camelopardalis": 100,
    "syncerus caffer": 99,
    "equus quagga": 97,
    "equus grevyi": 96,
    "panthera onca": 96,
    "panthera tigris": 96,
    "panthera leo": 95,
    "puma concolor": 94,
    "acinonyx jubatus": 94,
    "leopardus pardalis": 92,
    "leopardus wiedii": 91,
    "caracal caracal": 90,
    "helarctos malayanus": 93,
    "ursus americanus": 90,
    "tremarctos ornatus": 90,
    "ceratotherium simum": 91,
    "diceros bicornis": 91,
    "hippopotamus amphibius": 89,
    "gorilla gorilla": 89,
    "pan troglodytes": 87,
    "pongo": 86,
    "crocuta crocuta": 86,
    "lycaon pictus": 88,
    "canis lupus": 86,
    "canis mesomelas": 80,
    "connochaetes": 80,
    "tragelaphus": 76,
    "alcelaphus": 75,
    "aepyceros melampus": 72,
    "madoqua": 65,
}

SPECIES_KEYWORD_POINTS = [
    ("elephant", 100),
    ("giraffe", 100),
    ("buffalo", 99),
    ("zebra", 97),
    ("tiger", 96),
    ("jaguar", 96),
    ("lion", 95),
    ("cheetah", 94),
    ("puma", 94),
    ("leopard", 92),
    ("bear", 91),
    ("rhino", 91),
    ("hippo", 89),
    ("gorilla", 89),
    ("chimp", 87),
    ("orangutan", 86),
    ("hyena", 86),
    ("wild dog", 88),
    ("wolf", 86),
    ("wildebeest", 80),
    ("antelope", 74),
    ("deer", 70),
]


def norm_path(value: str) -> str:
    return value.replace("\\", "/").strip()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def load_holdout_manifest() -> tuple[dict[str, str], set[str]]:
    labels: dict[str, str] = {}
    for row in read_csv_rows(HELD_OUT_LABELS):
        rel = norm_path(row.get("image_path", ""))
        if rel:
            labels[rel] = (row.get("true_label") or "").strip()
    return labels, set(labels)


def load_log_rows(holdout: set[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for source in RAW_SOURCES:
        if not source.is_file():
            print(f"[warn] missing log: {source.relative_to(ROOT)}")
            continue
        for row in read_csv_rows(source):
            rel = norm_path(row.get("image_path", ""))
            if rel not in holdout:
                continue
            if not (ROOT / rel).is_file():
                continue
            row["image_path"] = rel
            row["_source"] = source.name
            rows.append(row)
    return rows


def is_correct(row: dict[str, str]) -> bool:
    return str(row.get("correct", "")).strip() == "1"


def strategy_rows(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    result: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        result[row.get("strategy", "")].append(row)
    return result


def summarize_rows(rows: list[dict[str, str]]) -> dict:
    return {
        "n": len(rows),
        "correct": sum(1 for row in rows if is_correct(row)),
        "wrong": sum(1 for row in rows if not is_correct(row)),
        "tiers": sorted({row.get("routed_tier", "") for row in rows if row.get("routed_tier")}),
        "predicted": sorted(
            {row.get("predicted_class", "") for row in rows if row.get("predicted_class")}
        ),
        "latency_ms": [round(float(row.get("gateway_latency_ms") or 0), 2) for row in rows],
    }


def image_stats(rel_path: str) -> dict:
    path = ROOT / rel_path
    try:
        with Image.open(path) as image:
            width, height = image.size
            gray = image.convert("L")
            brightness = round(float(ImageStat.Stat(gray).mean[0]), 2)
        return {
            "width": width,
            "height": height,
            "mean_brightness": brightness,
            "image_ok": width >= 160 and height >= 120 and 20 <= brightness <= 240,
        }
    except Exception as exc:
        return {
            "width": 0,
            "height": 0,
            "mean_brightness": 0.0,
            "image_ok": False,
            "image_error": str(exc),
        }


def species_points(label: str) -> int:
    key = (label or "").strip().lower()
    if not key or key == "empty":
        return -999
    if key in SPECIES_POINTS:
        return SPECIES_POINTS[key]
    for keyword, points in SPECIES_KEYWORD_POINTS:
        if keyword in key:
            return points
    return 40


def candidate_score(label: str, stats: dict, observations: dict[str, dict]) -> float:
    total_obs = sum(item.get("n", 0) for item in observations.values())
    min_side = min(stats.get("width", 0), stats.get("height", 0))
    brightness = float(stats.get("mean_brightness", 0.0))
    brightness_score = max(0.0, 1.0 - abs(brightness - 128.0) / 128.0)
    return round(
        species_points(label)
        + min(total_obs, 12) * 3.0
        + min(min_side, 800) / 80.0
        + brightness_score * 10.0,
        2,
    )


def make_candidate(
    rel_path: str,
    true_label: str,
    category: str,
    rows: list[dict[str, str]],
    stats: dict,
    observations: dict[str, dict],
) -> dict:
    return {
        "image_path": rel_path,
        "true_label": true_label,
        "category": category,
        "width": stats.get("width", 0),
        "height": stats.get("height", 0),
        "mean_brightness": stats.get("mean_brightness", 0.0),
        "image_ok": bool(stats.get("image_ok", False)),
        "score": candidate_score(true_label, stats, observations),
        "observations": observations,
        "sources": sorted({row.get("_source", "") for row in rows if row.get("_source")}),
    }


def find_candidates(
    labels: dict[str, str], rows: list[dict[str, str]]
) -> tuple[list[dict], list[dict], dict[str, list[dict[str, str]]]]:
    by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_image[row["image_path"]].append(row)

    hard: list[dict] = []
    easy: list[dict] = []

    for rel_path, image_rows in by_image.items():
        true_label = labels.get(rel_path, "")
        if not true_label or true_label == "empty":
            continue
        per_strategy = strategy_rows(image_rows)
        fast = per_strategy.get("always_fast", [])
        heavy = per_strategy.get("always_heavy", [])
        gate = per_strategy.get("correctness_gate_router", [])
        if not fast or not heavy or not gate:
            continue

        fast_all_wrong = all(not is_correct(row) for row in fast)
        fast_all_right = all(is_correct(row) for row in fast)
        heavy_all_right = all(is_correct(row) for row in heavy)
        gate_all_right = all(is_correct(row) for row in gate)
        gate_tiers = {row.get("routed_tier", "") for row in gate}

        is_hard = (
            fast_all_wrong
            and heavy_all_right
            and gate_all_right
            and gate_tiers == {"heavy"}
        )
        is_easy = (
            fast_all_right
            and gate_all_right
            and gate_tiers.issubset({"fast", "balanced"})
        )
        if not (is_hard or is_easy):
            continue

        stats = image_stats(rel_path)
        if not stats.get("image_ok"):
            continue

        observations = {
            "always_fast": summarize_rows(fast),
            "always_heavy": summarize_rows(heavy),
            "correctness_gate_router": summarize_rows(gate),
        }
        candidate = make_candidate(
            rel_path,
            true_label,
            "HARD" if is_hard else "EASY",
            image_rows,
            stats,
            observations,
        )
        if is_hard:
            hard.append(candidate)
        else:
            easy.append(candidate)

    hard.sort(key=lambda item: item["score"], reverse=True)
    easy.sort(key=lambda item: item["score"], reverse=True)
    return hard, easy, by_image


def load_selection_evidence() -> dict[str, list[dict]]:
    if not SELECTION_CSV.is_file():
        return {}
    evidence: dict[str, list[dict]] = defaultdict(list)
    for row in read_csv_rows(SELECTION_CSV):
        source_path = norm_path(
            row.get("image")
            or row.get("image_path")
            or row.get("path")
            or row.get("source_path")
            or ""
        )
        if not source_path:
            continue
        image_id = Path(source_path).stem
        evidence[image_id].append({key: value for key, value in row.items() if key})
    return evidence


def selection_expected_category(selection_rows: list[dict]) -> str | None:
    roles = " ".join(
        str(row.get("role", "")) + " " + str(row.get("selection_role", ""))
        for row in selection_rows
    ).lower()
    if "fast-wrong" in roles or "heavy-right" in roles or "disagree" in roles:
        return "HARD"
    if "all-correct" in roles or "agree" in roles:
        return "EASY"
    return None


def build_known(
    labels: dict[str, str],
    by_image: dict[str, list[dict[str, str]]],
    selection: dict[str, list[dict]],
) -> list[dict]:
    known: list[dict] = []
    for image_id in KNOWN_IDS:
        rel_path = f"data/iwildcam_final_holdout_subset/images/{image_id}.jpg"
        if rel_path not in labels:
            matches = [
                path for path in labels if Path(path).stem == image_id
            ]
            if not matches:
                known.append(
                    {
                        "image_id": image_id,
                        "image_path": rel_path,
                        "true_label": None,
                        "present_in_holdout": False,
                        "evidence": {},
                        "selection": selection.get(image_id, []),
                    }
                )
                continue
            rel_path = matches[0]

        image_rows = by_image.get(rel_path, [])
        per_strategy = strategy_rows(image_rows)
        evidence = {
            strategy: summarize_rows(strategy_rows_list)
            for strategy, strategy_rows_list in sorted(per_strategy.items())
        }
        selection_rows = selection.get(image_id, [])
        known.append(
            {
                "image_id": image_id,
                "image_path": rel_path,
                "true_label": labels.get(rel_path),
                "present_in_holdout": True,
                "expected_category": selection_expected_category(selection_rows),
                "image": image_stats(rel_path),
                "evidence": evidence,
                "selection": selection_rows,
            }
        )
    return known


def print_table(title: str, candidates: list[dict]) -> None:
    print()
    print(title)
    print("-" * 132)
    print(
        f"{'#':>2}  {'image':<48} {'species':<26} {'fast':>4} {'heavy':>5} "
        f"{'gate':>4} {'size':>10} {'bright':>6} {'score':>6}"
    )
    print("-" * 132)
    for index, item in enumerate(candidates, 1):
        obs = item["observations"]
        fast = obs["always_fast"]
        heavy = obs["always_heavy"]
        gate = obs["correctness_gate_router"]
        species = item["true_label"][:26]
        filename = Path(item["image_path"]).name
        size = f"{item['width']}x{item['height']}"
        print(
            f"{index:>2}  {filename:<48} {species:<26} "
            f"{fast['n']:>2}/{fast['wrong']:<1} {heavy['n']:>2}/{heavy['correct']:<2} "
            f"{gate['n']:>2}/{gate['correct']:<1} {size:>10} "
            f"{item['mean_brightness']:>6.1f} {item['score']:>6.1f}"
        )
    print("-" * 132)
    print("fast/heavy/gate columns are observations/correct (fast shows observations/wrong).")


def print_known(known: list[dict]) -> None:
    print()
    print("KNOWN IMAGES")
    print("-" * 132)
    print(f"{'image':<10} {'species':<26} {'expected':<10} {'present':<8} evidence")
    print("-" * 132)
    for item in known:
        evidence = item.get("evidence") or {}
        parts = []
        for strategy, summary in evidence.items():
            parts.append(f"{strategy}: {summary['n']} obs, {summary['correct']} correct")
        print(
            f"{item['image_id']:<10} {str(item.get('true_label'))[:26]:<26} "
            f"{str(item.get('expected_category')):<10} "
            f"{str(item.get('present_in_holdout')):<8} {'; '.join(parts)}"
        )
    print("-" * 132)


def main() -> int:
    if not HELD_OUT_LABELS.is_file():
        print(f"[error] missing holdout manifest: {HELD_OUT_LABELS.relative_to(ROOT)}")
        return 1
    if not HOLDOUT_IMAGES.is_dir():
        print(f"[error] missing holdout image directory: {HOLDOUT_IMAGES.relative_to(ROOT)}")
        return 1

    labels, holdout = load_holdout_manifest()
    rows = load_log_rows(holdout)
    if not rows:
        print("[error] no matching holdout rows found in the raw logs")
        return 1

    hard_all, easy_all, by_image = find_candidates(labels, rows)
    selection = load_selection_evidence()
    known = build_known(labels, by_image, selection)
    hard = hard_all[:10]
    easy = easy_all[:10]

    print_table("TOP 10 HARD CANDIDATES", hard)
    print_table("TOP 10 EASY CANDIDATES", easy)
    print_known(known)

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "holdout": str(HOLDOUT_DIR.relative_to(ROOT)).replace("\\", "/"),
        "sources": [
            str(source.relative_to(ROOT)).replace("\\", "/")
            for source in RAW_SOURCES
            if source.is_file()
        ],
        "criteria": {
            "HARD": (
                "always_fast wrong in every observation; always_heavy correct in "
                "every observation; correctness_gate_router routed to heavy and "
                "correct in every observation"
            ),
            "EASY": (
                "always_fast correct in every observation; correctness_gate_router "
                "routed to fast or balanced and correct in every observation"
            ),
        },
        "stats": {
            "holdout_images": len(holdout),
            "matching_log_rows": len(rows),
            "hard_found": len(hard_all),
            "easy_found": len(easy_all),
        },
        "hard": hard,
        "easy": easy,
        "known": known,
    }
    OUTPUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print()
    print(f"Wrote {OUTPUT_JSON.relative_to(ROOT)}")
    if len(hard) < 3 or len(easy) < 3:
        print(
            "[warn] fewer than 3 HARD or EASY candidates passed the strict "
            "log evidence + image quality filters; inspect the tables above."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
