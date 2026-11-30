#!/usr/bin/env python3
"""Rigorous apples-to-apples eval: Gboard (Waydroid) vs Sloth IME (real engine).

Usage:
  python3 eval/eval_zh_en_mix.py --gate-only   # Run pure_zh sanity gate first
  python3 eval/eval_zh_en_mix.py               # Run full 80-case benchmark
  python3 eval/eval_zh_en_mix.py sloth         # Run Sloth only
  python3 eval/eval_zh_en_mix.py gboard        # Run Gboard only
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TSV_PATH = os.path.join(HERE, "zh_en_mix_keystrokes.tsv")
RESULTS_PATH = os.path.join(HERE, "zh_en_mix_results.json")
SLOTH_CPP = os.path.join(HERE, "sloth_core_eval.cpp")
SLOTH_BIN = "/tmp/sloth_core_eval"
PHONETIC_TABLE = next(
    (
        p
        for p in [
            os.path.join(ROOT, "model", "phonetic_table.tsv"),
            "/usr/share/sloth/phonetic_table.tsv",
        ]
        if os.path.exists(p)
    ),
    os.path.join(ROOT, "model", "phonetic_table.tsv"),
)

KEYCODE_MAP = {
    **{chr(c): f"KEYCODE_{chr(c).upper()}" for c in range(ord("a"), ord("z") + 1)},
    **{str(d): f"KEYCODE_{d}" for d in range(10)},
    " ": "KEYCODE_SPACE",
    ";": "KEYCODE_SEMICOLON",
    ",": "KEYCODE_COMMA",
    ".": "KEYCODE_PERIOD",
    "/": "KEYCODE_SLASH",
    "-": "KEYCODE_MINUS",
}


def edit_distance(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def char_accuracy(pred: str, gold: str) -> float:
    if not gold and not pred:
        return 1.0
    m = max(len(pred), len(gold))
    return max(0.0, 1.0 - edit_distance(pred, gold) / m) if m else 1.0


def cer(pred: str, gold: str) -> float:
    if not gold:
        return 0.0 if not pred else 1.0
    return edit_distance(pred, gold) / len(gold)


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF)


def extract_cjk(s: str) -> str:
    return "".join(ch for ch in s if is_cjk(ch))


def extract_latin_tokens(s: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", s)


def normalize_cjk_latin(s: str) -> str:
    """Case-insensitive, collapse spaces at CJK<->Latin boundaries."""
    s = s.lower().strip()
    # Remove spaces adjacent to CJK characters
    s = re.sub(r"\s+(?=[\u4e00-\u9fff\u3400-\u4dbf])", "", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff\u3400-\u4dbf])\s+", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


def load_cases(gate_only: bool = False) -> list[dict]:
    cases = []
    with open(TSV_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            cid, cat, keys, expected, en_toks, note = parts
            if gate_only and cat != "pure_zh":
                continue
            tokens = [] if en_toks == "-" else [t.strip() for t in en_toks.split(",")]
            cases.append({
                "id": cid,
                "category": cat,
                "keys": keys,
                "expected": expected,
                "english_tokens": tokens,
                "note": note,
            })
    return cases


def ensure_sloth_bin():
    if not os.path.exists(SLOTH_BIN) or os.path.getmtime(SLOTH_CPP) > os.path.getmtime(SLOTH_BIN):
        cmd = [
            "g++", "-std=c++17", "-O2",
            "-I", os.path.join(ROOT, "engine", "common"),
            SLOTH_CPP, "-o", SLOTH_BIN,
        ]
        subprocess.run(cmd, check=True)


def eval_sloth(cases: list[dict]) -> list[dict]:
    ensure_sloth_bin()
    tsv_lines = "\n".join(
        f"{c['id']}\t{c['category']}\t{c['keys']}\t{c['expected']}" for c in cases
    ) + "\n"
    p = subprocess.run(
        [SLOTH_BIN, PHONETIC_TABLE],
        input=tsv_lines,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    by_id = {}
    for line in p.stdout.splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        by_id[obj["id"]] = obj
    results = []
    for c in cases:
        obj = by_id.get(c["id"], {"output": "", "latency_ms": 0.0, "tokens": []})
        results.append({
            "id": c["id"],
            "output": obj["output"],
            "latency_ms": round(obj["latency_ms"], 2),
            "tokens": obj.get("tokens", []),
        })
    return results


def parse_bounds_center(bounds_str: str) -> tuple[int, int]:
    m = re.match(r"\[(\d+),(\d+)\]\[(\d+),(\d+)\]", bounds_str)
    if not m:
        raise ValueError(f"Bad bounds: {bounds_str}")
    x1, y1, x2, y2 = map(int, m.groups())
    return (x1 + x2) // 2, (y1 + y2) // 2


def dump_ui() -> ET.Element:
    subprocess.run(
        ["adb", "shell", "uiautomator", "dump", "/sdcard/eval_ui.xml"],
        capture_output=True,
        timeout=10,
    )
    p = subprocess.run(
        ["adb", "shell", "cat", "/sdcard/eval_ui.xml"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    return ET.fromstring(p.stdout)


def find_evalbox_coords() -> tuple[tuple[int, int], tuple[int, int]]:
    subprocess.run(
        ["adb", "shell", "am", "start", "-n", "com.sloth.evalbox/.MainActivity"],
        capture_output=True,
        timeout=10,
    )
    time.sleep(0.8)
    root = dump_ui()
    clear_xy = None
    input_xy = None
    for node in root.iter("node"):
        desc = node.attrib.get("content-desc", "")
        if desc == "CLEAR_BTN":
            clear_xy = parse_bounds_center(node.attrib["bounds"])
        elif desc == "EVAL_INPUT":
            input_xy = parse_bounds_center(node.attrib["bounds"])
    if not clear_xy or not input_xy:
        raise RuntimeError(f"Could not find EvalBox widgets: clear={clear_xy}, input={input_xy}")
    return clear_xy, input_xy


def eval_gboard(cases: list[dict]) -> list[dict]:
    clear_xy, input_xy = find_evalbox_coords()
    results = []
    for idx, c in enumerate(cases):
        # Clear box and focus input
        subprocess.run(
            ["adb", "shell", f"input tap {clear_xy[0]} {clear_xy[1]} && input tap {input_xy[0]} {input_xy[1]}"],
            capture_output=True,
            timeout=10,
        )
        time.sleep(0.15)
        keycodes = [KEYCODE_MAP[ch] for ch in c["keys"]] + ["KEYCODE_ENTER"]
        t0 = time.time()
        # Send in chunks of 20 keycodes to avoid adb shell arg limits / drops
        for off in range(0, len(keycodes), 20):
            chunk = keycodes[off : off + 20]
            subprocess.run(
                ["adb", "shell", "input", "keyevent"] + chunk,
                capture_output=True,
                timeout=15,
            )
        time.sleep(0.35)
        dt_ms = (time.time() - t0) * 1000.0
        text = ""
        try:
            root = dump_ui()
            for node in root.iter("node"):
                if node.attrib.get("content-desc") == "EVAL_INPUT":
                    text = node.attrib.get("text", "")
                    break
        except ET.ParseError:
            text = ""
        text = text.strip()
        results.append({
            "id": c["id"],
            "output": text,
            "latency_ms": round(dt_ms, 1),
        })
        if (idx + 1) % 10 == 0 or idx + 1 == len(cases):
            print(f"  [Gboard] {idx + 1}/{len(cases)} done (last: {c['id']} -> {text!r})", file=sys.stderr)
    return results


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def compute_metrics(cases: list[dict], results: list[dict]) -> dict:
    by_cat = {}
    all_char_acc = []
    all_cer = []
    zh_ed_sum = 0
    zh_len_sum = 0
    en_ed_sum = 0
    en_len_sum = 0

    strict_exact = 0
    norm_exact = 0

    en_tp = 0
    en_fp = 0
    en_fn = 0
    case_total = 0
    case_hit = 0
    pure_zh_total = 0
    pure_zh_fp = 0
    latencies = []

    for c, r in zip(cases, results):
        pred = r["output"]
        gold = c["expected"]
        cat = c["category"]
        cat_d = by_cat.setdefault(cat, {
            "n": 0, "strict_exact": 0, "norm_exact": 0,
            "char_accs": [], "en_tp": 0, "en_fp": 0, "en_fn": 0,
            "case_tot": 0, "case_hit": 0,
        })
        cat_d["n"] += 1

        is_strict = pred == gold
        is_norm = normalize_cjk_latin(pred) == normalize_cjk_latin(gold)
        strict_exact += int(is_strict)
        norm_exact += int(is_norm)
        cat_d["strict_exact"] += int(is_strict)
        cat_d["norm_exact"] += int(is_norm)

        ca = char_accuracy(normalize_cjk_latin(pred), normalize_cjk_latin(gold))
        all_char_acc.append(ca)
        all_cer.append(cer(normalize_cjk_latin(pred), normalize_cjk_latin(gold)))
        cat_d["char_accs"].append(ca)

        # Chinese-only CER
        g_zh = extract_cjk(gold)
        p_zh = extract_cjk(pred)
        if g_zh:
            zh_ed_sum += edit_distance(p_zh, g_zh)
            zh_len_sum += len(g_zh)

        # English-only span CER
        g_en_str = " ".join(c["english_tokens"]).lower()
        p_en_str = " ".join(extract_latin_tokens(pred)).lower()
        if g_en_str:
            en_ed_sum += edit_distance(p_en_str, g_en_str)
            en_len_sum += len(g_en_str)

        # English token P/R/F1 (multiset-like matching)
        gold_toks = [t.lower() for t in c["english_tokens"]]
        pred_toks = [t.lower() for t in extract_latin_tokens(pred)]
        pred_orig = extract_latin_tokens(pred)

        if cat == "pure_zh":
            pure_zh_total += 1
            if pred_toks:
                pure_zh_fp += 1

        used = [False] * len(pred_toks)
        for gt, gt_orig in zip(gold_toks, c["english_tokens"]):
            matched_idx = None
            for i, pt in enumerate(pred_toks):
                if not used[i] and pt == gt:
                    matched_idx = i
                    break
            if matched_idx is not None:
                used[matched_idx] = True
                en_tp += 1
                cat_d["en_tp"] += 1
                case_total += 1
                cat_d["case_tot"] += 1
                if pred_orig[matched_idx] == gt_orig:
                    case_hit += 1
                    cat_d["case_hit"] += 1
            else:
                en_fn += 1
                cat_d["en_fn"] += 1
        fp_here = sum(1 for u in used if not u)
        en_fp += fp_here
        cat_d["en_fp"] += fp_here

        latencies.append(r["latency_ms"])

    latencies.sort()
    prec = en_tp / (en_tp + en_fp) if (en_tp + en_fp) else 0.0
    rec = en_tp / (en_tp + en_fn) if (en_tp + en_fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0

    cat_summary = {}
    for cat, d in by_cat.items():
        cp = d["en_tp"] / (d["en_tp"] + d["en_fp"]) if (d["en_tp"] + d["en_fp"]) else None
        cr = d["en_tp"] / (d["en_tp"] + d["en_fn"]) if (d["en_tp"] + d["en_fn"]) else None
        cf1 = (2 * cp * cr / (cp + cr)) if (cp is not None and cr is not None and (cp + cr) > 0) else (0.0 if (cp is not None or cr is not None) else None)
        cat_summary[cat] = {
            "n": d["n"],
            "strict_exact": d["strict_exact"],
            "norm_exact": d["norm_exact"],
            "char_accuracy_pct": round(sum(d["char_accs"]) / len(d["char_accs"]) * 100, 1),
            "en_precision_pct": round(cp * 100, 1) if cp is not None else None,
            "en_recall_pct": round(cr * 100, 1) if cr is not None else None,
            "en_f1_pct": round(cf1 * 100, 1) if cf1 is not None else None,
            "case_acc_pct": round(d["case_hit"] / d["case_tot"] * 100, 1) if d["case_tot"] else None,
        }

    return {
        "n": len(cases),
        "strict_exact_match": strict_exact,
        "strict_exact_pct": round(strict_exact / len(cases) * 100, 1),
        "norm_exact_match": norm_exact,
        "norm_exact_pct": round(norm_exact / len(cases) * 100, 1),
        "char_accuracy_pct": round(sum(all_char_acc) / len(all_char_acc) * 100, 1),
        "cer_pct": round(sum(all_cer) / len(all_cer) * 100, 1),
        "zh_cer_pct": round(zh_ed_sum / zh_len_sum * 100, 1) if zh_len_sum else 0.0,
        "en_span_cer_pct": round(en_ed_sum / en_len_sum * 100, 1) if en_len_sum else 0.0,
        "en_tp": en_tp,
        "en_fp": en_fp,
        "en_fn": en_fn,
        "en_precision_pct": round(prec * 100, 1),
        "en_recall_pct": round(rec * 100, 1),
        "en_f1_pct": round(f1 * 100, 1),
        "case_accuracy_pct": round(case_hit / case_total * 100, 1) if case_total else 0.0,
        "pure_zh_fp_switch_rate_pct": round(pure_zh_fp / pure_zh_total * 100, 1) if pure_zh_total else 0.0,
        "latency_median_ms": round(percentile(latencies, 0.50), 1),
        "latency_p95_ms": round(percentile(latencies, 0.95), 1),
        "by_category": cat_summary,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="both", choices=["both", "sloth", "gboard"])
    ap.add_argument("--gate-only", action="store_true", help="Run only pure_zh sanity gate")
    args = ap.parse_args()

    cases = load_cases(gate_only=args.gate_only)
    out = {"gate_only": args.gate_only, "cases": cases}

    if args.mode in ("sloth", "both"):
        sloth_res = eval_sloth(cases)
        sloth_sum = compute_metrics(cases, sloth_res)
        out["sloth"] = {"results": sloth_res, "summary": sloth_sum}
        print("SLOTH:", json.dumps(sloth_sum, ensure_ascii=False))

    if args.mode in ("gboard", "both"):
        gboard_res = eval_gboard(cases)
        gboard_sum = compute_metrics(cases, gboard_res)
        out["gboard"] = {"results": gboard_res, "summary": gboard_sum}
        print("GBOARD:", json.dumps(gboard_sum, ensure_ascii=False))

    if not args.gate_only:
        with open(RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"Saved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
