#!/usr/bin/env python3
"""Programmatically verify eval/zh_en_mix_keystrokes.tsv against
model/phonetic_table.tsv and engine/common/zhuyin.h's Dachen keymap.

Every Zhuyin syllable in `keys` is parsed using true Dachen rules:
- Initial (optional), Medial (optional), Final (optional)
- Tone key: ' ' = Tone 1 (unmarked in phonetic_table.tsv),
  '6' = 'ˊ', '3' = 'ˇ', '4' = 'ˋ', '7' = '˙'.
- No spurious spaces after tones 2-5 ('6', '3', '4', '7').
- Every Chinese character in `expected` must appear in phonetic_table[bopomofo]
  for the decoded syllable at its aligned position.

Exit code 0 if all rows pass; non-zero otherwise.
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PHONETIC_TABLE_CANDIDATES = [
    os.path.join(ROOT, "model", "phonetic_table.tsv"),
    "/usr/share/sloth/phonetic_table.tsv",
]
TSV_PATH = os.path.join(HERE, "zh_en_mix_keystrokes.tsv")

# Exact inverse of engine/common/zhuyin.h dachenMap()
DACHEN_MAP = {
    "1": ("ㄅ", 0), "q": ("ㄆ", 0), "a": ("ㄇ", 0), "z": ("ㄈ", 0),
    "2": ("ㄉ", 0), "w": ("ㄊ", 0), "s": ("ㄋ", 0), "x": ("ㄌ", 0),
    "e": ("ㄍ", 0), "d": ("ㄎ", 0), "c": ("ㄏ", 0), "r": ("ㄐ", 0),
    "f": ("ㄑ", 0), "v": ("ㄒ", 0), "5": ("ㄓ", 0), "t": ("ㄔ", 0),
    "g": ("ㄕ", 0), "b": ("ㄖ", 0), "y": ("ㄗ", 0), "h": ("ㄘ", 0),
    "n": ("ㄙ", 0),
    "u": ("ㄧ", 1), "j": ("ㄨ", 1), "m": ("ㄩ", 1),
    "8": ("ㄚ", 2), "i": ("ㄛ", 2), "k": ("ㄜ", 2), ",": ("ㄝ", 2),
    "9": ("ㄞ", 2), "o": ("ㄟ", 2), "l": ("ㄠ", 2), ".": ("ㄡ", 2),
    "0": ("ㄢ", 2), "p": ("ㄣ", 2), ";": ("ㄤ", 2), "/": ("ㄥ", 2),
    "-": ("ㄦ", 2),
}

TONE_KEYS = {" ": "", "6": "ˊ", "3": "ˇ", "4": "ˋ", "7": "˙"}

# Reverse map for generation
BOPO_TO_DACHEN = {v[0]: k for k, v in DACHEN_MAP.items()}
TONE_TO_KEY = {"": " ", "ˊ": "6", "ˇ": "3", "ˋ": "4", "˙": "7"}

# Expected punctuation -> valid Dachen key(s) in `keys`
PUNCT_EXPECTED_TO_KEYS = {
    "，": {"<"},
    ",": {"<", ","},
    "。": {">"},
    ".": {">", "."},
    "？": {"?"},
    "?": {"?"},
    "！": {"!"},
    "!": {"!"},
    "：": {":"},
    ":": {":"},
    "；": {'"'},
    ";": {'"', ";"},
    "（": {"("},
    "(": {"("},
    "）": {")"},
    ")": {")"},
    "、": {"\\"},
    "\\": {"\\"},
    "-": {"-"},
}


def span_matches_keys(span: str, key_slice: str) -> bool:
    if len(span) != len(key_slice):
        return False
    for sc, kc in zip(span, key_slice):
        if sc in PUNCT_EXPECTED_TO_KEYS:
            if kc not in PUNCT_EXPECTED_TO_KEYS[sc]:
                return False
        elif sc.lower() != kc.lower():
            return False
    return True


def load_phonetic_table():
    path = next((p for p in PHONETIC_TABLE_CANDIDATES if os.path.exists(p)), None)
    if not path:
        raise FileNotFoundError(f"phonetic_table.tsv not found in {PHONETIC_TABLE_CANDIDATES}")
    syl_to_chars = {}
    char_to_syls = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            syl, chars = line.split("\t", 1)
            syl_to_chars[syl] = set(chars)
            for ch in chars:
                char_to_syls.setdefault(ch, []).append(syl)
    return syl_to_chars, char_to_syls


def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF)


def bopo_to_keys(syl: str) -> str:
    tone = ""
    base = syl
    if syl and syl[-1] in ("ˊ", "ˇ", "ˋ", "˙"):
        tone = syl[-1]
        base = syl[:-1]
    return "".join(BOPO_TO_DACHEN[c] for c in base) + TONE_TO_KEY[tone]


def parse_bopo_stream(bopo_str: str):
    """Split expected string + space-separated bopomofo/en tokens into aligned items."""
    return bopo_str.split(" ") if bopo_str else []


def decode_dachen_syllable(key_chunk: str) -> str:
    """Decode a single Dachen syllable key sequence (ending in ' ', '6', '3', '4', '7')."""
    if not key_chunk or key_chunk[-1] not in TONE_KEYS:
        raise ValueError(f"Syllable {key_chunk!r} does not end with a valid tone key")
    tone = TONE_KEYS[key_chunk[-1]]
    body = key_chunk[:-1]
    if not body:
        raise ValueError(f"Empty syllable body in {key_chunk!r}")
    slots = ["", "", ""]
    last_slot = -1
    for ch in body:
        if ch not in DACHEN_MAP:
            raise ValueError(f"Invalid Dachen key {ch!r} in {key_chunk!r}")
        sym, slot = DACHEN_MAP[ch]
        if slot <= last_slot:
            raise ValueError(f"Out-of-order Dachen slot for {ch!r} in {key_chunk!r}")
        slots[slot] = sym
        last_slot = slot
    return "".join(slots) + tone


def verify_row(cid, cat, keys, expected, en_toks, syl_to_chars):
    """Verify a row by walking expected and matching exact Dachen keystrokes."""
    errors = []
    if not keys or not expected:
        errors.append("empty keys or expected")
        return errors
    if cat == "typo_zh":
        # Intentional 1-key typo / dropped tone; verify ASCII keystream and CJK expected.
        if not all(32 <= ord(c) < 127 for c in keys):
            errors.append("non-ASCII char in typo_zh keys")
        if not any(is_cjk(c) for c in expected):
            errors.append("no CJK char in typo_zh expected")
        return errors
    # Check for spurious double spaces or spaces after tones 2-5
    if "  " in keys:
        errors.append("contains double space")
    # Reconstruct expected tokens: contiguous CJK chars vs non-CJK spans
    # Also check that keys does not have spaces immediately after tone 6/3/4/7
    # unless followed by an English token? Actually in our standard, no space after 6/3/4/7!
    for tk in ("6 ", "3 ", "4 ", "7 "):
        if tk in keys:
            errors.append(f"spurious space after tone key {tk[0]!r}")

    # Align expected characters with keys:
    # Each CJK char consumes one Dachen syllable from keys;
    # Each non-CJK span (English word / space) matches literally (case-insensitive) in keys.
    ki = 0
    ei = 0
    n_k = len(keys)
    n_e = len(expected)

    while ei < n_e:
        ch = expected[ei]
        if is_cjk(ch):
            # Parse one Dachen syllable from keys[ki:]
            # Collect up to 3 Dachen symbol keys with strictly increasing slot, then 1 tone key.
            last_slot = -1
            body_len = 0
            while body_len < 3 and ki + body_len < n_k:
                kc = keys[ki + body_len]
                if kc in DACHEN_MAP and DACHEN_MAP[kc][1] > last_slot:
                    last_slot = DACHEN_MAP[kc][1]
                    body_len += 1
                else:
                    break
            if body_len == 0 or ki + body_len >= n_k:
                errors.append(f"at char {ei} ({ch!r}): cannot parse Dachen syllable at keys[{ki}:]={keys[ki:ki+10]!r}")
                break
            tone_k = keys[ki + body_len]
            if tone_k not in TONE_KEYS:
                errors.append(f"at char {ei} ({ch!r}): expected tone key at keys[{ki+body_len}], got {tone_k!r} (context {keys[ki:ki+10]!r})")
                break
            syl_keys = keys[ki : ki + body_len + 1]
            syl = decode_dachen_syllable(syl_keys)
            if syl not in syl_to_chars:
                errors.append(f"at char {ei} ({ch!r}): decoded syllable {syl!r} (from {syl_keys!r}) not in phonetic_table.tsv")
                break
            if ch not in syl_to_chars[syl]:
                errors.append(f"at char {ei} ({ch!r}): char not in phonetic_table[{syl!r}] (from {syl_keys!r})")
                break
            ki += body_len + 1
            ei += 1
        else:
            # Non-CJK span (English / space)
            j = ei
            while j < n_e and not is_cjk(expected[j]):
                j += 1
            span = expected[ei:j]
            # In expected, we may have e.g. "world cup", "Python", or punctuation
            if not span_matches_keys(span, keys[ki : ki + len(span)]):
                errors.append(f"at span {span!r}: keys[{ki}:{ki+len(span)}]={keys[ki:ki+len(span)]!r} mismatch")
                break
            ki += len(span)
            ei = j

    if not errors and ki != n_k:
        errors.append(f"unconsumed trailing keys[{ki}:]={keys[ki:]!r}")

    return errors


def main():
    ap = argparse.ArgumentParser(description="Verify Zhuyin/EN keystroke dataset.")
    ap.add_argument("pos_tsv", nargs="?", help="Optional positional TSV path")
    ap.add_argument("--tsv", dest="opt_tsv", help="Path to TSV dataset")
    args = ap.parse_args()
    tsv = args.opt_tsv or args.pos_tsv or TSV_PATH
    syl_to_chars, _ = load_phonetic_table()
    total = 0
    failed = 0
    cats = {}
    with open(tsv, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 6:
                print(f"FAIL line {lineno}: expected 6 tab-separated columns, got {len(parts)}")
                failed += 1
                continue
            cid, cat, keys, expected, en_toks, note = parts
            total += 1
            cats[cat] = cats.get(cat, 0) + 1
            errs = verify_row(cid, cat, keys, expected, en_toks, syl_to_chars)
            if errs:
                failed += 1
                print(f"FAIL {cid} ({cat}): {'; '.join(errs)}")
    print(f"Verified {total} cases across {len(cats)} categories: {total - failed}/{total} passed, {failed} failed.")
    for k, v in sorted(cats.items()):
        print(f"  {k}: {v}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
