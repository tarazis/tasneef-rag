"""
Tasneef AI — Composite Validation Script
==========================================
Verifies that composites.json accurately reflects the source data.

Checks:
  1. Every composite's translation matches the source translation JSON
  2. Every composite's tafseer matches the source tafseer JSON (with pointer resolution)
  3. Every composite's surah_name matches the surah metadata JSON
  4. Theme deduplication (no duplicate theme strings per ayah)
  5. Summary stats: total counts, mismatches

Usage:
    python validate_composites.py \
        --composites composites.json \
        --translation path/to/translation.json \
        --tafseer path/to/tafseer.json \
        --surah-names path/to/quran-metadata-surah-name.json
"""

import argparse
import json
import re
import sys


def strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text).strip()


def resolve_tafseer(raw: dict) -> dict[str, str]:
    """Resolve tafseer JSON into {ayah_key: text}, following pointers."""
    tafseer = {}
    pointers = {}

    for key, value in raw.items():
        if isinstance(value, dict):
            tafseer[key] = strip_html(value.get("text", "").strip())
        elif isinstance(value, str):
            pointers[key] = value

    for key, target in pointers.items():
        tafseer[key] = tafseer.get(target, "")

    return tafseer


def main():
    parser = argparse.ArgumentParser(description="Validate composites against source data")
    parser.add_argument("--composites", required=True)
    parser.add_argument("--translation", required=True)
    parser.add_argument("--tafseer", required=True)
    parser.add_argument("--surah-names", required=True)
    args = parser.parse_args()

    # Load everything
    with open(args.composites, "r", encoding="utf-8") as f:
        composites = json.load(f)
    with open(args.translation, "r", encoding="utf-8") as f:
        trans_raw = json.load(f)
    with open(args.tafseer, "r", encoding="utf-8") as f:
        tafseer_raw = json.load(f)
    with open(args.surah_names, "r", encoding="utf-8") as f:
        surah_raw = json.load(f)

    # Prepare source lookups
    trans_source = {k: v["t"].strip() for k, v in trans_raw.items()}
    tafseer_source = resolve_tafseer(tafseer_raw)
    surah_names = {int(k): v["name_simple"] for k, v in surah_raw.items()}

    errors = []
    warnings = []

    for comp in composites:
        key = comp["ayah_key"]
        text = comp["composite_text"]

        # --- Check 1: Translation matches source ---
        source_trans = trans_source.get(key)
        if source_trans is None:
            errors.append(f"[{key}] Not found in translation source")
        elif f"Translation: {source_trans}" not in text:
            errors.append(f"[{key}] Translation mismatch")

        # --- Check 2: Tafseer matches source ---
        source_tafseer = tafseer_source.get(key)
        if source_tafseer is None:
            warnings.append(f"[{key}] Not found in tafseer source")
        elif source_tafseer == "":
            if "Tafseer:" in text:
                errors.append(f"[{key}] Has tafseer in composite but source is empty")
        elif f"Tafseer: {source_tafseer}" not in text:
            errors.append(f"[{key}] Tafseer mismatch")

        # --- Check 3: Surah name matches metadata ---
        expected_name = surah_names.get(comp["surah_number"])
        if expected_name is None:
            errors.append(f"[{key}] Surah {comp['surah_number']} not in metadata")
        elif comp["surah_name"] != expected_name:
            errors.append(f"[{key}] Surah name: got '{comp['surah_name']}', expected '{expected_name}'")

        # --- Check 4: No duplicate themes ---
        tags = comp.get("theme_tags", [])
        if len(tags) != len(set(tags)):
            dupes = [t for t in set(tags) if tags.count(t) > 1]
            errors.append(f"[{key}] Duplicate themes: {dupes}")

    # Report
    print(f"Validated {len(composites)} composites\n")

    if errors:
        print(f"ERRORS ({len(errors)}):")
        for e in errors[:30]:  # cap output at 30
            print(f"  {e}")
        if len(errors) > 30:
            print(f"  ... and {len(errors) - 30} more")
    else:
        print("ERRORS: 0 — all checks passed")

    if warnings:
        print(f"\nWARNINGS ({len(warnings)}):")
        for w in warnings[:20]:
            print(f"  {w}")
    else:
        print("WARNINGS: 0")

    print()
    if errors:
        print("RESULT: FAIL")
        sys.exit(1)
    else:
        print("RESULT: PASS")
        sys.exit(0)


if __name__ == "__main__":
    main()