"""
Tasneef AI — RAG Data Preparation Script
=========================================
Reads Quran translation, tafseer, themes, and surah metadata.
Outputs a single JSON file of composite documents ready for embedding.

Usage:
    python prepare_composites.py \
        --translation path/to/translation.json \
        --tafseer path/to/tafseer.json \
        --themes path/to/themes.sqlite \
        --surah-names path/to/quran-metadata-surah-name.json \
        --output composites.json
All paths are required. The output file will contain one entry per ayah (6,236 total)
with the composite text used for embedding and metadata for Pinecone.

**Note**: All data in this pipeline is retrieved from the Quranic Universal Library (qul.tarteel.ai)

"""

import argparse
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

EXPECTED_AYAH_COUNT = 6236


def load_translation(path: str) -> dict[str, str]:
    """Load translation JSON. Returns {ayah_key: translation_text}."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    translation = {}
    for key, value in raw.items():
        translation[key] = value["t"].strip()

    print(f"  Translation: loaded {len(translation)} ayahs")
    return translation


def load_tafseer(path: str) -> dict[str, str]:
    """
    Load tafseer JSON and resolve grouped references.
    Handles two value types:
      - object with "text" (and optional "ayah_keys"): primary tafseer entry
      - string: pointer to another ayah_key where the tafseer lives
    Returns {ayah_key: tafseer_text} with all references resolved.
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    tafseer = {}
    pointers = {}  # ayah_key -> target_key (for grouped entries)

    # First pass: separate primary entries from pointers
    for key, value in raw.items():
        if isinstance(value, dict):
            text = value.get("text", "").strip()
            text = strip_html(text)
            tafseer[key] = text
        elif isinstance(value, str):
            pointers[key] = value

    # Second pass: resolve pointers
    for key, target_key in pointers.items():
        if target_key in tafseer:
            tafseer[key] = tafseer[target_key]
        else:
            print(f"  WARNING: tafseer pointer {key} -> {target_key} could not be resolved")
            tafseer[key] = ""

    print(f"  Tafseer: loaded {len(tafseer)} ayahs ({len(pointers)} resolved from group pointers)")
    return tafseer


def strip_html(text: str) -> str:
    """Remove HTML tags from tafseer text."""
    return re.sub(r"<[^>]+>", "", text).strip()


def load_themes(path: str) -> dict[str, dict]:
    """
    Load themes from SQLite and fan out ranges to per-ayah entries.
    Returns {ayah_key: {"themes": [str, ...], "keywords": [str, ...]}}.
    """
    conn = sqlite3.connect(path)
    cursor = conn.execute("SELECT theme, surah_number, ayah_from, ayah_to, keywords FROM themes")

    themes = defaultdict(lambda: {"themes": [], "keywords": []})
    row_count = 0

    for theme, surah, ayah_from, ayah_to, keywords in cursor:
        row_count += 1
        keyword_list = [k.strip() for k in (keywords or "").split(",") if k.strip()]

        for ayah_num in range(ayah_from, ayah_to + 1):
            key = f"{surah}:{ayah_num}"
            if theme and theme.strip() and theme.strip() not in themes[key]["themes"]:
                themes[key]["themes"].append(theme.strip())
            for kw in keyword_list:
                if kw not in themes[key]["keywords"]:
                    themes[key]["keywords"].append(kw)

    conn.close()

    # Count unique ayahs that have at least one theme
    ayahs_with_themes = sum(1 for v in themes.values() if v["themes"])
    print(f"  Themes: {row_count} theme ranges fanned out to {ayahs_with_themes} unique ayahs")
    return dict(themes)


def load_surah_names(path: str) -> dict[int, str]:
    """Load surah metadata. Returns {surah_number: name_simple}."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    names = {}
    for key, value in raw.items():
        names[int(key)] = value["name_simple"]

    print(f"  Surah names: loaded {len(names)} surahs")
    return names


def build_composites(
    translation: dict[str, str],
    tafseer: dict[str, str],
    themes: dict[str, dict],
    surah_names: dict[int, str],
) -> list[dict]:
    """
    Build composite documents for each ayah.
    Returns a list of dicts, each containing:
      - ayah_key: "surah:ayah"
      - surah_number: int
      - ayah_number: int
      - surah_name: str
      - composite_text: the text to embed
    """
    composites = []
    missing_tafseer = []
    missing_themes = []

    # Use translation keys as the canonical set of all ayahs
    for ayah_key in sorted(translation.keys(), key=_sort_key):
        surah_num, ayah_num = map(int, ayah_key.split(":"))
        surah_name = surah_names.get(surah_num, f"Surah {surah_num}")

        # Build composite text
        lines = [f"Surah {surah_name} ({surah_num}), Ayah {ayah_num}"]

        # Translation (always present)
        lines.append(f"Translation: {translation[ayah_key]}")

        # Tafseer (may be missing for some ayahs)
        tafseer_text = tafseer.get(ayah_key, "")
        if tafseer_text:
            lines.append(f"Tafseer: {tafseer_text}")
        else:
            missing_tafseer.append(ayah_key)

        # Themes and keywords (may be missing)
        theme_data = themes.get(ayah_key, {"themes": [], "keywords": []})
        if theme_data["themes"]:
            lines.append(f"Themes: {', '.join(theme_data['themes'])}")
        else:
            missing_themes.append(ayah_key)

        if theme_data["keywords"]:
            lines.append(f"Keywords: {', '.join(theme_data['keywords'])}")

        composite_text = "\n".join(lines)

        composites.append({
            "ayah_key": ayah_key,
            "surah_number": surah_num,
            "ayah_number": ayah_num,
            "surah_name": surah_name,
            "composite_text": composite_text,
            # Store theme tags separately for optional Pinecone metadata
            "theme_tags": theme_data["themes"],
        })

    # Validation and reporting
    print(f"\n--- Validation ---")
    print(f"  Total composites: {len(composites)}")
    if len(composites) != EXPECTED_AYAH_COUNT:
        print(f"  WARNING: expected {EXPECTED_AYAH_COUNT} ayahs, got {len(composites)}")
    print(f"  Ayahs missing tafseer: {len(missing_tafseer)}")
    print(f"  Ayahs missing themes: {len(missing_themes)}")

    if missing_tafseer:
        print(f"  First 10 missing tafseer: {missing_tafseer[:10]}")
    if missing_themes:
        print(f"  First 10 missing themes: {missing_themes[:10]}")

    # Find longest composite for token estimation
    longest = max(composites, key=lambda c: len(c["composite_text"]))
    longest_words = len(longest["composite_text"].split())
    print(f"  Longest composite: {longest['ayah_key']} ({longest_words} words, ~{int(longest_words * 1.3)} tokens)")

    return composites


def _sort_key(ayah_key: str) -> tuple[int, int]:
    """Sort ayah keys numerically: '2:10' -> (2, 10)."""
    parts = ayah_key.split(":")
    return int(parts[0]), int(parts[1])


def main():
    parser = argparse.ArgumentParser(description="Prepare Quran composite documents for RAG embedding")
    parser.add_argument("--translation", required=True, help="Path to translation JSON")
    parser.add_argument("--tafseer", required=True, help="Path to tafseer JSON")
    parser.add_argument("--themes", required=True, help="Path to themes SQLite database")
    parser.add_argument("--surah-names", required=True, help="Path to surah metadata JSON")
    parser.add_argument("--output", default="composites.json", help="Output JSON file path")
    args = parser.parse_args()

    print("Loading sources...")
    translation = load_translation(args.translation)
    tafseer = load_tafseer(args.tafseer)
    themes = load_themes(args.themes)
    surah_names = load_surah_names(args.surah_names)

    print("\nBuilding composite documents...")
    composites = build_composites(translation, tafseer, themes, surah_names)

    # Write output
    output_path = Path(args.output)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(composites, f, ensure_ascii=False, indent=2)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\nWrote {len(composites)} composites to {output_path} ({size_mb:.1f} MB)")

    # Print a few samples for manual inspection
    print("\n--- Sample Composites ---")
    samples = ["1:1", "2:255", "112:1"]
    for sample_key in samples:
        match = next((c for c in composites if c["ayah_key"] == sample_key), None)
        if match:
            print(f"\n[{sample_key}]")
            print(match["composite_text"])
            print("---")


if __name__ == "__main__":
    main()