"""
Tasneef AI — Composite Augmentation Script
===========================================
Reads composites.json, calls gpt-4o-mini to generate "Related Concepts"
for each ayah, and writes composites-augmented.json.

Usage:
    export OPENAI_API_KEY=sk-...
    python augment_composites.py
    python augment_composites.py --dry-run
    python augment_composites.py --start-from 500 --save-every 100

Requirements:
    pip install openai
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

MODEL = "gpt-4o-mini"
TEMPERATURE = 0.3
MAX_WORKERS = 20       # concurrent API calls
MAX_RETRIES = 5
BASE_DELAY = 2         # seconds, doubles on each retry
DRY_RUN_LIMIT = 10

SYSTEM_PROMPT = (
    "You are a Quran search optimization assistant. Given a Quran ayah with its "
    "translation, tafseer, and themes, generate 3-5 short concept phrases "
    "(2-6 words each) that a Muslim scholar or student might type when searching "
    "for THIS SPECIFIC ayah.\n\n"
    "Focus on what makes this ayah UNIQUE — not generic terms like \"divine guidance\" "
    "or \"trust in Allah\" that apply to hundreds of ayahs. Think: what would someone "
    "type if they half-remember this ayah and want to find it specifically?\n\n"
    "Include:\n"
    "- English synonyms and related terms not already in the text\n"
    "- Relevant Arabic/Islamic terminology transliterated (e.g., tawakkul, rizq, sabr)\n"
    "- Thematic connections specific to this ayah's content\n\n"
    "Do NOT include generic Islamic concepts that could apply to many ayahs.\n"
    "Do NOT repeat words or phrases already present in the translation, tafseer, "
    "or themes.\n"
    "Return ONLY a comma-separated list of phrases, nothing else."
)


def generate_concepts(client: OpenAI, composite_text: str) -> str:
    """Call the LLM and return a comma-separated concepts string."""
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                temperature=TEMPERATURE,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Ayah:\n{composite_text}"},
                ],
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            error_str = str(e)
            if "rate_limit" in error_str.lower() or "429" in error_str:
                delay = BASE_DELAY * (2 ** attempt)
                print(f"  Rate limited, retrying in {delay}s (attempt {attempt + 1}/{MAX_RETRIES})",
                      flush=True)
                time.sleep(delay)
            else:
                raise
    raise RuntimeError(f"Failed to generate concepts after {MAX_RETRIES} retries")


def augment_ayah(client: OpenAI, ayah: dict) -> dict:
    """Return a copy of the ayah dict with Related Concepts appended to composite_text."""
    concepts = generate_concepts(client, ayah["composite_text"])
    augmented = dict(ayah)
    augmented["composite_text"] = ayah["composite_text"] + f"\nRelated Concepts: {concepts}"
    return augmented


def save_progress(output_path: str, results: list[dict]) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Augment Quran composites with Related Concepts")
    parser.add_argument("--input", default="composites.json", help="Input composites JSON")
    parser.add_argument("--output", default="composites-augmented.json", help="Output path")
    parser.add_argument("--start-from", type=int, default=0,
                        help="0-based index to resume from (skips already-done ayahs)")
    parser.add_argument("--save-every", type=int, default=50,
                        help="Write progress to disk every N completed ayahs")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS,
                        help="Number of concurrent API calls")
    parser.add_argument("--dry-run", action="store_true",
                        help=f"Process only first {DRY_RUN_LIMIT} ayahs and print results")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: Set OPENAI_API_KEY environment variable")
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    with open(args.input, "r", encoding="utf-8") as f:
        composites = json.load(f)
    print(f"Loaded {len(composites)} composites from {args.input}")

    # If resuming: load already-completed results from the output file
    results: list[dict] = []
    start_idx = args.start_from

    if args.dry_run:
        to_process = composites[:DRY_RUN_LIMIT]
        start_idx = 0
    else:
        # Carry over any already-augmented entries that precede start_idx
        if start_idx > 0 and os.path.exists(args.output):
            with open(args.output, "r", encoding="utf-8") as f:
                existing = json.load(f)
            results = existing[:start_idx]
            print(f"Resuming from index {start_idx}, loaded {len(results)} existing results")
        elif start_idx > 0:
            # No output file yet — still skip those indices but they'll be missing
            print(f"WARNING: --start-from={start_idx} but {args.output} not found. "
                  "Results before that index will be absent from output.")

        to_process = composites[start_idx:]

    total = len(to_process)
    print(f"Processing {total} ayahs with {args.workers} workers...")

    completed = 0
    # Map future → original index so we can maintain order
    index_map: dict = {}

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(augment_ayah, client, ayah): i
            for i, ayah in enumerate(to_process)
        }

        # Collect results in completion order, then sort later
        partial_results: dict[int, dict] = {}

        for future in as_completed(futures):
            i = futures[future]
            ayah_key = to_process[i]["ayah_key"]
            try:
                partial_results[i] = future.result()
                completed += 1
                print(f"  [{completed}/{total}] {ayah_key} done", flush=True)

                if args.dry_run:
                    print(f"    → {partial_results[i]['composite_text'].split(chr(10))[-1]}\n")
                elif completed % args.save_every == 0:
                    # Sort what we have so far and write
                    ordered = [partial_results[k] for k in sorted(partial_results)]
                    save_progress(args.output, results + ordered)
                    print(f"  Progress saved ({len(results) + len(ordered)} total)", flush=True)

            except Exception as e:
                print(f"  ERROR on {ayah_key}: {e}", flush=True)
                # Keep original on failure so output stays complete
                partial_results[i] = to_process[i]

    # Final ordered merge and save
    ordered_new = [partial_results[k] for k in sorted(partial_results)]
    final = results + ordered_new

    if args.dry_run:
        print(f"\nDry run complete — {len(final)} ayahs processed (not saved to disk)")
    else:
        save_progress(args.output, final)
        print(f"\nWrote {len(final)} augmented composites to {args.output}")


if __name__ == "__main__":
    main()
