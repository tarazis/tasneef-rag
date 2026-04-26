"""
Tasneef AI — Embedding Script
===============================
Reads composites.json and embeds each ayah's composite_text
using OpenAI text-embedding-3-small.

Outputs a JSON file ready for Pinecone upsert, with each entry containing:
  - id: ayah_key (e.g. "2:255")
  - values: 1536-dim embedding vector
  - metadata: surah_number, ayah_number, surah_name, theme_tags

Usage:
    export OPENAI_API_KEY=sk-...
    python embed_composites.py \
        --input composites.json \
        --output embeddings.json \
        --batch-size 2000

Requirements:
    pip install openai
"""

import argparse
import json
import os
import sys
import time

from openai import OpenAI

MODEL = "text-embedding-3-small"
DIMENSIONS = 1536
MAX_RETRIES = 5
BASE_DELAY = 2  # seconds, doubles on each retry


def embed_batch(client: OpenAI, texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts with retry logic for rate limits."""
    for attempt in range(MAX_RETRIES):
        try:
            response = client.embeddings.create(model=MODEL, input=texts)
            return [item.embedding for item in response.data]
        except Exception as e:
            error_str = str(e)
            if "rate_limit" in error_str.lower() or "429" in error_str:
                delay = BASE_DELAY * (2 ** attempt)
                print(f"  Rate limited, retrying in {delay}s (attempt {attempt + 1}/{MAX_RETRIES})")
                time.sleep(delay)
            else:
                raise
    raise RuntimeError(f"Failed after {MAX_RETRIES} retries")


def main():
    parser = argparse.ArgumentParser(description="Embed Quran composites with OpenAI")
    parser.add_argument("--input", required=True, help="Path to composites.json")
    parser.add_argument("--output", default="embeddings.json", help="Output path for embeddings")
    parser.add_argument("--batch-size", type=int, default=2000, help="Texts per API call (max 2048)")
    args = parser.parse_args()

    # Validate API key
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: Set OPENAI_API_KEY environment variable")
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    # Load composites
    with open(args.input, "r", encoding="utf-8") as f:
        composites = json.load(f)
    print(f"Loaded {len(composites)} composites")

    # Embed in batches
    all_vectors = []
    total = len(composites)

    for i in range(0, total, args.batch_size):
        batch = composites[i : i + args.batch_size]
        batch_texts = [c["composite_text"] for c in batch]
        batch_num = (i // args.batch_size) + 1
        total_batches = (total + args.batch_size - 1) // args.batch_size

        print(f"Embedding batch {batch_num}/{total_batches} ({len(batch_texts)} texts)...")
        start = time.time()
        embeddings = embed_batch(client, batch_texts)
        elapsed = time.time() - start
        print(f"  Done in {elapsed:.1f}s")

        # Pair each embedding with its metadata
        for comp, embedding in zip(batch, embeddings):
            all_vectors.append({
                "id": comp["ayah_key"],
                "values": embedding,
                "metadata": {
                    "surah_number": comp["surah_number"],
                    "ayah_number": comp["ayah_number"],
                    "surah_name": comp["surah_name"],
                    "theme_tags": comp.get("theme_tags", []),
                },
            })

    # Sanity checks
    print(f"\n--- Validation ---")
    print(f"  Total vectors: {len(all_vectors)}")

    sample = all_vectors[0]
    dim = len(sample["values"])
    print(f"  Dimensions: {dim}")
    if dim != DIMENSIONS:
        print(f"  WARNING: expected {DIMENSIONS} dimensions, got {dim}")

    # Verify all vectors have the same dimensionality
    bad_dims = [v["id"] for v in all_vectors if len(v["values"]) != DIMENSIONS]
    if bad_dims:
        print(f"  WARNING: {len(bad_dims)} vectors have wrong dimensions: {bad_dims[:5]}")
    else:
        print(f"  All vectors have correct {DIMENSIONS} dimensions")

    # Write output
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(all_vectors, f)

    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"\nWrote {len(all_vectors)} vectors to {args.output} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()