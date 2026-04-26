"""
Tasneef AI — Pinecone Upsert Script
=====================================
Reads embeddings.json and upserts all vectors to Pinecone.

Usage:
    export PINECONE_API_KEY=your-key-here
    python upsert_pinecone.py --input embeddings.json

Requirements:
    pip install pinecone
"""

import argparse
import json
import os
import sys
import time

from pinecone import Pinecone

INDEX_NAME = "tasneef-english"
BATCH_SIZE = 100  # Pinecone recommended upsert batch size


def main():
    parser = argparse.ArgumentParser(description="Upsert Quran embeddings to Pinecone")
    parser.add_argument("--input", required=True, help="Path to embeddings.json")
    args = parser.parse_args()

    # Validate API key
    api_key = os.environ.get("PINECONE_API_KEY")
    if not api_key:
        print("ERROR: Set PINECONE_API_KEY environment variable")
        sys.exit(1)

    # Load embeddings
    print("Loading embeddings...")
    with open(args.input, "r", encoding="utf-8") as f:
        vectors = json.load(f)
    print(f"  Loaded {len(vectors)} vectors")

    # Connect to Pinecone
    print(f"Connecting to Pinecone index '{INDEX_NAME}'...")
    pc = Pinecone(api_key=api_key)
    index = pc.Index(INDEX_NAME)

    # Check index stats before upsert
    stats = index.describe_index_stats()
    print(f"  Index has {stats.total_vector_count} vectors before upsert")

    # Upsert in batches
    total = len(vectors)
    total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE
    upserted = 0

    print(f"\nUpserting {total} vectors in batches of {BATCH_SIZE}...")
    start = time.time()

    for i in range(0, total, BATCH_SIZE):
        batch = vectors[i : i + BATCH_SIZE]
        batch_num = (i // BATCH_SIZE) + 1

        # Format for Pinecone: list of (id, values, metadata) tuples
        pinecone_batch = [
            (v["id"], v["values"], v["metadata"])
            for v in batch
        ]

        index.upsert(vectors=pinecone_batch)
        upserted += len(batch)

        if batch_num % 10 == 0 or batch_num == total_batches:
            print(f"  Batch {batch_num}/{total_batches} — {upserted}/{total} vectors upserted")

    elapsed = time.time() - start
    print(f"\nUpsert complete in {elapsed:.1f}s")

    # Verify
    stats = index.describe_index_stats()
    print(f"\n--- Validation ---")
    print(f"  Index now has {stats.total_vector_count} vectors")
    if stats.total_vector_count == total:
        print("  RESULT: PASS")
    else:
        print(f"  WARNING: expected {total}, got {stats.total_vector_count}")


if __name__ == "__main__":
    main()