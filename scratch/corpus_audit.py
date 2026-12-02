"""Audit: count points per source_id in eval_corpus and check committed manifests."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from qdrant_client import QdrantClient
from collections import Counter

client = QdrantClient(host="127.0.0.1", port=6333)

counts = Counter()
offset = None
while True:
    points, next_offset = client.scroll(
        collection_name="eval_corpus",
        limit=200,
        offset=offset,
        with_payload=["source_id", "source"],
        with_vectors=False,
    )
    for p in points:
        src = p.payload.get("source_id") or p.payload.get("source")
        if src:
            counts[src] += 1
    if next_offset is None:
        break
    offset = next_offset

manifest_dir = "experiments/manifests"
manifests = {}
for f in sorted(os.listdir(manifest_dir)):
    if f.endswith(".json"):
        with open(os.path.join(manifest_dir, f)) as m:
            d = json.load(m)
            src_key = d["document_id"].replace("doc_", "")
            committed = bool(d.get("committed_tx_hash") or d.get("tx_hash"))
            manifests[src_key] = {
                "document_id": d["document_id"],
                "leaves": len(d.get("leaves", [])),
                "committed": committed,
            }

all_sources = sorted(set(list(counts.keys()) + list(manifests.keys())))

print(f"{'source_id':<45} {'points':>6}  {'manifest':>8}  {'committed':>9}  {'leaves':>6}")
print("-" * 85)
for src in all_sources:
    pts = counts.get(src, 0)
    m = manifests.get(src)
    mani = "YES" if m else "NO"
    comm = str(m["committed"]) if m else "N/A"
    leaves = m["leaves"] if m else 0
    print(f"{src:<45} {pts:>6}  {mani:>8}  {comm:>9}  {leaves:>6}")

print("-" * 85)
print(f"Total points in eval_corpus: {sum(counts.values())}")
print(f"Total manifests: {len(manifests)}")
print(f"Total leaves across manifests: {sum(m['leaves'] for m in manifests.values())}")

# Spot-checks
for expected_src, expected_leaves in [
    ("alogliptin_metformin.pdf", 194),
    ("amiloride_hydrochlorothiazide.pdf", 65),
    ("furosemide.pdf", 53),
]:
    m = manifests.get(expected_src)
    actual = m["leaves"] if m else "MISSING"
    ok = "✓" if m and m["leaves"] == expected_leaves else "✗"
    print(f"{ok} {expected_src}: {actual} leaves (expected {expected_leaves})")
