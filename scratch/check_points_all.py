from vector_db import get_qdrant_client
from collections import Counter
import json, os

client = get_qdrant_client()
counts = Counter()
offset = None
while True:
    points, next_offset = client.scroll(
        collection_name='eval_corpus',
        limit=200,
        offset=offset,
        with_payload=['source_id', 'source']
    )
    for p in points:
        src = p.payload.get('source_id') or p.payload.get('source')
        if src:
            counts[src] += 1
    if next_offset is None:
        break
    offset = next_offset

manifest_dir = 'experiments/manifests'
manifest_docs = {}
for f in os.listdir(manifest_dir):
    if f.endswith('.json'):
        with open(os.path.join(manifest_dir, f)) as m:
            d = json.load(m)
            src_key = d['document_id'].replace('doc_', '')
            manifest_docs[src_key] = (d['document_id'], len(d.get('leaves', [])), bool(d.get('committed_tx_hash') or d.get('tx_hash')))

print(f"=== Qdrant collection: 'eval_corpus' ===")
for src in sorted(manifest_docs.keys()):
    cnt = counts.get(src, 0)
    doc_id, leaves, committed = manifest_docs[src]
    print(f"  {src:<35}: {cnt:>3} points in Qdrant | manifest leaves: {leaves:>3} | committed: {committed}")

print("--------------------------------------------------------------------------------")
print(f"Total points in eval_corpus: {sum(counts.values())}")
print(f"Total committed manifests: {len(manifest_docs)} (sum of leaves: {sum(m[1] for m in manifest_docs.values())})")
