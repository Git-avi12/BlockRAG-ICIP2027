import json, os, statistics

manifest_dir = "experiments/manifests"
manifests = [f for f in os.listdir(manifest_dir) if f.endswith(".json")]

chunk_counts = []
docs_info = []

for m in sorted(manifests):
    with open(os.path.join(manifest_dir, m)) as f:
        data = json.load(f)
    n = len(data.get("leaves", []))
    chunk_counts.append(n)
    docs_info.append((data["document_id"], n))

print(f"Total committed documents: {len(docs_info)}")
print(f"Total chunks: {sum(chunk_counts)}")
print(f"Min chunks: {min(chunk_counts)}")
print(f"Median chunks: {statistics.median(chunk_counts)}")
print(f"Max chunks: {max(chunk_counts)}")
