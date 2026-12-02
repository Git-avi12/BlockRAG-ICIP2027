import sys
import os
sys.path.insert(0, os.path.abspath("."))
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest_models

def list_and_modify(source_id: str | None = None, point_id: str | None = None, new_text: str | None = None):
    url = os.getenv("QDRANT_URL", "http://localhost:6333")
    client = QdrantClient(url=url)
    collection = "docs"

    if not client.collection_exists(collection):
        print(f"Collection '{collection}' does not exist.")
        return

    scroll_filter = None
    if source_id:
        scroll_filter = rest_models.Filter(
            should=[
                rest_models.FieldCondition(key="source_id", match=rest_models.MatchValue(value=source_id)),
                rest_models.FieldCondition(key="source", match=rest_models.MatchValue(value=source_id))
            ]
        )

    records, _ = client.scroll(
        collection_name=collection,
        scroll_filter=scroll_filter,
        limit=20,
        with_payload=True
    )

    print(f"\nFound {len(records)} point(s) in Qdrant collection '{collection}':")
    for idx, r in enumerate(records, 1):
        payload = getattr(r, "payload", None) or {}
        print(f"[{idx}] Point ID: {r.id}")
        print(f"     Source ID: {payload.get('source_id') or payload.get('source')}")
        print(f"     Child ID:  {payload.get('child_id')}")
        txt_snip = (payload.get('child_text') or '').encode('ascii', 'replace').decode('ascii')[:80]
        print(f"     Text:      '{txt_snip}...'")
        print("-" * 60)

    if point_id and new_text:
        target = next((r for r in records if str(r.id) == point_id), None)
        if not target:
            # Try setting payload directly on point_id
            payload_update = {"child_text": new_text}
            client.set_payload(collection_name=collection, payload=payload_update, points=[point_id])
            print(f"\n[SUCCESS] Updated point '{point_id}' payload text to: '{new_text}'")
        else:
            p = dict(target.payload)
            p["child_text"] = new_text
            client.set_payload(collection_name=collection, payload=p, points=[target.id])
            print(f"\n[SUCCESS] Updated point '{target.id}' payload text to: '{new_text}'")

if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else None
    pt = sys.argv[2] if len(sys.argv) > 2 else None
    txt = sys.argv[3] if len(sys.argv) > 3 else None
    list_and_modify(source_id=src, point_id=pt, new_text=txt)
