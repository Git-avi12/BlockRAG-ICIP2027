from vector_db import get_qdrant_client
client = get_qdrant_client()
for c in client.get_collections().collections:
    info = client.get_collection(c.name)
    print(f"Collection: {c.name}, points: {info.points_count}")
