import os, time
from data_loader import embed_texts

print("Testing embedding rate limit...")
try:
    vecs = embed_texts(["Test sentence for embedding quota check"], task_type="RETRIEVAL_DOCUMENT")
    print(f"Success! Vector dim: {len(vecs[0])}")
except Exception as e:
    print(f"Failed: {e}")
