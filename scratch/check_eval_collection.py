from vector_db import get_qdrant_client
from qdrant_client.models import Filter, FieldCondition, MatchValue

client = get_qdrant_client()
for s in ['alogliptin_metformin.pdf', 'amiloride_hydrochlorothiazide.pdf', 'furosemide.pdf']:
    f = Filter(must=[FieldCondition(key="source_id", match=MatchValue(value=s))])
    pts, _ = client.scroll('eval_corpus', scroll_filter=f, limit=10)
    print(s, 'count sample:', len(pts))
