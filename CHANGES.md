# Changes, 27 November 2026

Code for every remaining step of the revision plan, plus fixes found while
writing it. How to run everything: `RUNBOOK.md`. What each experiment measures:
`experiments/README.md`.

## Part 1: fixes

## What was wrong
1. **Committed labels lost their points.** `run_ingest_pdf` deleted a document's
   Qdrant points *before* embedding. When embedding then hit the 429 rate limit,
   the old points were gone and nothing replaced them.
2. **Chain errors looked like "not committed".** `is_already_committed` in
   `experiments/ingest_corpus.py` swallowed chain errors and returned False, so
   when Ganache was unreachable (e.g. from Antigravity's sandbox) committed
   labels were queued for re-ingestion, which then triggered bug 1.
   Together these explain alogliptin_metformin, amiloride_hydrochlorothiazide
   and furosemide having 0 points.
3. **Every query re-read the whole manifest from disk.** The verifier loaded the
   manifest JSON before checking its cross-query cache, so the cache only saved
   the tree build. At 100,000 chunks that is a 33 MB file read per query.
4. **Scale benchmark** skipped the latest-version chain read a real query makes,
   used single runs, and crashed if a confirmation time rounded to 0.

## What changed
| File | Change |
|---|---|
| `main.py` | `run_ingest_pdf`: embed all chunks → upsert → only then delete points the new version no longer has. Inngest path: stale-point deletion moved after all batches. |
| `vector_db.py` | New `delete_stale_points(source_id, keep_ids, document_id)`. |
| `experiments/ingest_corpus.py` | Chain errors raise `ChainCheckError` and abort the run before any change. Every manifest with a commit transaction is protected from clean-up (PDF present or not). Latest manifest chosen numerically (v10 > v2). **Dry run is now the default; `--apply` is needed to ingest or delete.** |
| `integrity/verifier.py` | Cross-query cache checked before reading the manifest file (key includes file mtime, so edited manifests are still reloaded). |
| `experiments/scale.py` | Cold/warm measured through `verify_and_filter_candidates` (real query path, both chain reads), median of 5 repeats, with a per-part breakdown (hashing, proof, chain reads). |
| `tests/test_safe_reingest.py` | 8 new tests for bugs 1 and 2. |
| `tests/test_retrieval_verifier.py` | 1 new test for bug 3 (fails on the old code, passes on the fix). |

## Part 2: new experiments (Steps 8-14)
| File | Step | What it does |
|---|---|---|
| `experiments/common.py` | all | Shared settings, cached query embeddings, retrieval under each mode, fact matching, results writing |
| `experiments/latency.py` | 8 | Off / warm / cold, per-stage timing, paired difference with bootstrap 95% CI |
| `experiments/attacks.py` | 9 + 10 | Six attacks x three modes (off, text-only, BlockRAG), journaled restore, optional cached LLM answers |
| `experiments/baselines.py` | 10 | Text-only baseline: same rules, embedding not hashed |
| `experiments/false_rejection.py` | 11 | Every stored point re-verified; expect 0 rejections |
| `experiments/retrieval_unchanged.py` | 11 | Off vs BlockRAG selection, recall@k, fact in context |
| `experiments/outage.py` | 13 | Simulated chain outage, fail-open vs fail-closed |
| `experiments/scale.py` | 12 | (from Part 1) |

Supporting changes:
- `main.py`: `build_answer_prompt()` shared by the app and the experiments (identical prompt).
- `vector_db.py`: search candidates carry `point_id`; selection reports `selected_keys` and
  `selected_point_ids` (which chunks reached the LLM).
- `read.yaml`: Inngest URL fixed (`/api/inngest`); commitment demo prints fields that exist.
- `.gitignore`: experiment caches and regenerated manifests.

## Tests
- `tests/test_safe_reingest.py` (8): re-ingest ordering, chain-error abort, protected manifests, dry-run default.
- `tests/test_experiments_offline.py` (10): every experiment end to end on a fake Qdrant + fake chain,
  including full restore after attacks and after a simulated crash.
- `tests/test_retrieval_verifier.py`: +1 (manifest not re-read across queries); three existing tests no
  longer call Gemini or need Ganache (query embedding and web3 mocked); the fail-open test uses a real
  temporary manifest instead of mocking `load_manifest`, which the verifier no longer calls.

Expected on your machine with Qdrant and Ganache running: **81 passed**.
