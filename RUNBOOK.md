# BlockRAG runbook: setup and experiments

Run everything in your own terminal (not an agent sandbox: the sandbox could not
reach Qdrant/Ganache reliably, which is what caused the lost-points incident).

## 0. Put the new code in place

This zip contains code only. Unzip it **over your existing `RAG_Proto` folder**
so these stay where they are (they are not in the zip on purpose):

- `.env` (API key, deployer key, contract address)
- `.venv/`, `qdrant_storage/`, `ganache_data/`
- `experiments/corpus/docs/` (the 20 PDFs)

Then commit:

```bash
git add -A
git commit -m "Experiments for revised evaluation; safe re-ingest; verifier cache fix"
```

No new packages are needed (`uv sync` only if `uv` asks).

## 1. Start services

```bash
docker start qdrant                       # or the docker run command in read.yaml
curl -s http://localhost:6333/readyz      # -> all shards are ready
ganache --deterministic --db ./ganache_data --host 127.0.0.1 --port 8545   # separate terminal
```

## 2. Tests (about a minute)

```bash
PYTHONPATH= uv run pytest -q
```

Expected: **81 passed, 0 skipped**. If anything is skipped, a service is not
reachable; if anything fails, send the failure text.

Note: `tests/test_ingest_integrity.py::test_8_...` ingests a small PDF for real,
so it makes a few Gemini embedding calls each time the suite runs.

## 3. Finish the corpus (needs embedding quota, ~1,500 calls)

```bash
PYTHONPATH=. uv run python experiments/ingest_corpus.py            # audit only, changes nothing
```

Expected: 8 skipped (committed), 12 to ingest (3 with 0 points + 9 never
ingested), nothing to delete. Then:

```bash
PYTHONPATH=. uv run python experiments/ingest_corpus.py --apply
```

If it stops on the rate limit it says how many remain; run the same command
again after the quota resets. Already-committed labels are skipped and nothing
is ever deleted for them.

**Do not run the experiments below until all 20 labels are committed**
(the audit should report 20 skipped, 0 to ingest).

## 4. Experiments (in this order)

```bash
PYTHONPATH=. uv run python experiments/false_rejection.py        # expect 0 false rejections
PYTHONPATH=. uv run python experiments/retrieval_unchanged.py    # embeds the 60 questions once
PYTHONPATH=. uv run python experiments/attacks.py                # main result, ~10-20 min
PYTHONPATH=. uv run python experiments/latency.py --repeats 5
PYTHONPATH=. uv run python experiments/outage.py --limit 10
PYTHONPATH=. uv run python experiments/scale.py                  # a few minutes
```

Optional, uses Gemini answers (cached):

```bash
PYTHONPATH=. uv run python experiments/attacks.py --llm --llm-limit 10
```

If `attacks.py` is ever interrupted (Ctrl+C, crash, power cut):

```bash
PYTHONPATH=. uv run python experiments/attacks.py --restore
PYTHONPATH=. uv run python experiments/false_rejection.py        # confirm 0 false rejections again
```

`attacks.py` refuses to start while an unrestored journal exists.

## 5. What to send back for the paper

The printed table of each script, or the `results/*/summary.json` files.
Everything is also in `results/` as CSV.

See `experiments/README.md` for what each experiment measures and the exact
definitions to use in the paper.
