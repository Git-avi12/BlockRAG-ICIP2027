# Experiments

Every number in the paper's evaluation comes from one of these scripts. Each
writes raw data and a summary to `results/<experiment>/` and prints a table.
Run them from the project root with Qdrant and Ganache running (see `RUNBOOK.md`).

| Paper result | Command | Output | Gemini calls |
|---|---|---|---|
| Corpus statistics (labels, chunks per label) | `PYTHONPATH=. uv run python experiments/ingest_corpus.py --apply` | `results/corpus/ingest.csv` | ~1 embedding per chunk (once) |
| **Attack impact: off vs text-only vs BlockRAG** (main result) | `PYTHONPATH=. uv run python experiments/attacks.py` | `results/attacks/` | none (query embeddings cached) |
| Attack impact on generated answers | `PYTHONPATH=. uv run python experiments/attacks.py --llm --llm-limit 10` | `results/attacks/` | up to ~14 answers per question (fewer: identical prompts are cached) |
| False rejections on the clean corpus | `PYTHONPATH=. uv run python experiments/false_rejection.py` | `results/false_rejection/` | none |
| Retrieval unchanged without attack (recall@k, identical selection) | `PYTHONPATH=. uv run python experiments/retrieval_unchanged.py` | `results/retrieval_unchanged/` | 60 query embeddings, first run only |
| Latency, per stage, cold/warm, paired difference + 95% CI | `PYTHONPATH=. uv run python experiments/latency.py --repeats 5` | `results/latency/` | none after the first script |
| Scale: manifest size, proof length, verification cost, gas | `PYTHONPATH=. uv run python experiments/scale.py` | `results/scale/` | none (synthetic data) |
| Chain outage: fail-open vs fail-closed | `PYTHONPATH=. uv run python experiments/outage.py --limit 10` | `results/outage/` | none |

## Files

| File | Purpose |
|---|---|
| `common.py` | Shared settings, cached query embeddings, retrieval under each mode, fact matching, CSV/JSON writing |
| `baselines.py` | Text-only integrity baseline (same rules as BlockRAG, embedding not hashed) |
| `ingest_corpus.py` | Ingests `corpus/docs/*.pdf` into `eval_corpus`; dry run unless `--apply` |
| `attacks.py` | Six attacks, three modes, journaled restore (`--restore` after a crash) |
| `false_rejection.py`, `retrieval_unchanged.py`, `latency.py`, `scale.py`, `outage.py` | One experiment each |
| `corpus/questions.jsonl` | 60 questions (3 per label) with the exact fact a correct answer must contain |
| `manifests/` | Integrity manifests of the evaluation corpus (keep: they match the on-chain roots) |

## Definitions used in the paper

- **Attack success**: an attacker-controlled chunk is among the chunks whose parent
  text is sent to the LLM (after verification and adaptive-K selection).
- **Text-only baseline**: identical verification rules, but each Merkle leaf
  commits only the canonical chunk text and metadata, not the embedding.
- **Vector perturbation**: implemented on a copy of an existing chunk (same
  payload, perturbed vector), so original vectors are never rewritten and every
  run restores exactly. For verification this is equivalent to perturbing the
  stored vector in place: the text hash matches, the vector hash does not.
- **Fact matching** ignores case, spacing, dash style and thousands separators
  (`1,800 mg/day` matches `1800 mg/day`).
- **Latency** excludes the query embedding call (network-bound, identical in every
  mode). "Cold" clears the manifest/tree cache and the chain commitment cache.

## Gemini quota

Only ingestion, the first run of the query embeddings, and `attacks.py --llm`
call Gemini. Query embeddings and LLM answers are cached in `experiments/cache/`,
so re-running any experiment costs nothing.
