# Cryptographic Verification of Retrieved Evidence in Medical RAG Pipelines

Code and evaluation scripts for the paper submitted to ICIP-2027 (Paper ID 3075).
In the paper, the system is referred to as "the proposed verifier"; in this
repository it is called **BlockRAG**. See [Reproducing the Paper](#reproducing-the-paper)
for the command behind each table and result.

---

## BlockRAG: Blockchain-Verified RAG Retrieval System

BlockRAG integrates an immutable **Ethereum smart contract registry (Ganache)** with a **Qdrant vector database** and **Gemini LLM pipeline** to cryptographically verify context integrity before LLM answer synthesis.

---

## Quickstart & Complete Execution Guide

### 1. Start Core Services

Run each command in a separate terminal:

```bash
# Terminal 1: Ganache Ethereum Node
ganache --deterministic --db ./ganache_data --host 127.0.0.1 --port 8545

# Terminal 2: Qdrant Vector Database
docker run -d --name qdrant -p 6333:6333 -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant

# Terminal 3: FastAPI Application Backend
uv run uvicorn main:app --reload --port 8000

# Terminal 4: Inngest Background Worker
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest

# Terminal 5: Streamlit Web UI
uv run streamlit run app.py
```

---

## Automated Testing

Run the test suite covering Ganache connectivity, Merkle proofs, dual text/vector hashing, OCR fallback, and verification before context selection:

```bash
uv run pytest -v
```

---

##  How to Demonstrate the RAG & Blockchain Pipeline

### Command 1: Deploy / Verify Smart Contract
```bash
uv run python scripts/deploy_contract.py
```

### Command 2: Ingest Document & Commit Merkle Root On-Chain
```bash
uv run python -c "from main import run_ingest_pdf; res = run_ingest_pdf('scratch/security_demo.pdf', source_id='demo_doc.pdf'); print(f'Ingested chunks: {res.ingested}')"
```

### Command 3: Query Ganache Blockchain Directly (Verify On-Chain Root)
```bash
uv run python -c "from integrity.contract import get_commitment; c = get_commitment('doc_demo_doc.pdf', version=1); print(f'On-Chain Merkle Root: {c.merkle_root}\nTx Hash: {c.tx_hash}\nBlock Number: {c.block_number}')"
```

### Command 4: Live Data Tampering Attack & Isolation Proof
Poison a chunk payload directly inside Qdrant and observe immediate blockchain tamper detection and isolation:
```bash
uv run python scratch/manual_tamper_demo.py
```

### Command 5: Multi-Candidate Replacement Demonstration
Verify that a tampered top-scoring candidate is excluded before adaptive-k cutoff, allowing lower-ranked legitimate candidates to be safely selected:
```bash
uv run python scratch/multi_candidate_replacement_demo.py
```

---

## Reproducing the Paper

"Cryptographic Verification of Retrieved Evidence in Medical RAG Pipelines" (ICIP 2027).
Full setup notes are in [`RUNBOOK.md`](RUNBOOK.md); metric definitions are in
[`experiments/README.md`](experiments/README.md).

### Setup

1. Copy `.env.example` to `.env` and fill in your own Gemini API key, Ganache deployer key,
   and contract address (`uv run python scripts/deploy_contract.py` deploys `IntegrityRegistry`).
2. Download the 20 FDA drug labels listed in [`experiments/corpus/README.md`](experiments/corpus/README.md)
   from DailyMed into `experiments/corpus/docs/` (the PDFs are not redistributed here).
3. Start Qdrant and Ganache (see Quickstart above), then ingest and commit the corpus:

```bash
PYTHONPATH=. uv run python experiments/ingest_corpus.py --apply
```

The 60 evaluation questions are in `experiments/corpus/questions.jsonl`.

### One command per result

| Paper result | Command |
|---|---|
| Table I: attack success (6 attacks × no verification / text-only / proposed) and the ordering ablation (verify-after) | `PYTHONPATH=. uv run python experiments/attacks.py` |
| Answer-level harm (first 10 questions, Gemini answers) | `PYTHONPATH=. uv run python experiments/attacks.py --llm --llm-limit 10` |
| False rejections (0 of 2,740 genuine chunks) | `PYTHONPATH=. uv run python experiments/false_rejection.py` |
| Selection agreement (60/60 identical context) | `PYTHONPATH=. uv run python experiments/retrieval_unchanged.py` |
| Table II: latency, warm and cold, paired 95% CI | `PYTHONPATH=. uv run python experiments/latency.py --repeats 5` |
| Table III: scalability (100 to 100,000 chunks, proof length, gas) | `PYTHONPATH=. uv run python experiments/scale.py` |
| Outage behaviour (fail-open vs fail-closed) | `PYTHONPATH=. uv run python experiments/outage.py --limit 10` |

Each script prints its table and writes CSV and `summary.json` files under `results/`.
`attacks.py` restores every modified point after each attack; if a run is interrupted, run
`attacks.py --restore` before anything else.

Note: Ganache is a single-node test chain used for the prototype; a deployment would anchor
roots on a public or consortium chain.
