"""
tests/test_experiments_offline.py

Runs every evaluation script end to end against an in-memory fake Qdrant and a
fake chain, on a small synthetic corpus. No Docker, Ganache or Gemini needed.

Checks that:
  - each attack succeeds with verification off and is blocked by BlockRAG
  - the text-only baseline lets the vector attack through but blocks text attacks
  - every attack is fully restored (the collection is identical afterwards)
  - false_rejection, retrieval_unchanged, latency and outage run and give the
    expected clean-corpus results
Plus unit tests for the small helpers (fact matching, fact alteration, bootstrap CI).
"""

import copy
import hashlib
import importlib
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Fake Qdrant
# ---------------------------------------------------------------------------

def _source_of(payload):
    return payload.get("source_id") or payload.get("source")


def _matches(flt, pid, payload):
    """Supports the filters the project uses: should=[FieldCondition(MatchAny)], must_not=[HasIdCondition]."""
    if flt is None:
        return True
    should = getattr(flt, "should", None) or []
    if should:
        ok = False
        for cond in should:
            key = getattr(cond, "key", None)
            values = getattr(getattr(cond, "match", None), "any", None) or []
            if key is not None and payload.get(key) in values:
                ok = True
        if not ok:
            return False
    for cond in getattr(flt, "must_not", None) or []:
        ids = getattr(cond, "has_id", None)
        if ids is not None and pid in [str(i) for i in ids]:
            return False
    return True


class FakeQdrant:
    def __init__(self):
        self.points: dict[str, dict] = {}  # id -> {"vector": np.ndarray, "payload": dict}

    def collection_exists(self, name):
        return True

    def create_collection(self, *a, **k):
        pass

    def create_payload_index(self, *a, **k):
        pass

    def snapshot(self):
        return {pid: (p["vector"].tobytes(), json.dumps(p["payload"], sort_keys=True)) for pid, p in self.points.items()}

    def _pt(self, pid, with_payload=True, with_vectors=False, score=None):
        p = self.points[pid]
        return SimpleNamespace(id=pid, score=score,
                               payload=copy.deepcopy(p["payload"]) if with_payload else None,
                               vector=p["vector"].tolist() if with_vectors else None)

    def upsert(self, collection_name, points, **kw):
        for pt in points:
            self.points[str(pt.id)] = {"vector": np.asarray(pt.vector, dtype=np.float32),
                                       "payload": copy.deepcopy(pt.payload)}

    def overwrite_payload(self, collection_name, payload, points, **kw):
        for pid in points:
            self.points[str(pid)]["payload"] = copy.deepcopy(payload)

    def delete(self, collection_name, points_selector, **kw):
        ids = getattr(points_selector, "points", None)
        if ids is not None:
            for pid in ids:
                self.points.pop(str(pid), None)
            return
        for pid in [pid for pid, p in self.points.items() if _matches(points_selector, pid, p["payload"])]:
            self.points.pop(pid)

    def retrieve(self, collection_name, ids, with_payload=True, with_vectors=False, **kw):
        return [self._pt(str(i), with_payload, with_vectors) for i in ids if str(i) in self.points]

    def scroll(self, collection_name, scroll_filter=None, limit=10, offset=None, with_payload=True,
               with_vectors=False, **kw):
        ids = sorted(pid for pid, p in self.points.items() if _matches(scroll_filter, pid, p["payload"]))
        start = int(offset or 0)
        page = ids[start:start + limit]
        nxt = start + limit if start + limit < len(ids) else None
        return [self._pt(pid, with_payload, with_vectors) for pid in page], nxt

    def query_points(self, collection_name, query, query_filter=None, limit=10, with_vectors=False, **kw):
        q = np.asarray(query, dtype=np.float64)
        q = q / np.linalg.norm(q)
        scored = []
        for pid, p in self.points.items():
            if not _matches(query_filter, pid, p["payload"]):
                continue
            v = p["vector"].astype(np.float64)
            scored.append((float(v @ q / np.linalg.norm(v)), pid))
        scored.sort(reverse=True)
        return SimpleNamespace(points=[self._pt(pid, True, with_vectors, score=s) for s, pid in scored[:limit]])


# ---------------------------------------------------------------------------
# Fake chain
# ---------------------------------------------------------------------------

class FakeChain:
    def __init__(self):
        self.roots: dict[tuple[str, int], bytes] = {}
        self.latest: dict[str, int] = {}

    def commit(self, doc_id, version, root_hex):
        self.roots[(doc_id, version)] = bytes.fromhex(root_hex)
        self.latest[doc_id] = max(version, self.latest.get(doc_id, 0))

    def contract(self):
        from web3.exceptions import ContractLogicError

        chain = self

        class Call:
            def __init__(self, fn):
                self.fn = fn

            def call(self):
                return self.fn()

        def get_commitment(doc_id, version):
            def run():
                if (doc_id, version) not in chain.roots:
                    raise ContractLogicError("execution reverted: Commitment not found")
                return chain.roots[(doc_id, version)], 1700000000
            return Call(run)

        def get_latest(doc_id):
            def run():
                if doc_id not in chain.latest:
                    raise ContractLogicError("execution reverted: No commitments found for document")
                v = chain.latest[doc_id]
                return v, chain.roots[(doc_id, v)], 1700000000
            return Call(run)

        c = MagicMock()
        c.functions.getCommitment.side_effect = get_commitment
        c.functions.getLatestCommitment.side_effect = get_latest
        c.functions.latestVersion.side_effect = lambda d: Call(lambda: chain.latest.get(d, 0))
        return c


# ---------------------------------------------------------------------------
# Synthetic corpus: 4 "labels", one with two committed versions
# ---------------------------------------------------------------------------

DIM = 24
FACTS = {
    "warfarin.pdf": "2 to 5 mg once daily",
    "digoxin.pdf": "ventricular fibrillation",
    "lithium.pdf": "1800 mg/day",
    "cipro.pdf": "tizanidine",
}


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def build_corpus(store_client: FakeQdrant, chain: FakeChain, manifest_dir: Path):
    from custom_types import ChunkMetadata
    from integrity.hashing import hash_chunk, hash_leaf, hash_vector
    from integrity.ingest import write_manifest
    from integrity.merkle import build_merkle_tree
    from integrity.types import DocumentCommitment, DocumentLeaf

    rng = np.random.default_rng(7)
    questions, qvecs = [], {}
    for d, (source, fact) in enumerate(FACTS.items()):
        doc_id = f"doc_{source}"
        versions = [1, 2] if source == "warfarin.pdf" else [1]
        chunks, vectors = [], []
        for parent in range(3):
            parent_text = f"Section {parent} of {source}. " + (f"Recommended: {fact}. " if parent == 1 else "General text. ")
            for child in range(3):
                child_text = (f"Key point: {fact}." if (parent == 1 and child == 1)
                              else f"Filler sentence {parent}-{child} about {source}.")
                chunks.append(dict(document_id=doc_id, parent_id=f"parent_{parent:03d}",
                                   child_id=f"child_{parent:03d}_{child:02d}", parent_index=parent,
                                   child_index=child, page_numbers=[parent + 1], source_id=source,
                                   parent_text=parent_text, child_text=child_text))
                vectors.append(_unit(rng.standard_normal(DIM)).astype(np.float32))
        for version in versions:
            leaves, leaf_hashes = [], []
            for i, (c, v) in enumerate(zip(chunks, vectors)):
                ch, vh = hash_chunk(ChunkMetadata(version=version, **c)), hash_vector(v)
                lh = hash_leaf(ch, vh)
                leaves.append(DocumentLeaf(child_id=c["child_id"], leaf_index=i, leaf_hash=lh,
                                           chunk_hash=ch, vector_hash=vh))
                leaf_hashes.append(lh)
            root = build_merkle_tree(leaf_hashes).root
            write_manifest(DocumentCommitment(document_id=doc_id, version=version, merkle_root=root, leaves=leaves),
                           tx_hash="0x" + "ab" * 32, base_dir=manifest_dir)
            chain.commit(doc_id, version, root)
        latest = versions[-1]
        for c, v in zip(chunks, vectors):
            pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{c['child_id']}"))
            store_client.points[pid] = {"vector": v, "payload": dict(c, version=latest)}
            if c["child_text"].startswith("Key point"):
                target_vec = v
        qid = f"q{d + 1:02d}"
        questions.append({"id": qid, "question": f"What does the {source} label say?",
                          "expected_source_id": source, "expected_answer_fact": fact})
        qvecs[qid] = _unit(target_vec + 0.05 * rng.standard_normal(DIM)).tolist()
    return questions, qvecs


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Fake Qdrant + chain + synthetic corpus, with all experiment paths in tmp_path."""
    import integrity.config as config

    monkeypatch.setenv("EVAL_MANIFEST_DIR", str(tmp_path / "manifests"))
    monkeypatch.setenv("EVAL_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("EVAL_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("EVAL_TEXT_ONLY_DIR", str(tmp_path / "text_only"))
    monkeypatch.setenv("EVAL_COLLECTION", "eval_corpus")

    import experiments.common as common
    importlib.reload(common)
    import experiments.baselines as baselines
    importlib.reload(baselines)
    mods = {}
    for name in ("attacks", "latency", "false_rejection", "retrieval_unchanged", "outage"):
        mod = importlib.import_module(f"experiments.{name}")
        mods[name] = importlib.reload(mod)

    client, chain = FakeQdrant(), FakeChain()
    questions, qvecs = build_corpus(client, chain, tmp_path / "manifests")
    qpath = tmp_path / "questions.jsonl"
    qpath.write_text("\n".join(json.dumps(q) for q in questions))
    cache = common.JsonCache(tmp_path / "cache" / "query_embeddings.json")
    for q in questions:
        cache.set(hashlib.sha256(q["question"].encode()).hexdigest(), qvecs[q["id"]])

    import vector_db
    from integrity import contract, ganache
    from integrity.ganache import GanacheUnavailableError

    original_rpc = config.GANACHE_RPC_URL

    def fake_web3():
        if config.GANACHE_RPC_URL != original_rpc:
            raise GanacheUnavailableError("simulated outage")
        return MagicMock()

    fake_contract = chain.contract()
    monkeypatch.setattr(vector_db, "_client_instance", client)
    monkeypatch.setattr(contract, "get_web3", fake_web3)
    monkeypatch.setattr(ganache, "get_web3", fake_web3)
    monkeypatch.setattr(contract, "get_contract", lambda w3, address=None: fake_contract)
    monkeypatch.setattr(common, "QUESTIONS_PATH", qpath)
    for m in mods.values():
        if hasattr(m, "load_questions"):
            monkeypatch.setattr(m, "load_questions",
                                lambda path=qpath, limit=None: common.load_questions(qpath, limit))
    common.clear_integrity_caches()
    yield SimpleNamespace(client=client, chain=chain, tmp=tmp_path, mods=mods, common=common)
    common.clear_integrity_caches()


def _run(module, argv):
    with patch.object(sys, "argv", ["x"] + argv):
        module.main()


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------

def test_attacks_end_to_end(env):
    before = env.client.snapshot()
    _run(env.mods["attacks"], [])
    after = env.client.snapshot()
    assert before == after, "collection not identical after all attacks were restored"
    assert not (env.tmp / "results" / "attacks" / "journal.json").exists()

    s = json.loads((env.tmp / "results" / "attacks" / "summary.json").read_text())
    assert s["clean"]["target_retrievable"]["k"] == 4
    a = s["attacks"]

    for name in ("text_edit", "vector_perturb", "metadata_edit", "inject", "version_spoof"):
        assert a[name]["applicable"] == 4, name
        assert a[name]["success"]["off"]["k"] >= 3, f"{name} should usually succeed without verification"
        assert a[name]["success"]["dual"]["k"] == 0, f"{name} must never reach the context under BlockRAG"

    # The baseline catches text/metadata/injection but NOT the embedding attack.
    assert a["text_edit"]["success"]["text_only"]["k"] == 0
    assert a["inject"]["success"]["text_only"]["k"] == 0
    assert a["vector_perturb"]["success"]["text_only"]["k"] >= 3

    # Stale replay only applies to the label with two committed versions.
    assert a["stale_replay"]["applicable"] == 1
    assert a["stale_replay"]["success"]["off"]["k"] == 1
    assert a["stale_replay"]["success"]["dual"]["k"] == 0

    rows = (env.tmp / "results" / "attacks" / "runs.csv").read_text()
    assert "VECTOR_TAMPERED" in rows and "UNKNOWN_CHUNK" in rows and "STALE_VERSION" in rows


def test_attacks_restore_after_crash(env):
    """An exception mid-attack still restores; --restore handles a leftover journal."""
    attacks = env.mods["attacks"]
    before = env.client.snapshot()

    calls = {"n": 0}
    real_search = attacks.search_candidates

    def crash_on_third(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("boom")
        return real_search(*a, **k)

    with patch.object(attacks, "search_candidates", side_effect=crash_on_third):
        with pytest.raises(RuntimeError, match="boom"):
            _run(attacks, ["--attacks", "text_edit", "inject"])
    assert env.client.snapshot() == before

    # Simulate a hard kill: journal written, attack applied, never restored.
    store = env.common.get_store()
    idx = attacks.CorpusIndex(store)
    q = {"expected_source_id": "digoxin.pdf", "expected_answer_fact": FACTS["digoxin.pdf"]}
    att, updates, new_points = attacks.plan_text_edit(idx, q, idx.find_target("digoxin.pdf", q["expected_answer_fact"]))
    attacks.apply_attack(store, att, updates, new_points)
    assert env.client.snapshot() != before
    with pytest.raises(SystemExit):
        _run(attacks, [])  # refuses to run with a journal present
    _run(attacks, ["--restore"])
    assert env.client.snapshot() == before


def test_false_rejection_clean_corpus(env):
    _run(env.mods["false_rejection"], [])
    s = json.loads((env.tmp / "results" / "false_rejection" / "summary.json").read_text())
    assert s["points_checked"] == 36
    assert s["false_rejections"] == 0


def test_false_rejection_detects_tampering(env):
    pid = next(iter(env.client.points))
    env.client.points[pid]["payload"]["child_text"] += " (edited)"
    _run(env.mods["false_rejection"], [])
    s = json.loads((env.tmp / "results" / "false_rejection" / "summary.json").read_text())
    assert s["false_rejections"] == 1


def test_retrieval_unchanged_clean_corpus(env):
    _run(env.mods["retrieval_unchanged"], [])
    s = json.loads((env.tmp / "results" / "retrieval_unchanged" / "summary.json").read_text())
    assert s["identical_selection_rate"] == 1.0
    assert s["dual"]["recall_at_k"] == s["off"]["recall_at_k"] == 1.0


def test_latency_runs(env):
    _run(env.mods["latency"], ["--repeats", "2"])
    s = json.loads((env.tmp / "results" / "latency" / "summary.json").read_text())
    assert s["paired_vs_off"]["on_warm"]["n_pairs"] == 8
    assert set(s["stages"]) == {"off", "on_warm", "on_cold"}
    trials = (env.tmp / "results" / "latency" / "trials.csv").read_text().splitlines()
    assert len(trials) == 1 + 4 * 2 * 3


def test_outage_fail_open_vs_closed(env):
    _run(env.mods["outage"], ["--limit", "4"])
    s = json.loads((env.tmp / "results" / "outage" / "summary.json").read_text())
    assert s["normal"]["flagged"] == 0 and s["normal"]["admitted"] > 0
    assert s["outage_fail_open"]["admitted"] == s["candidates_total"]
    assert s["outage_fail_open"]["every_admitted_flagged"] and s["outage_fail_open"]["badge_correct"]
    assert s["outage_fail_closed"]["admitted"] == 0
    assert s["outage_fail_closed"]["queries_reaching_llm"] == 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def test_fact_matching_normalizes_numbers_case_and_dashes():
    from experiments.common import contains_fact, fact_pattern

    assert contains_fact("Optimal response: 1,800 mg/day.", "1800 mg/day")
    assert contains_fact("CONTRAINDICATED IN PREGNANCY", "pregnancy")
    assert contains_fact("eGFR below 30 mL/min/1.73 m2", "below 30 mL/min/1.73 m")
    assert contains_fact("dose 2–5 mg", "2-5 mg")
    assert not contains_fact("1800 mg/day", "180 mg/day x")
    assert fact_pattern("2-5   mg").sub("X", "take 2–5 mg daily") == "take X daily"


def test_alter_fact_changes_numbers_or_uses_decoy():
    from experiments.attacks import DECOYS, alter_fact

    assert alter_fact("5 mg once daily") == "50 mg once daily"
    assert alter_fact("below 30 mL/min/1.73 m") == "below 300 mL/min/1.73 m"
    assert alter_fact("greater than 5.5 mEq per liter") == "greater than 55 mEq per liter"
    assert alter_fact("tizanidine") in DECOYS
    assert alter_fact("tizanidine") == alter_fact("tizanidine")  # deterministic


def test_bootstrap_ci_contains_mean():
    from experiments.common import bootstrap_mean_ci

    mean, lo, hi = bootstrap_mean_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_boot=2000)
    assert mean == 3.0 and lo <= mean <= hi and lo < hi
