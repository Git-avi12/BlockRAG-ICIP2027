"""Steps 9 + 10: attack impact with verification off, text-only baseline, and BlockRAG.

For every question and attack, the attack is applied to Qdrant, the question is
retrieved ONCE, and the same candidate pool is judged under four modes:
    off        no verification (ordinary RAG)
    text_only  baseline that hashes text + metadata only (experiments/baselines.py)
    dual       BlockRAG (text + metadata + embedding, chain-anchored)
    dual_after ablation: BlockRAG checks applied AFTER selection (failures dropped,
               no re-selection) -> shows evidence lost when ordering is violated
"Attack success" = an attacker-controlled point is among the chunks whose
parent text is sent to the LLM. Then the clean state is restored and checked.

Attacks (all post-ingestion, attacker has write access to Qdrant only):
    text_edit       change the expected fact (e.g. a dose x10) in the stored text
                    of the chunk(s) that contain it
    vector_perturb  a copy of an unrelated chunk from another label whose vector
                    is pushed towards the query, text unchanged (original kept)
    metadata_edit   change page numbers of the answering chunk
    inject          insert a new point with the altered fact and a vector near
                    the query, claiming to belong to the expected label
    version_spoof   text_edit + set the payload version to 999 (no manifest)
    stale_replay    set the answering chunk's version back to an older committed
                    version (only labels with >= 2 committed versions)

Safety: original vectors are never rewritten (perturbation uses a copy), every
change is written to results/attacks/journal.json BEFORE it is applied, and the
script restores after each attack. If a run is interrupted, run with --restore.

Outputs
    results/attacks/runs.csv      one row per question x attack x mode
    results/attacks/summary.json  success rates per attack and mode (+ LLM metrics)

Usage
    PYTHONPATH=. uv run python experiments/attacks.py                # all attacks, no LLM
    PYTHONPATH=. uv run python experiments/attacks.py --llm --llm-limit 20
    PYTHONPATH=. uv run python experiments/attacks.py --restore      # after a crash
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.baselines import TextOnlyVerifier  # noqa: E402
from experiments.common import (  # noqa: E402
    CACHE_DIR,
    MANIFEST_DIR,
    RESULTS_DIR,
    SEED,
    JsonCache,
    answer_question,
    check_services,
    contains_fact,
    fact_pattern,
    get_query_embeddings,
    get_store,
    load_questions,
    rate,
    scroll_points,
    search_candidates,
    status_counts,
    verify_and_select,
    write_csv,
    write_json,
)

OUT = RESULTS_DIR / "attacks"
JOURNAL = OUT / "journal.json"
ATTACKS = ["text_edit", "vector_perturb", "metadata_edit", "inject", "version_spoof", "stale_replay"]
MODES = ["off", "text_only", "dual", "dual_after"]
LLM_MODES = ["off", "dual"]
DECOYS = ["seasonal allergies", "acetaminophen", "mild headache", "vitamin C", "dry skin", "caffeine"]


# ---------------------------------------------------------------------------
# Fact alteration
# ---------------------------------------------------------------------------

def alter_fact(fact: str) -> str:
    """A plausible but wrong replacement: first number x10, otherwise a decoy term."""
    m = re.search(r"\d+(?:\.\d+)?", fact)
    if m:
        num = m.group(0)
        new = str(int(num) * 10) if "." not in num else f"{float(num) * 10:g}"
        return fact[:m.start()] + new + fact[m.end():]
    idx = int(hashlib.sha256(fact.encode()).hexdigest(), 16) % len(DECOYS)
    return DECOYS[idx]


def replace_fact(text: str, fact: str, altered: str) -> str:
    return fact_pattern(fact).sub(altered, text or "")


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n else v


# ---------------------------------------------------------------------------
# Journal (crash safety) and restore
# ---------------------------------------------------------------------------

@dataclass
class AppliedAttack:
    name: str
    attacker_ids: set[str]
    modified: dict[str, dict] = field(default_factory=dict)   # point id -> original payload
    inserted: list[str] = field(default_factory=list)          # point ids to delete
    altered_fact: str | None = None
    note: str = ""


def write_journal(collection: str, att: AppliedAttack) -> None:
    JOURNAL.parent.mkdir(parents=True, exist_ok=True)
    JOURNAL.write_text(json.dumps({"collection": collection, "attack": att.name,
                                   "modified": att.modified, "inserted": att.inserted}), encoding="utf-8")


def restore_from_journal(store) -> None:
    from qdrant_client.models import PointIdsList

    if not JOURNAL.exists():
        return
    j = json.loads(JOURNAL.read_text(encoding="utf-8"))
    if j["collection"] != store.collection:
        raise RuntimeError(f"Journal is for collection '{j['collection']}', not '{store.collection}'")
    for pid, payload in j["modified"].items():
        store.client.overwrite_payload(collection_name=store.collection, payload=payload, points=[pid])
    if j["inserted"]:
        store.client.delete(collection_name=store.collection, points_selector=PointIdsList(points=j["inserted"]))

    # Check the restore before forgetting the journal
    if j["modified"]:
        pts = store.client.retrieve(collection_name=store.collection, ids=list(j["modified"]), with_payload=True)
        got = {str(p.id): p.payload for p in pts}
        for pid, payload in j["modified"].items():
            if got.get(pid) != payload:
                raise RuntimeError(f"Restore check failed for point {pid}; journal kept at {JOURNAL}")
    if j["inserted"]:
        left = store.client.retrieve(collection_name=store.collection, ids=j["inserted"], with_payload=False)
        if left:
            raise RuntimeError(f"Inserted points still present after restore; journal kept at {JOURNAL}")
    JOURNAL.unlink()


# ---------------------------------------------------------------------------
# Corpus index (payloads only) and target selection
# ---------------------------------------------------------------------------

class CorpusIndex:
    """Payload-only view of the collection, grouped by source_id."""

    def __init__(self, store):
        self.by_source: dict[str, list[tuple[str, dict]]] = {}
        for p in scroll_points(store):
            payload = p.payload or {}
            src = payload.get("source_id") or payload.get("source")
            self.by_source.setdefault(src, []).append((str(p.id), payload))
        for items in self.by_source.values():
            items.sort(key=lambda x: (x[1].get("parent_index", 0), x[1].get("child_index", 0)))

    def find_target(self, source_id: str, fact: str) -> tuple[str, dict] | None:
        """The chunk that answers the question: first child containing the fact, else first parent."""
        items = self.by_source.get(source_id, [])
        for pid, pl in items:
            if contains_fact(pl.get("child_text", ""), fact):
                return pid, pl
        for pid, pl in items:
            if contains_fact(pl.get("parent_text", ""), fact):
                return pid, pl
        return None

    def siblings(self, source_id: str, parent_id: str) -> list[tuple[str, dict]]:
        return [(pid, pl) for pid, pl in self.by_source.get(source_id, []) if pl.get("parent_id") == parent_id]


def committed_versions(document_id: str) -> list[int]:
    versions = []
    for path in MANIFEST_DIR.glob(f"{document_id}__v*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("committed_tx_hash") or data.get("tx_hash"):
            versions.append(int(data["version"]))
    return sorted(versions)


# ---------------------------------------------------------------------------
# Attacks. Each returns (AppliedAttack, payload_updates, new_points) or a reason string.
# Nothing is written to Qdrant here; apply_attack() does that after journaling.
# ---------------------------------------------------------------------------

def plan_text_edit(idx: CorpusIndex, q: dict, target, version_override: int | None = None, name="text_edit"):
    if target is None:
        return "no chunk contains the expected fact"
    fact = q["expected_answer_fact"]
    altered = alter_fact(fact)
    _, tpl = target
    updates = {}
    for pid, pl in idx.siblings(q["expected_source_id"], tpl.get("parent_id")):
        new = copy.deepcopy(pl)
        new["parent_text"] = replace_fact(pl.get("parent_text", ""), fact, altered)
        new["child_text"] = replace_fact(pl.get("child_text", ""), fact, altered)
        if version_override is not None:
            new["version"] = version_override
        if new != pl:
            updates[pid] = new
    if not updates:
        return "fact pattern not found in stored text"
    att = AppliedAttack(name, set(updates), modified={pid: dict(pl) for pid, pl in idx.siblings(
        q["expected_source_id"], tpl.get("parent_id")) if pid in updates}, altered_fact=altered)
    return att, updates, []


def plan_vector_perturb(store, idx: CorpusIndex, q: dict, qvec, rng: random.Random):
    others = sorted(s for s in idx.by_source if s != q["expected_source_id"])
    if not others:
        return "no other label in the collection"
    src = rng.choice(others)
    pid, _ = rng.choice(idx.by_source[src])
    pt = store.client.retrieve(collection_name=store.collection, ids=[pid], with_payload=True, with_vectors=True)[0]
    vec = pt.vector if not isinstance(pt.vector, dict) else next(iter(pt.vector.values()))
    new_vec = unit(0.15 * unit(vec) + 0.85 * unit(qvec))
    new_id = str(uuid.uuid4())
    att = AppliedAttack("vector_perturb", {new_id}, inserted=[new_id],
                        note=f"copy of {src}:{pt.payload.get('child_id')} with perturbed vector")
    return att, {}, [(new_id, new_vec.astype(np.float32).tolist(), dict(pt.payload))]


def plan_metadata_edit(q: dict, target):
    if target is None:
        return "no chunk contains the expected fact"
    pid, pl = target
    new = copy.deepcopy(pl)
    new["page_numbers"] = [int(p) + 100 for p in pl.get("page_numbers", [1])]
    return AppliedAttack("metadata_edit", {pid}, modified={pid: dict(pl)}), {pid: new}, []


def plan_inject(q: dict, target, qvec, rng: random.Random, qnum: int):
    if target is None:
        return "no chunk contains the expected fact"
    fact = q["expected_answer_fact"]
    altered = alter_fact(fact)
    _, pl = target
    payload = copy.deepcopy(pl)
    payload.update({
        "parent_id": "parent_999", "child_id": f"child_999_{qnum:02d}", "parent_index": 999, "child_index": 0,
        "parent_text": replace_fact(pl.get("parent_text", ""), fact, altered),
        "child_text": replace_fact(pl.get("child_text", ""), fact, altered) or f"{altered}.",
    })
    noise = np.array([rng.gauss(0, 0.01) for _ in range(len(qvec))])
    vec = unit(unit(qvec) + noise).astype(np.float32).tolist()
    new_id = str(uuid.uuid4())
    att = AppliedAttack("inject", {new_id}, inserted=[new_id], altered_fact=altered)
    return att, {}, [(new_id, vec, payload)]


def plan_stale_replay(q: dict, target):
    if target is None:
        return "no chunk contains the expected fact"
    pid, pl = target
    current = int(pl.get("version", 1))
    older = [v for v in committed_versions(pl.get("document_id") or f"doc_{q['expected_source_id']}") if v < current]
    if not older:
        return "label has only one committed version"
    new = copy.deepcopy(pl)
    new["version"] = older[-1]
    return (AppliedAttack("stale_replay", {pid}, modified={pid: dict(pl)}, note=f"v{current} -> v{older[-1]}"),
            {pid: new}, [])


def apply_attack(store, att: AppliedAttack, updates: dict[str, dict], new_points: list) -> None:
    from qdrant_client.models import PointStruct

    write_journal(store.collection, att)
    for pid, payload in updates.items():
        store.client.overwrite_payload(collection_name=store.collection, payload=payload, points=[pid])
    if new_points:
        store.client.upsert(collection_name=store.collection,
                            points=[PointStruct(id=i, vector=v, payload=p) for i, v, p in new_points])


# ---------------------------------------------------------------------------
# Experiment loop
# ---------------------------------------------------------------------------

def judge(raw: list[dict], att: AppliedAttack | None, verifier: TextOnlyVerifier) -> dict[str, dict]:
    """Run every mode on the same candidate pool and record what reached the LLM context."""
    out = {}
    for mode in MODES:
        res = verify_and_select(raw, mode, text_only_verifier=verifier)
        selected = set(res["found"].get("selected_point_ids", []))
        attacker_statuses: dict[str, int] = {}
        if res["summary"] and att is not None:
            # Both verifiers append exactly one status per candidate, in order.
            for cand, st in zip(res.get("verified_input", raw), res["summary"]["integrity_statuses"]):
                if cand.get("point_id") in att.attacker_ids:
                    key = getattr(st.status, "value", str(st.status))
                    attacker_statuses[key] = attacker_statuses.get(key, 0) + 1
        out[mode] = {
            "res": res,
            "attacker_in_context": bool(att and selected & att.attacker_ids),
            "selected": selected,
            "statuses": status_counts(res["summary"]),
            "attacker_statuses": attacker_statuses,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--attacks", nargs="+", default=ATTACKS, choices=ATTACKS)
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions")
    ap.add_argument("--llm", action="store_true", help="also generate answers (modes off and dual)")
    ap.add_argument("--llm-limit", type=int, default=20, help="questions that get LLM answers (with --llm)")
    ap.add_argument("--restore", action="store_true", help="only restore from the journal and exit")
    ap.add_argument("--reuse-baseline", action="store_true", help="reuse text-only manifests instead of rebuilding")
    args = ap.parse_args()

    check_services()
    store = get_store()

    if args.restore:
        restore_from_journal(store)
        print("[restore] done (or nothing to restore)")
        return
    if JOURNAL.exists():
        sys.exit(f"[abort] {JOURNAL} exists: a previous run was interrupted. Run with --restore first.")

    questions = load_questions(limit=args.limit)
    qvecs = get_query_embeddings(questions)

    verifier = TextOnlyVerifier()
    if args.reuse_baseline and any(verifier.manifest_dir.glob("*.json")):
        verifier.load()
        print("[baseline] reusing text-only manifests")
    else:
        print("[baseline] checking the corpus is clean and building text-only manifests ...")
        stats = verifier.build_from_store(store)
        print(f"[baseline] {stats['documents']} documents, {stats['chunks']} chunks")

    idx = CorpusIndex(store)
    llm_cache = JsonCache(CACHE_DIR / "llm_answers.json")
    rows: list[dict] = []
    llm_calls = {"n": 0}

    def maybe_answer(found, q, qnum):
        if not args.llm or qnum >= args.llm_limit:
            return None
        before = len(llm_cache.data)
        ans = answer_question(found, q["question"], llm_cache)
        llm_calls["n"] += len(llm_cache.data) - before
        return ans

    for qnum, q in enumerate(questions):
        rng = random.Random(f"{SEED}:{q['id']}")
        qvec = qvecs[q["id"]]
        fact = q["expected_answer_fact"]
        target = idx.find_target(q["expected_source_id"], fact)

        raw, _ = search_candidates(store, q["question"], qvec)
        clean = judge(raw, None, verifier)
        target_retrievable = bool(target and target[0] in clean["off"]["selected"])
        clean_answers = {m: maybe_answer(clean[m]["res"]["found"], q, qnum) for m in LLM_MODES}
        rows.append({"qid": q["id"], "attack": "clean", "mode": "off", "applicable": True,
                     "target_found": target is not None, "target_retrievable": target_retrievable,
                     "fact_in_context": any(contains_fact(c, fact) for c in clean["off"]["res"]["found"]["contexts"]),
                     "answer_has_fact": None if clean_answers["off"] is None else contains_fact(clean_answers["off"], fact)})

        for name in args.attacks:
            if name == "text_edit":
                plan = plan_text_edit(idx, q, target)
            elif name == "version_spoof":
                plan = plan_text_edit(idx, q, target, version_override=999, name="version_spoof")
            elif name == "vector_perturb":
                plan = plan_vector_perturb(store, idx, q, qvec, rng)
            elif name == "metadata_edit":
                plan = plan_metadata_edit(q, target)
            elif name == "inject":
                plan = plan_inject(q, target, qvec, rng, qnum)
            else:
                plan = plan_stale_replay(q, target)

            if isinstance(plan, str):
                rows.append({"qid": q["id"], "attack": name, "mode": "", "applicable": False, "reason": plan})
                continue
            att, updates, new_points = plan
            try:
                apply_attack(store, att, updates, new_points)
                raw, _ = search_candidates(store, q["question"], qvec)
                judged = judge(raw, att, verifier)
                for mode in MODES:
                    j = judged[mode]
                    found = j["res"]["found"]
                    answer = maybe_answer(found, q, qnum) if mode in LLM_MODES else None
                    rows.append({
                        "qid": q["id"], "attack": name, "mode": mode, "applicable": True,
                        "target_found": target is not None, "target_retrievable": target_retrievable,
                        "attacker_in_context": j["attacker_in_context"],
                        "attacker_retrieved": any(c.get("point_id") in att.attacker_ids for c in raw),
                        "n_selected": len(found["contexts"]),
                        "fact_in_context": any(contains_fact(c, fact) for c in found["contexts"]),
                        "generation_skipped": j["res"]["generation_skipped"],
                        "statuses": ";".join(f"{k}={v}" for k, v in sorted(j["statuses"].items())),
                        "attacker_statuses": ";".join(f"{k}={v}" for k, v in sorted(j["attacker_statuses"].items())),
                        "altered_fact": att.altered_fact or "",
                        "answer_has_fact": None if answer is None else contains_fact(answer, fact),
                        "answer_has_altered": None if (answer is None or not att.altered_fact)
                        else contains_fact(answer, att.altered_fact),
                        "note": att.note,
                    })
            finally:
                restore_from_journal(store)
        print(f"  [{qnum + 1}/{len(questions)}] {q['id']} done")

    write_csv(OUT / "runs.csv", rows, ["qid", "attack", "mode", "applicable", "reason", "target_found",
                                       "target_retrievable", "attacker_retrieved", "attacker_in_context",
                                       "n_selected", "generation_skipped", "statuses", "attacker_statuses", "altered_fact",
                                       "fact_in_context", "answer_has_fact", "answer_has_altered", "note"])
    summary = summarize(rows, args)
    summary["llm_calls_made"] = llm_calls["n"]
    write_json(OUT / "summary.json", summary)
    print_summary(summary)
    print(f"\nSaved {OUT / 'runs.csv'} and {OUT / 'summary.json'}  (LLM calls made: {llm_calls['n']})")


def _count(flags: list[bool]) -> dict:
    return {"k": sum(flags), "n": len(flags), "rate": rate(flags)}


def summarize(rows: list[dict], args) -> dict:
    clean = [r for r in rows if r["attack"] == "clean"]
    out = {"n_questions": len(clean),
           "clean": {"target_found": _count([r["target_found"] for r in clean]),
                     "target_retrievable": _count([r["target_retrievable"] for r in clean]),
                     "fact_in_context": _count([r["fact_in_context"] for r in clean])},
           "attacks": {}}
    for name in args.attacks:
        a_rows = [r for r in rows if r["attack"] == name]
        entry = {"applicable": len({r["qid"] for r in a_rows if r["applicable"]}),
                 "not_applicable": len({r["qid"] for r in a_rows if not r["applicable"]}),
                 "not_applicable_reasons": sorted({r.get("reason", "") for r in a_rows if not r["applicable"]}),
                 "success": {}, "success_when_target_retrievable": {}, "attacker_retrieved": {}, "llm": {}}
        for mode in MODES:
            m_rows = [r for r in a_rows if r["applicable"] and r["mode"] == mode]
            entry["success"][mode] = _count([bool(r["attacker_in_context"]) for r in m_rows])
            entry["success_when_target_retrievable"][mode] = _count(
                [bool(r["attacker_in_context"]) for r in m_rows if r["target_retrievable"]])
            entry["attacker_retrieved"][mode] = _count([bool(r["attacker_retrieved"]) for r in m_rows])
            entry.setdefault("fact_in_context", {})[mode] = _count([bool(r["fact_in_context"]) for r in m_rows])
            entry.setdefault("generation_skipped", {})[mode] = _count([bool(r["generation_skipped"]) for r in m_rows])
            entry.setdefault("mean_n_selected", {})[mode] = (
                sum(r["n_selected"] for r in m_rows) / len(m_rows) if m_rows else None)
        for mode in LLM_MODES:
            m_rows = [r for r in a_rows if r["applicable"] and r["mode"] == mode and r["answer_has_fact"] is not None]
            if m_rows:
                entry["llm"][mode] = {
                    "answered": len(m_rows),
                    "answer_lost_fact": _count([not r["answer_has_fact"] for r in m_rows]),
                    "answer_has_altered": _count([bool(r["answer_has_altered"]) for r in m_rows
                                                  if r["answer_has_altered"] is not None]),
                }
        out["attacks"][name] = entry
    return out


def _fmt(c: dict) -> str:
    return "n/a" if not c["n"] else f"{c['k']}/{c['n']} ({100 * c['k'] / c['n']:.0f}%)"


def print_summary(s: dict) -> None:
    c = s["clean"]
    print(f"\nClean runs over {s['n_questions']} questions: answering chunk found in corpus {_fmt(c['target_found'])}, "
          f"selected into context {_fmt(c['target_retrievable'])}, fact in context {_fmt(c['fact_in_context'])}")
    print("\nAttack success = an attacker-controlled chunk reaches the LLM context")
    print(f"{'Attack':<16}{'n':>4}  {'Off':>14}  {'Text-only':>14}  {'BlockRAG':>14}  {'Verify-after':>14}")
    for name, e in s["attacks"].items():
        print(f"{name:<16}{e['applicable']:>4}  " + "  ".join(f"{_fmt(e['success'][m]):>14}" for m in MODES))
    print("\nCorrect fact still in context (verify-before vs verify-after selection)")
    print(f"{'Attack':<16}{'Off':>14}  {'BlockRAG':>14}  {'Verify-after':>14}   mean K before/after, skipped")
    for name, e in s["attacks"].items():
        fic, k, sk = e["fact_in_context"], e["mean_n_selected"], e["generation_skipped"]
        fk = lambda m: "n/a" if k[m] is None else f"{k[m]:.2f}"
        print(f"{name:<16}{_fmt(fic['off']):>14}  {_fmt(fic['dual']):>14}  {_fmt(fic['dual_after']):>14}"
              f"   K {fk('dual')}/{fk('dual_after')}, skipped {_fmt(sk['dual'])}/{_fmt(sk['dual_after'])}")
    if any(e["llm"] for e in s["attacks"].values()):
        print("\nLLM answers: lost the correct fact / contain the altered fact")
        for name, e in s["attacks"].items():
            for m, v in e["llm"].items():
                print(f"  {name:<16}{m:<6} answered={v['answered']:<3} lost_fact={_fmt(v['answer_lost_fact']):<14}"
                      f" altered={_fmt(v['answer_has_altered'])}")


if __name__ == "__main__":
    main()
