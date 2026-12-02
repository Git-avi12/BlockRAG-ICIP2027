"""Step 13: behaviour during a blockchain outage, fail-open vs fail-closed.

For each question the candidate pool is retrieved once, then verified three ways:
    normal       chain reachable (fail-closed)
    outage_open  chain unreachable, fail-open  (INTEGRITY_STRICT_MODE=false)
    outage_closed chain unreachable, fail-closed (INTEGRITY_STRICT_MODE=true)
The outage is simulated by pointing the RPC URL at a closed local port and
clearing the commitment cache; Ganache itself is not touched.

Recorded per mode: candidates admitted, how many carry the
is_unverified / UNVERIFIED_INFRASTRUCTURE_FAILURE flag, and whether anything
would reach the LLM (context not empty and the quality gate passes).

Outputs
    results/outage/per_question.csv
    results/outage/summary.json

Usage
    PYTHONPATH=. uv run python experiments/outage.py [--limit 10]
"""

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.common import (  # noqa: E402
    RESULTS_DIR,
    check_services,
    clear_integrity_caches,
    get_query_embeddings,
    get_store,
    load_questions,
    search_candidates,
    status_counts,
    verify_and_select,
    write_csv,
    write_json,
)

OUT = RESULTS_DIR / "outage"
DEAD_RPC = "http://127.0.0.1:9"  # closed port: connections are refused immediately


@contextmanager
def simulated_outage():
    import integrity.config as config

    original = config.GANACHE_RPC_URL
    config.GANACHE_RPC_URL = DEAD_RPC
    clear_integrity_caches()
    try:
        yield
    finally:
        config.GANACHE_RPC_URL = original
        clear_integrity_caches()


def describe(res: dict) -> dict:
    verified = res["verified"]
    flagged = [c for c in verified if c.get("is_unverified")]
    return {
        "admitted": len(verified),
        "flagged": len(flagged),
        "all_admitted_flagged": len(flagged) == len(verified),
        "badge_ok": all(c.get("integrity_badge") == "UNVERIFIED_INFRASTRUCTURE_FAILURE" for c in flagged),
        "reaches_llm": not res["generation_skipped"],
        "statuses": ";".join(f"{k}={v}" for k, v in sorted(status_counts(res["summary"]).items())),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=10, help="number of questions (default 10)")
    args = ap.parse_args()

    check_services()
    store = get_store()
    questions = load_questions(limit=args.limit)
    qvecs = get_query_embeddings(questions)

    rows = []
    for q in questions:
        raw, _ = search_candidates(store, q["question"], qvecs[q["id"]])
        clear_integrity_caches()
        normal = describe(verify_and_select(raw, "dual", fail_closed=True))
        with simulated_outage():
            outage_open = describe(verify_and_select(raw, "dual", fail_closed=False))
            outage_closed = describe(verify_and_select(raw, "dual", fail_closed=True))
        row = {"qid": q["id"], "candidates": len(raw)}
        for name, d in (("normal", normal), ("outage_open", outage_open), ("outage_closed", outage_closed)):
            for k, v in d.items():
                row[f"{name}_{k}"] = v
        rows.append(row)

    write_csv(OUT / "per_question.csv", rows)
    n = len(rows)

    def tot(key):
        return sum(r[key] for r in rows)

    summary = {
        "n_questions": n,
        "candidates_total": tot("candidates"),
        "normal": {"admitted": tot("normal_admitted"), "flagged": tot("normal_flagged"),
                   "queries_reaching_llm": tot("normal_reaches_llm")},
        "outage_fail_open": {"admitted": tot("outage_open_admitted"), "flagged": tot("outage_open_flagged"),
                             "every_admitted_flagged": all(r["outage_open_all_admitted_flagged"] for r in rows),
                             "badge_correct": all(r["outage_open_badge_ok"] for r in rows),
                             "queries_reaching_llm": tot("outage_open_reaches_llm")},
        "outage_fail_closed": {"admitted": tot("outage_closed_admitted"),
                               "queries_reaching_llm": tot("outage_closed_reaches_llm")},
    }
    write_json(OUT / "summary.json", summary)

    print(f"Questions: {n}, candidates: {summary['candidates_total']}")
    print(f"{'':<24}{'admitted':>10}{'flagged':>10}{'reach LLM':>11}")
    print(f"{'Chain up':<24}{summary['normal']['admitted']:>10}{summary['normal']['flagged']:>10}"
          f"{summary['normal']['queries_reaching_llm']:>8}/{n}")
    print(f"{'Outage, fail-open':<24}{summary['outage_fail_open']['admitted']:>10}"
          f"{summary['outage_fail_open']['flagged']:>10}{summary['outage_fail_open']['queries_reaching_llm']:>8}/{n}")
    print(f"{'Outage, fail-closed':<24}{summary['outage_fail_closed']['admitted']:>10}{0:>10}"
          f"{summary['outage_fail_closed']['queries_reaching_llm']:>8}/{n}")
    print(f"Every fail-open admission flagged: {summary['outage_fail_open']['every_admitted_flagged']}, "
          f"badge correct: {summary['outage_fail_open']['badge_correct']}")
    print(f"\nSaved {OUT / 'per_question.csv'} and {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
