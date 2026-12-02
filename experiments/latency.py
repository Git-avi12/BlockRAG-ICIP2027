"""Step 8: retrieval latency with and without integrity verification.

For every question and repeat, three runs are timed back to back:
    off      : search -> adaptive-K selection (no verification)
    on_warm  : search -> verification -> selection, caches as a running server has them
    on_cold  : same, but the manifest/tree cache and the chain commitment cache are
               cleared first (first query for a document after start-up)
The order of the three runs rotates every repeat to avoid ordering effects.
Query embeddings are computed once beforehand and are not part of the timing
(the Gemini embedding call is network-bound and identical in every mode).

Outputs
    results/latency/trials.csv   every timed run
    results/latency/summary.json per-mode stage means, paired differences with
                                 bootstrap 95% confidence intervals

Usage
    PYTHONPATH=. uv run python experiments/latency.py [--repeats 5] [--limit N]
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections import defaultdict

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.common import (  # noqa: E402
    RESULTS_DIR,
    bootstrap_mean_ci,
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

OUT = RESULTS_DIR / "latency"
MODES = ["off", "on_warm", "on_cold"]


def timed_run(store, q: dict, qvec: list[float], mode: str) -> dict:
    if mode == "on_cold":
        clear_integrity_caches()
    t0 = time.perf_counter()
    raw, t_search = search_candidates(store, q["question"], qvec)
    res = verify_and_select(raw, "off" if mode == "off" else "dual")
    total = (time.perf_counter() - t0) * 1000
    counts = status_counts(res["summary"])
    return {
        "qid": q["id"],
        "mode": mode,
        "search_ms": round(t_search, 4),
        "verify_ms": round(res["t_verify_ms"], 4) if mode != "off" else 0.0,
        "select_ms": round(res["t_select_ms"], 4),
        "total_ms": round(total, 4),
        "n_candidates": len(raw),
        "n_verified": len(res["verified"]),
        "n_valid": counts.get("VALID", 0),
        "statuses": ";".join(f"{k}={v}" for k, v in sorted(counts.items())),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1, help="untimed runs per question before measuring")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions")
    args = ap.parse_args()

    check_services()
    store = get_store()
    questions = load_questions(limit=args.limit)
    qvecs = get_query_embeddings(questions)

    print(f"[latency] {len(questions)} questions x {args.repeats} repeats x {len(MODES)} modes")
    for q in questions:  # warm-up: connections, JIT-free code paths, Qdrant page cache
        for _ in range(args.warmup):
            for mode in MODES:
                timed_run(store, q, qvecs[q["id"]], mode)

    rows: list[dict] = []
    for r in range(args.repeats):
        order = MODES[r % len(MODES):] + MODES[:r % len(MODES)]
        for q in questions:
            for mode in order:
                row = timed_run(store, q, qvecs[q["id"]], mode)
                row["repeat"] = r
                rows.append(row)
        print(f"  repeat {r + 1}/{args.repeats} done")

    write_csv(OUT / "trials.csv", rows, ["qid", "repeat", "mode", "search_ms", "verify_ms", "select_ms",
                                         "total_ms", "n_candidates", "n_verified", "n_valid", "statuses"])

    # Per-mode stage statistics
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_mode[row["mode"]].append(row)

    def ms(mode, key):
        vals = [x[key] for x in by_mode[mode]]
        return {"mean": statistics.fmean(vals), "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                "median": statistics.median(vals)}

    stages = {m: {k: ms(m, k) for k in ("search_ms", "verify_ms", "select_ms", "total_ms")} for m in MODES}

    # Paired differences (same question, same repeat)
    totals = {(x["qid"], x["repeat"], x["mode"]): x["total_ms"] for x in rows}
    paired = {}
    for m in ("on_warm", "on_cold"):
        diffs = [totals[(q["id"], r, m)] - totals[(q["id"], r, "off")]
                 for q in questions for r in range(args.repeats)]
        mean, lo, hi = bootstrap_mean_ci(diffs)
        base = stages["off"]["total_ms"]["mean"]
        paired[m] = {"mean_diff_ms": mean, "ci95_low": lo, "ci95_high": hi,
                     "relative_overhead_pct": 100 * mean / base if base else None, "n_pairs": len(diffs)}

    summary = {"n_questions": len(questions), "repeats": args.repeats, "stages": stages,
               "paired_vs_off": paired,
               "note": "Query embedding excluded from timing (precomputed). Mean of paired differences, "
                       "percentile bootstrap 95% CI."}
    write_json(OUT / "summary.json", summary)

    print("\nStage times, mean ± std (ms)")
    print(f"{'Stage':<12}" + "".join(f"{m:>22}" for m in MODES))
    for k, label in (("search_ms", "Search"), ("verify_ms", "Verification"), ("select_ms", "Adaptive-K"),
                     ("total_ms", "Total")):
        print(f"{label:<12}" + "".join(
            f"{stages[m][k]['mean']:>14.3f} ± {stages[m][k]['std']:<5.3f}" for m in MODES))
    print("\nPaired difference vs off (total, ms)")
    for m, p in paired.items():
        print(f"  {m:<8} {p['mean_diff_ms']:+.3f} ms  95% CI [{p['ci95_low']:+.3f}, {p['ci95_high']:+.3f}]"
              f"  ({p['relative_overhead_pct']:+.2f}%)  n={p['n_pairs']}")
    print(f"\nSaved {OUT / 'trials.csv'} and {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
