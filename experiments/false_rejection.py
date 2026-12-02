"""Step 11a: false rejections on the untouched corpus.

Reads every point of every label back from Qdrant (payload + stored vector)
and verifies it exactly as a query would (fail-closed, latest version required).
With no attack, every point should be VALID; anything else is a false rejection.
This also confirms that vectors read back from Qdrant hash identically to the
ones committed at ingestion.

Outputs
    results/false_rejection/summary.json
    results/false_rejection/rejected.csv   (only if something was rejected)

Usage
    PYTHONPATH=. uv run python experiments/false_rejection.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.common import (  # noqa: E402
    MANIFEST_DIR,
    RESULTS_DIR,
    check_services,
    clear_integrity_caches,
    get_store,
    list_sources,
    point_to_candidate,
    scroll_points,
    status_counts,
    write_csv,
    write_json,
)

OUT = RESULTS_DIR / "false_rejection"


def main() -> None:
    from integrity.verifier import verify_and_filter_candidates

    check_services()
    store = get_store()
    clear_integrity_caches()

    per_doc, rejected = [], []
    for source in list_sources(store):
        cands = [point_to_candidate(p) for p in scroll_points(store, source, with_vectors=True)]
        verified, summary = verify_and_filter_candidates(
            [dict(c) for c in cands], fail_closed=True, require_latest=True, base_dir=MANIFEST_DIR
        )
        counts = status_counts(summary)
        for cand, st in zip(cands, summary["integrity_statuses"]):
            if not st.is_valid:
                rejected.append({"source_id": source, "child_id": cand["child_id"], "version": cand["version"],
                                 "status": getattr(st.status, "value", str(st.status)), "details": st.details})
        per_doc.append({"source_id": source, "points": len(cands), "valid": len(verified),
                        "rejected": len(cands) - len(verified), "statuses": counts})
        print(f"  {source:<40} {len(verified):>4}/{len(cands):<4} valid")

    total = sum(d["points"] for d in per_doc)
    total_rejected = sum(d["rejected"] for d in per_doc)
    summary = {"documents": len(per_doc), "points_checked": total, "false_rejections": total_rejected,
               "false_rejection_rate": (total_rejected / total) if total else None, "per_document": per_doc}
    write_json(OUT / "summary.json", summary)
    if rejected:
        write_csv(OUT / "rejected.csv", rejected)
    print(f"\nChecked {total} points in {len(per_doc)} documents: {total_rejected} false rejections")
    if rejected:
        print(f"See {OUT / 'rejected.csv'}")


if __name__ == "__main__":
    main()
