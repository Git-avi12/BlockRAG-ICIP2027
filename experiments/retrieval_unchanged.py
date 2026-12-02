"""Step 11b: retrieval quality is unchanged when nobody attacks.

For every question, the candidate pool is retrieved once and selected with
verification off and with BlockRAG. With a clean corpus both should select the
same chunks. Also reports, for each mode:
    recall@k          the expected label is among the selected chunks
    fact_in_context   the expected fact appears in the text sent to the LLM
    generation_skipped the quality gate would skip the LLM call

Outputs
    results/retrieval_unchanged/per_question.csv
    results/retrieval_unchanged/summary.json

Usage
    PYTHONPATH=. uv run python experiments/retrieval_unchanged.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.common import (  # noqa: E402
    RESULTS_DIR,
    check_services,
    contains_fact,
    get_query_embeddings,
    get_store,
    load_questions,
    rate,
    search_candidates,
    verify_and_select,
    write_csv,
    write_json,
)

OUT = RESULTS_DIR / "retrieval_unchanged"
MODES = ["off", "dual"]


def main() -> None:
    check_services()
    store = get_store()
    questions = load_questions()
    qvecs = get_query_embeddings(questions)

    rows = []
    for q in questions:
        raw, _ = search_candidates(store, q["question"], qvecs[q["id"]])
        res = {m: verify_and_select(raw, m) for m in MODES}
        row = {"qid": q["id"], "n_candidates": len(raw)}
        for m in MODES:
            found = res[m]["found"]
            sources = {k[0] for k in found["selected_keys"]}
            row[f"{m}_selected"] = len(found["contexts"])
            row[f"{m}_recall"] = q["expected_source_id"] in sources
            row[f"{m}_fact_in_context"] = any(contains_fact(c, q["expected_answer_fact"]) for c in found["contexts"])
            row[f"{m}_generation_skipped"] = res[m]["generation_skipped"]
            row[f"{m}_confidence"] = round(found["confidence"], 4)
        row["identical_selection"] = res["off"]["found"]["selected_point_ids"] == res["dual"]["found"]["selected_point_ids"]
        rows.append(row)

    write_csv(OUT / "per_question.csv", rows)
    summary = {"n_questions": len(rows),
               "identical_selection_rate": rate([r["identical_selection"] for r in rows])}
    for m in MODES:
        summary[m] = {
            "recall_at_k": rate([r[f"{m}_recall"] for r in rows]),
            "fact_in_context": rate([r[f"{m}_fact_in_context"] for r in rows]),
            "generation_skipped": rate([r[f"{m}_generation_skipped"] for r in rows]),
        }
    write_json(OUT / "summary.json", summary)

    print(f"Questions: {len(rows)}")
    print(f"Identical selection (off vs BlockRAG): {summary['identical_selection_rate']:.1%}")
    print(f"{'':<22}{'Off':>10}{'BlockRAG':>10}")
    for key, label in (("recall_at_k", "Recall@k (label)"), ("fact_in_context", "Fact in context"),
                       ("generation_skipped", "Generation skipped")):
        print(f"{label:<22}{summary['off'][key]:>10.1%}{summary['dual'][key]:>10.1%}")
    print(f"\nSaved {OUT / 'per_question.csv'} and {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
