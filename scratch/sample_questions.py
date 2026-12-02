import json

target_docs = ["warfarin.pdf", "digoxin.pdf", "lithium_lithobid.pdf", "ciprofloxacin_cipro.pdf", "amlodipine_norvasc.pdf"]
samples = []
with open("experiments/corpus/questions.jsonl") as f:
    for line in f:
        q = json.loads(line)
        if q["expected_source_id"] in target_docs:
            samples.append(q)
            target_docs.remove(q["expected_source_id"])
        if not target_docs:
            break

print(json.dumps(samples, indent=2))
