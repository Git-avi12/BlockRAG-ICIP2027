import json
import pymupdf
import os

questions = [
    # 1. alogliptin_metformin.pdf
    {
        "id": "q01",
        "question": "What level of renal impairment measured by eGFR is a contraindication for alogliptin and metformin tablets?",
        "expected_source_id": "alogliptin_metformin.pdf",
        "expected_answer_fact": "below 30 mL/min/1.73 m"
    },
    {
        "id": "q02",
        "question": "How should alogliptin and metformin hydrochloride tablets be administered relative to meals?",
        "expected_source_id": "alogliptin_metformin.pdf",
        "expected_answer_fact": "twice daily with food"
    },
    {
        "id": "q03",
        "question": "What metabolic condition characterized by ketoacidosis is listed as a contraindication for alogliptin and metformin?",
        "expected_source_id": "alogliptin_metformin.pdf",
        "expected_answer_fact": "diabetic ketoacidosis"
    },

    # 2. amiloride_hydrochlorothiazide.pdf
    {
        "id": "q04",
        "question": "Above what serum potassium level is amiloride hydrochloride and hydrochlorothiazide contraindicated due to hyperkalemia?",
        "expected_source_id": "amiloride_hydrochlorothiazide.pdf",
        "expected_answer_fact": "greater than 5.5 mEq per liter"
    },
    {
        "id": "q05",
        "question": "What is the usual starting dosage of amiloride hydrochloride and hydrochlorothiazide tablets?",
        "expected_source_id": "amiloride_hydrochlorothiazide.pdf",
        "expected_answer_fact": "1 tablet a day"
    },
    {
        "id": "q06",
        "question": "What condition involving kidney urine production is listed as a contraindication for amiloride hydrochloride and hydrochlorothiazide?",
        "expected_source_id": "amiloride_hydrochlorothiazide.pdf",
        "expected_answer_fact": "Anuria"
    },

    # 3. amlodipine_norvasc.pdf
    {
        "id": "q07",
        "question": "What is the adult recommended starting dose of NORVASC (amlodipine)?",
        "expected_source_id": "amlodipine_norvasc.pdf",
        "expected_answer_fact": "5 mg once daily"
    },
    {
        "id": "q08",
        "question": "What is the maximum recommended daily dose of amlodipine in adults?",
        "expected_source_id": "amlodipine_norvasc.pdf",
        "expected_answer_fact": "10 mg once daily"
    },
    {
        "id": "q09",
        "question": "What starting dose range of amlodipine is recommended for pediatric patients ages 6 to 17 years?",
        "expected_source_id": "amlodipine_norvasc.pdf",
        "expected_answer_fact": "2.5 mg to 5 mg once daily"
    },

    # 4. apixaban.pdf
    {
        "id": "q10",
        "question": "What is the recommended dose of apixaban for reduction of risk of stroke and systemic embolism in nonvalvular atrial fibrillation?",
        "expected_source_id": "apixaban.pdf",
        "expected_answer_fact": "5 mg orally twice daily"
    },
    {
        "id": "q11",
        "question": "What active bleeding condition is listed as a contraindication to apixaban?",
        "expected_source_id": "apixaban.pdf",
        "expected_answer_fact": "Active pathological bleeding"
    },
    {
        "id": "q12",
        "question": "What is the recommended dose of apixaban for prophylaxis of deep vein thrombosis following hip or knee replacement surgery?",
        "expected_source_id": "apixaban.pdf",
        "expected_answer_fact": "2.5 mg orally twice daily"
    },

    # 5. atorvastatin_lipitor.pdf
    {
        "id": "q13",
        "question": "What severe hepatic conditions are listed as contraindications for LIPITOR (atorvastatin)?",
        "expected_source_id": "atorvastatin_lipitor.pdf",
        "expected_answer_fact": "acute liver failure or decompensated cirrhosis"
    },
    {
        "id": "q14",
        "question": "What is the recommended starting dosage range of LIPITOR (atorvastatin)?",
        "expected_source_id": "atorvastatin_lipitor.pdf",
        "expected_answer_fact": "10 mg to 20 mg once daily"
    },
    {
        "id": "q15",
        "question": "What is the maximum daily dosage of LIPITOR (atorvastatin)?",
        "expected_source_id": "atorvastatin_lipitor.pdf",
        "expected_answer_fact": "80 mg once daily"
    },

    # 6. azithromycin_zithromax.pdf
    {
        "id": "q16",
        "question": "What prior hepatic complication associated with azithromycin use serves as a contraindication to ZITHROMAX?",
        "expected_source_id": "azithromycin_zithromax.pdf",
        "expected_answer_fact": "cholestatic jaundice/hepatic dysfunction"
    },
    {
        "id": "q17",
        "question": "What is the recommended total dose and single-dose regimen of ZITHROMAX for uncomplicated urethritis or cervicitis due to Chlamydia trachomatis?",
        "expected_source_id": "azithromycin_zithromax.pdf",
        "expected_answer_fact": "single 1 gram dose"
    },
    {
        "id": "q18",
        "question": "Which HIV protease inhibitor requires close monitoring for adverse reactions when coadministered with azithromycin?",
        "expected_source_id": "azithromycin_zithromax.pdf",
        "expected_answer_fact": "Nelfinavir"
    },

    # 7. ciprofloxacin_cipro.pdf
    {
        "id": "q19",
        "question": "Concomitant administration of ciprofloxacin with which muscle relaxant drug is contraindicated?",
        "expected_source_id": "ciprofloxacin_cipro.pdf",
        "expected_answer_fact": "tizanidine"
    },
    {
        "id": "q20",
        "question": "What is the recommended adult oral dosage range of CIPRO for bone and joint infections?",
        "expected_source_id": "ciprofloxacin_cipro.pdf",
        "expected_answer_fact": "500-750 mg"
    },
    {
        "id": "q21",
        "question": "What serious tendon injury risk is prominently warned about in the ciprofloxacin boxed warning?",
        "expected_source_id": "ciprofloxacin_cipro.pdf",
        "expected_answer_fact": "TENDINITIS, TENDON RUPTURE"
    },

    # 8. clopidogrel.pdf
    {
        "id": "q22",
        "question": "What is the recommended daily maintenance dose of clopidogrel tablets for acute coronary syndrome or recent MI?",
        "expected_source_id": "clopidogrel.pdf",
        "expected_answer_fact": "75 mg once daily"
    },
    {
        "id": "q23",
        "question": "What pathological bleeding condition is listed as a contraindication for clopidogrel?",
        "expected_source_id": "clopidogrel.pdf",
        "expected_answer_fact": "Active pathological bleeding"
    },
    {
        "id": "q24",
        "question": "Which proton pump inhibitor should be avoided with clopidogrel because it significantly reduces clopidogrel antiplatelet activity?",
        "expected_source_id": "clopidogrel.pdf",
        "expected_answer_fact": "omeprazole"
    },

    # 9. digoxin.pdf
    {
        "id": "q25",
        "question": "What cardiac ventricular arrhythmia is listed as a contraindication to digoxin therapy?",
        "expected_source_id": "digoxin.pdf",
        "expected_answer_fact": "Ventricular fibrillation"
    },
    {
        "id": "q26",
        "question": "What electrolyte imbalance predisposes patients to digoxin toxicity?",
        "expected_source_id": "digoxin.pdf",
        "expected_answer_fact": "hypokalemia"
    },
    {
        "id": "q27",
        "question": "Serum digoxin levels above what concentration have been associated with increased toxicity?",
        "expected_source_id": "digoxin.pdf",
        "expected_answer_fact": "above 2 ng/mL"
    },

    # 10. enoxaparin.pdf
    {
        "id": "q28",
        "question": "Within how many past days does a history of heparin-induced thrombocytopenia (HIT) contraindicate enoxaparin?",
        "expected_source_id": "enoxaparin.pdf",
        "expected_answer_fact": "past 100 days"
    },
    {
        "id": "q29",
        "question": "What is the recommended subcutaneous dose of enoxaparin for inpatient treatment of acute DVT with pulmonary embolism?",
        "expected_source_id": "enoxaparin.pdf",
        "expected_answer_fact": "1 mg/kg every 12 hours"
    },
    {
        "id": "q30",
        "question": "What is the recommended prophylactic dose of enoxaparin following hip or knee replacement surgery?",
        "expected_source_id": "enoxaparin.pdf",
        "expected_answer_fact": "30 mg every 12 hours"
    },

    # 11. furosemide.pdf
    {
        "id": "q31",
        "question": "What complete absence of urine excretion is listed as a contraindication to furosemide?",
        "expected_source_id": "furosemide.pdf",
        "expected_answer_fact": "anuria"
    },
    {
        "id": "q32",
        "question": "What is the usual initial adult parenteral dose of furosemide for edema?",
        "expected_source_id": "furosemide.pdf",
        "expected_answer_fact": "20 to 40 mg given as a single dose"
    },
    {
        "id": "q33",
        "question": "In which medical setting is furosemide therapy best initiated for patients with hepatic cirrhosis and ascites?",
        "expected_source_id": "furosemide.pdf",
        "expected_answer_fact": "hospital"
    },

    # 12. gabapentin_neurontin.pdf
    {
        "id": "q34",
        "question": "What single dose of Neurontin is administered on Day 1 for postherpetic neuralgia?",
        "expected_source_id": "gabapentin_neurontin.pdf",
        "expected_answer_fact": "300-mg dose"
    },
    {
        "id": "q35",
        "question": "What daily dose of Neurontin is administered on Day 3 during initiation for postherpetic neuralgia?",
        "expected_source_id": "gabapentin_neurontin.pdf",
        "expected_answer_fact": "900 mg/day"
    },
    {
        "id": "q36",
        "question": "What is the maximum daily dose of Neurontin in clinical studies for postherpetic neuralgia?",
        "expected_source_id": "gabapentin_neurontin.pdf",
        "expected_answer_fact": "1800 mg"
    },

    # 13. levothyroxine_synthroid.pdf
    {
        "id": "q37",
        "question": "What adrenal gland disorder is an absolute contraindication to SYNTHROID (levothyroxine)?",
        "expected_source_id": "levothyroxine_synthroid.pdf",
        "expected_answer_fact": "Uncorrected adrenal insufficiency"
    },
    {
        "id": "q38",
        "question": "What is the typical full replacement daily dose of SYNTHROID for adults with primary hypothyroidism?",
        "expected_source_id": "levothyroxine_synthroid.pdf",
        "expected_answer_fact": "1.6 mcg/kg/day"
    },
    {
        "id": "q39",
        "question": "How should SYNTHROID tablets be taken relative to breakfast?",
        "expected_source_id": "levothyroxine_synthroid.pdf",
        "expected_answer_fact": "one-half to one hour before breakfast"
    },

    # 14. lisinopril_zestril.pdf
    {
        "id": "q40",
        "question": "What is the initial adult dose of Zestril (lisinopril) for hypertension?",
        "expected_source_id": "lisinopril_zestril.pdf",
        "expected_answer_fact": "10 mg once daily"
    },
    {
        "id": "q41",
        "question": "Within how many hours must Zestril not be administered following or preceding sacubitril/valsartan (neprilysin inhibitor)?",
        "expected_source_id": "lisinopril_zestril.pdf",
        "expected_answer_fact": "within 36 hours"
    },
    {
        "id": "q42",
        "question": "What life-threatening swelling history serves as a contraindication for Zestril?",
        "expected_source_id": "lisinopril_zestril.pdf",
        "expected_answer_fact": "hereditary or idiopathic angioedema"
    },

    # 15. lithium_lithobid.pdf
    {
        "id": "q43",
        "question": "What daily dosage of LITHOBID can usually establish optimal patient response in acute mania?",
        "expected_source_id": "lithium_lithobid.pdf",
        "expected_answer_fact": "1800 mg/day"
    },
    {
        "id": "q44",
        "question": "What desirable serum lithium concentration range should be maintained during long-term control of bipolar disorder?",
        "expected_source_id": "lithium_lithobid.pdf",
        "expected_answer_fact": "0.6 to 1.2 mEq/L"
    },
    {
        "id": "q45",
        "question": "What daily maintenance dosage range of lithium usually achieves desirable serum concentrations for long-term control?",
        "expected_source_id": "lithium_lithobid.pdf",
        "expected_answer_fact": "900 to 1200 mg/day"
    },

    # 16. losartan_cozaar.pdf
    {
        "id": "q46",
        "question": "What is the usual adult starting dose of COZAAR (losartan) for hypertension?",
        "expected_source_id": "losartan_cozaar.pdf",
        "expected_answer_fact": "50 mg once daily"
    },
    {
        "id": "q47",
        "question": "What starting dose of COZAAR is recommended for patients with hepatic impairment?",
        "expected_source_id": "losartan_cozaar.pdf",
        "expected_answer_fact": "25 mg once daily"
    },
    {
        "id": "q48",
        "question": "Coadministration of COZAAR with which direct renin inhibitor is contraindicated in patients with diabetes?",
        "expected_source_id": "losartan_cozaar.pdf",
        "expected_answer_fact": "aliskiren"
    },

    # 17. methotrexate.pdf
    {
        "id": "q49",
        "question": "In patients with non-neoplastic diseases, in which reproductive status is Methotrexate Injection contraindicated?",
        "expected_source_id": "methotrexate.pdf",
        "expected_answer_fact": "contraindicated in pregnancy"
    },
    {
        "id": "q50",
        "question": "What immune hypersensitivity condition serves as a contraindication for methotrexate?",
        "expected_source_id": "methotrexate.pdf",
        "expected_answer_fact": "severe hypersensitivity to methotrexate"
    },
    {
        "id": "q51",
        "question": "Which preservative agent present in some methotrexate formulations is contraindicated for intrathecal administration?",
        "expected_source_id": "methotrexate.pdf",
        "expected_answer_fact": "benzyl alcohol"
    },

    # 18. metoprolol.pdf
    {
        "id": "q52",
        "question": "What heart rate threshold is stated for severe bradycardia where metoprolol tartrate injection is contraindicated?",
        "expected_source_id": "metoprolol.pdf",
        "expected_answer_fact": "heart rate <45"
    },
    {
        "id": "q53",
        "question": "What cardiac conduction disorders contraindicate metoprolol injection unless a functioning pacemaker is present?",
        "expected_source_id": "metoprolol.pdf",
        "expected_answer_fact": "second- and third-degree heart block"
    },
    {
        "id": "q54",
        "question": "How many bolus injections of 5 mg each are administered intravenously during early treatment with metoprolol tartrate injection?",
        "expected_source_id": "metoprolol.pdf",
        "expected_answer_fact": "three bolus injections of 5 mg each"
    },

    # 19. sertraline_zoloft.pdf
    {
        "id": "q55",
        "question": "Concomitant use of ZOLOFT (sertraline) with which antipsychotic medication is contraindicated?",
        "expected_source_id": "sertraline_zoloft.pdf",
        "expected_answer_fact": "pimozide"
    },
    {
        "id": "q56",
        "question": "What is the recommended initial dose of ZOLOFT for adults with Major Depressive Disorder and OCD?",
        "expected_source_id": "sertraline_zoloft.pdf",
        "expected_answer_fact": "50 mg once daily"
    },
    {
        "id": "q57",
        "question": "Concomitant use of ZOLOFT with which class of antidepressants is contraindicated due to risk of serotonin syndrome?",
        "expected_source_id": "sertraline_zoloft.pdf",
        "expected_answer_fact": "monoamine oxidase inhibitors (MAOIs)"
    },

    # 20. warfarin.pdf
    {
        "id": "q58",
        "question": "In which physiological state is warfarin sodium contraindicated, except in women with mechanical heart valves?",
        "expected_source_id": "warfarin.pdf",
        "expected_answer_fact": "Pregnancy"
    },
    {
        "id": "q59",
        "question": "What laboratory monitoring test response is used to individualize and adjust the warfarin dosing regimen?",
        "expected_source_id": "warfarin.pdf",
        "expected_answer_fact": "INR response"
    },
    {
        "id": "q60",
        "question": "What severe skin and subcutaneous tissue complication is warned about during warfarin therapy?",
        "expected_source_id": "warfarin.pdf",
        "expected_answer_fact": "Tissue necrosis"
    }
]

pdf_dir = "experiments/corpus/docs"
with open("experiments/corpus/questions.jsonl", "w", encoding="utf-8") as f:
    for q in questions:
        f.write(json.dumps(q) + "\n")

print(f"Generated {len(questions)} questions in experiments/corpus/questions.jsonl")

# Verify
mismatches = []
for q in questions:
    doc_path = os.path.join(pdf_dir, q["expected_source_id"])
    doc = pymupdf.open(doc_path)
    full_text = ""
    for p in doc:
        full_text += p.get_text() + "\n"
    fact = q["expected_answer_fact"]
    if fact.lower() not in full_text.lower():
        mismatches.append((q["id"], q["expected_source_id"], fact))

if mismatches:
    print("Mismatches found:", len(mismatches), mismatches)
else:
    print("SUCCESS: All 60 expected_answer_fact values verified verbatim in documents!")
