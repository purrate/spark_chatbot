"""
generate_test_data.py — Create a held-out test set for NER evaluation
---------------------------------------------------------------------
These sentences use DIFFERENT structures, phrasings, and entity combinations
than the synthetic training templates. The model has never seen these patterns.
"""

import json
import os

test_data = [
    {
        "dialogue_id": "test_001",
        "raw_text": "Patient: My joints have been aching for weeks and I feel exhausted all the time.\nDoctor: We should run some blood work to check for rheumatoid arthritis.",
        "annotations": {
            "entities": [
                {"text": "joints have been aching", "label": "Symptom"},
                {"text": "exhausted", "label": "Symptom"},
                {"text": "blood work", "label": "Procedure"},
                {"text": "rheumatoid arthritis", "label": "Disease"}
            ]
        }
    },
    {
        "dialogue_id": "test_002",
        "raw_text": "Patient: I woke up with a splitting headache and my vision is blurry.\nDoctor: Let me check your blood pressure. Have you taken any aspirin?",
        "annotations": {
            "entities": [
                {"text": "headache", "label": "Symptom"},
                {"text": "vision is blurry", "label": "Symptom"},
                {"text": "blood pressure", "label": "Procedure"},
                {"text": "aspirin", "label": "Medication"}
            ]
        }
    },
    {
        "dialogue_id": "test_003",
        "raw_text": "Patient: Ever since I started taking lisinopril, I've had this persistent dry cough.\nDoctor: That's actually a well-known side effect. We might switch you to an ARB instead.",
        "annotations": {
            "entities": [
                {"text": "lisinopril", "label": "Medication"},
                {"text": "dry cough", "label": "Symptom"}
            ]
        }
    },
    {
        "dialogue_id": "test_004",
        "raw_text": "Patient: The burning sensation in my chest gets worse after eating spicy food.\nDoctor: This sounds like acid reflux. I'll prescribe omeprazole 20mg once daily.",
        "annotations": {
            "entities": [
                {"text": "burning sensation in my chest", "label": "Symptom"},
                {"text": "acid reflux", "label": "Disease"},
                {"text": "omeprazole", "label": "Medication"}
            ]
        }
    },
    {
        "dialogue_id": "test_005",
        "raw_text": "Patient: I've been wheezing a lot and can't catch my breath, especially at night.\nDoctor: Your spirometry results suggest moderate asthma. Let's start you on albuterol.",
        "annotations": {
            "entities": [
                {"text": "wheezing", "label": "Symptom"},
                {"text": "can't catch my breath", "label": "Symptom"},
                {"text": "spirometry", "label": "Procedure"},
                {"text": "asthma", "label": "Disease"},
                {"text": "albuterol", "label": "Medication"}
            ]
        }
    },
    {
        "dialogue_id": "test_006",
        "raw_text": "Patient: My father was recently diagnosed with type 2 diabetes and I'm worried I might have it too.\nDoctor: We can do an HbA1c blood test. Have you noticed increased thirst or frequent urination?",
        "annotations": {
            "entities": [
                {"text": "type 2 diabetes", "label": "Disease"},
                {"text": "HbA1c", "label": "Procedure"},
                {"text": "blood test", "label": "Procedure"},
                {"text": "increased thirst", "label": "Symptom"},
                {"text": "frequent urination", "label": "Symptom"}
            ]
        }
    },
    {
        "dialogue_id": "test_007",
        "raw_text": "Patient: I've been feeling really down lately, can't sleep, and don't have energy for anything.\nDoctor: These symptoms are consistent with clinical depression. Have you considered sertraline?",
        "annotations": {
            "entities": [
                {"text": "feeling really down", "label": "Symptom"},
                {"text": "can't sleep", "label": "Symptom"},
                {"text": "don't have energy", "label": "Symptom"},
                {"text": "depression", "label": "Disease"},
                {"text": "sertraline", "label": "Medication"}
            ]
        }
    },
    {
        "dialogue_id": "test_008",
        "raw_text": "Patient: I twisted my ankle playing football and now it's really swollen.\nDoctor: Let's get an X-ray to rule out a fracture. Take ibuprofen for the pain and swelling.",
        "annotations": {
            "entities": [
                {"text": "swollen", "label": "Symptom"},
                {"text": "X-ray", "label": "Procedure"},
                {"text": "fracture", "label": "Disease"},
                {"text": "ibuprofen", "label": "Medication"},
                {"text": "pain", "label": "Symptom"}
            ]
        }
    },
    {
        "dialogue_id": "test_009",
        "raw_text": "Patient: I have this rash on my arms that won't go away, it's red and very itchy.\nDoctor: This looks like eczema. I'll prescribe hydrocortisone cream to apply twice daily.",
        "annotations": {
            "entities": [
                {"text": "rash", "label": "Symptom"},
                {"text": "itchy", "label": "Symptom"},
                {"text": "eczema", "label": "Disease"},
                {"text": "hydrocortisone", "label": "Medication"}
            ]
        }
    },
    {
        "dialogue_id": "test_010",
        "raw_text": "Patient: I've had a high fever and terrible cough for five days now with green phlegm.\nDoctor: This might be bacterial pneumonia. We need a chest X-ray and I'll start you on amoxicillin.",
        "annotations": {
            "entities": [
                {"text": "fever", "label": "Symptom"},
                {"text": "cough", "label": "Symptom"},
                {"text": "pneumonia", "label": "Disease"},
                {"text": "chest X-ray", "label": "Procedure"},
                {"text": "amoxicillin", "label": "Medication"}
            ]
        }
    },
    {
        "dialogue_id": "test_011",
        "raw_text": "Patient: I get these terrible migraines about twice a month with nausea and light sensitivity.\nDoctor: We should try sumatriptan as an abortive therapy when the migraine starts.",
        "annotations": {
            "entities": [
                {"text": "migraines", "label": "Disease"},
                {"text": "nausea", "label": "Symptom"},
                {"text": "light sensitivity", "label": "Symptom"},
                {"text": "sumatriptan", "label": "Medication"}
            ]
        }
    },
    {
        "dialogue_id": "test_012",
        "raw_text": "Patient: My cholesterol numbers came back high and I'm gaining weight around my stomach.\nDoctor: I'd like to start you on atorvastatin and discuss some dietary changes.",
        "annotations": {
            "entities": [
                {"text": "cholesterol", "label": "Disease"},
                {"text": "gaining weight", "label": "Symptom"},
                {"text": "atorvastatin", "label": "Medication"}
            ]
        }
    },
    {
        "dialogue_id": "test_013",
        "raw_text": "Patient: I had a stroke last year and now I'm on warfarin. Can I take aspirin too for my headaches?\nDoctor: No, warfarin and aspirin together increase your bleeding risk significantly.",
        "annotations": {
            "entities": [
                {"text": "stroke", "label": "Disease"},
                {"text": "warfarin", "label": "Medication"},
                {"text": "aspirin", "label": "Medication"},
                {"text": "headaches", "label": "Symptom"}
            ]
        }
    },
    {
        "dialogue_id": "test_014",
        "raw_text": "Patient: My child has been sneezing constantly and has a runny nose every spring.\nDoctor: This is likely allergic rhinitis. Over-the-counter loratadine should help.",
        "annotations": {
            "entities": [
                {"text": "sneezing", "label": "Symptom"},
                {"text": "runny nose", "label": "Symptom"},
                {"text": "allergic rhinitis", "label": "Disease"},
                {"text": "loratadine", "label": "Medication"}
            ]
        }
    },
    {
        "dialogue_id": "test_015",
        "raw_text": "Patient: I've been urinating a lot more than usual and I'm always thirsty.\nDoctor: Let's check your blood sugar with a glucose test. These are classic signs of diabetes.",
        "annotations": {
            "entities": [
                {"text": "urinating a lot", "label": "Symptom"},
                {"text": "thirsty", "label": "Symptom"},
                {"text": "glucose test", "label": "Procedure"},
                {"text": "diabetes", "label": "Disease"}
            ]
        }
    },
    {
        "dialogue_id": "test_016",
        "raw_text": "Patient: The pain in my big toe is excruciating, it's red and hot to touch.\nDoctor: That's a classic gout flare. We'll manage it with colchicine and start allopurinol for prevention.",
        "annotations": {
            "entities": [
                {"text": "pain in my big toe", "label": "Symptom"},
                {"text": "gout", "label": "Disease"},
                {"text": "allopurinol", "label": "Medication"}
            ]
        }
    },
    {
        "dialogue_id": "test_017",
        "raw_text": "Patient: I can't focus at work or school and I'm always fidgeting and restless.\nDoctor: These symptoms suggest ADHD. Have you tried any medication like adderall before?",
        "annotations": {
            "entities": [
                {"text": "can't focus", "label": "Symptom"},
                {"text": "fidgeting", "label": "Symptom"},
                {"text": "ADHD", "label": "Disease"},
                {"text": "adderall", "label": "Medication"}
            ]
        }
    },
    {
        "dialogue_id": "test_018",
        "raw_text": "Patient: It hurts when I swallow and my throat is really sore with white patches.\nDoctor: This looks like strep throat. I'm going to prescribe penicillin for ten days.",
        "annotations": {
            "entities": [
                {"text": "hurts when I swallow", "label": "Symptom"},
                {"text": "throat is really sore", "label": "Symptom"},
                {"text": "strep throat", "label": "Disease"},
                {"text": "penicillin", "label": "Medication"}
            ]
        }
    },
    {
        "dialogue_id": "test_019",
        "raw_text": "Patient: I fell off my bike and now my wrist is very painful and swollen.\nDoctor: We need an X-ray first. If nothing is broken, we'll treat it with acetaminophen and rest.",
        "annotations": {
            "entities": [
                {"text": "painful", "label": "Symptom"},
                {"text": "swollen", "label": "Symptom"},
                {"text": "X-ray", "label": "Procedure"},
                {"text": "acetaminophen", "label": "Medication"}
            ]
        }
    },
    {
        "dialogue_id": "test_020",
        "raw_text": "Patient: I haven't been able to sleep properly for months and I feel anxious all the time.\nDoctor: Let's address the anxiety first with a low dose of alprazolam, and try melatonin for sleep.",
        "annotations": {
            "entities": [
                {"text": "sleep properly", "label": "Symptom"},
                {"text": "anxious", "label": "Symptom"},
                {"text": "anxiety", "label": "Disease"},
                {"text": "alprazolam", "label": "Medication"},
                {"text": "melatonin", "label": "Medication"}
            ]
        }
    },
]

# Save
out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "meddialog_test_set.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(test_data, f, indent=2, ensure_ascii=False)

total_entities = sum(len(s["annotations"]["entities"]) for s in test_data)
print(f"✓ Generated {len(test_data)} test dialogues with {total_entities} entities")
print(f"  Saved to: {out_path}")

# Count by label
from collections import Counter
label_counts = Counter()
for s in test_data:
    for e in s["annotations"]["entities"]:
        label_counts[e["label"]] += 1
for label, count in label_counts.most_common():
    print(f"  {label:12s}: {count}")
