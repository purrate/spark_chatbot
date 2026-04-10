import json
import random

# 1. Define our clinical vocabularies based on the Phase 0 Ontology
DISEASES = ["Hypertension", "Type 2 Diabetes", "Asthma", "Bronchitis", "Pneumonia", "Depression", "Anxiety", "Migraine", "Eczema", "Osteoporosis", "GERD", "Arthritis"]
SYMPTOMS = ["headache", "fever", "dizziness", "shortness of breath", "chest pain", "nausea", "fatigue", "dry cough", "joint pain", "blurred vision", "itchy skin", "heartburn"]
MEDICATIONS = ["Lisinopril", "Metformin", "Albuterol", "Amoxicillin", "Ibuprofen", "Sertraline", "Alprazolam", "Sumatriptan", "Hydrocortisone", "Omeprazole", "Acetaminophen"]
PROCEDURES = ["blood test", "ECG", "chest X-ray", "MRI scan", "CT scan", "physical exam", "ultrasound", "neurological exam", "cognitive test", "biopsy"]

# 2. Define templates for the dialogues
TEMPLATES = [
    (
        "Patient: I've been suffering from a severe {symptom1} and {symptom2}.\nDoctor: Based on these symptoms, I suspect it could be {disease}. We'll need a {procedure} to confirm.",
        ["symptom1", "symptom2", "disease", "procedure"]
    ),
    (
        "Patient: My {disease} seems to be acting up. I have terrible {symptom1}.\nDoctor: I will adjust your prescription for {medication}. That should help with the {symptom1}.",
        ["disease", "symptom1", "medication", "symptom1"]
    ),
    (
        "Patient: I need a refill for my {medication}.\nDoctor: Of course. Are you still experiencing any {symptom1} from your {disease}?",
        ["medication", "symptom1", "disease"]
    ),
    (
        "Patient: The new {medication} is giving me {symptom1}.\nDoctor: Let's stop that immediately. We will schedule a {procedure} to see what's happening.",
        ["medication", "symptom1", "procedure"]
    ),
    (
        "Patient: I am here for my follow up.\nDoctor: Your latest {procedure} shows you have developed {disease}. We are starting you on {medication} today.",
        ["procedure", "disease", "medication"]
    )
]

def generate_samples(num_samples=250):
    dataset = []
    
    # Keep track of what we generated to ensure variety
    for i in range(num_samples):
        # Pick a random template
        template_text, placeholders = random.choice(TEMPLATES)
        
        # Pick random entities
        chosen_entities = {
            "disease": random.choice(DISEASES),
            "symptom1": random.choice(SYMPTOMS),
            "symptom2": random.choice(SYMPTOMS),
            "medication": random.choice(MEDICATIONS),
            "procedure": random.choice(PROCEDURES)
        }
        
        # Make sure symptom1 and symptom2 are different
        while chosen_entities["symptom1"] == chosen_entities["symptom2"]:
            chosen_entities["symptom2"] = random.choice(SYMPTOMS)
            
        # Format the text
        raw_text = template_text.format(**chosen_entities)
        
        # Build the exact JSON shape your train_ner.py expects
        annotations = {"entities": []}
        
        # Track which placeholders successfully mapped
        # Important so we don't accidentally highlight text that wasn't used
        for ph in set(placeholders):
            text_val = chosen_entities[ph]
            if "disease" in ph:
                label = "Disease"
            elif "symptom" in ph:
                label = "Symptom"
            elif "med" in ph:
                label = "Medication"
            elif "procedure" in ph:
                label = "Procedure"
                
            annotations["entities"].append({
                "text": text_val,
                "label": label
            })
            
        dataset.append({
            "dialogue_id": str(i + 1),
            "raw_text": raw_text,
            "annotations": annotations
        })
        
    return dataset

if __name__ == "__main__":
    print("Generating 250 synthetic medical dialogues...")
    data = generate_samples(250)
    
    output_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "meddialog_annotated_synthetic.json")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        
    print(f"✓ Saved {len(data)} dialogues to {output_file}!")
    print("Now update your train_ner.py to point to 'meddialog_annotated_synthetic.json' and train again.")
