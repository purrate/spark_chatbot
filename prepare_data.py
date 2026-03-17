import json
import os

def main():
    print("Loading Local MedDialog Dataset (English)...")
    
    # Because the full MedDialog dataset requires manual Google Drive downloading,
    # we simulate the ingestion pipeline here with a local sample file.
    local_dataset_path = "meddialog_sample.json"
    
    # Create the mock file if it doesn't exist
    if not os.path.exists(local_dataset_path):
        create_mock_meddialog(local_dataset_path)
        
    with open(local_dataset_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)
        
    print(f"\nTotal training dialogues loaded: {len(train_data)}")
    
    # Let's explore the first dialogue
    print("\nSample Dialogue Structure:")
    sample = train_data[0]
    print(json.dumps(sample, indent=2))
    
    # We format the dialogues into a clean structure for the NER model LLM annotator
    print("\nExtracting and formatting samples for LLM Annotation...")
    annotated_samples = []
    
    for i, dialogue in enumerate(train_data):
        annotated_samples.append({
            "dialogue_id": dialogue.get("id"),
            "raw_text": dialogue.get("text")
        })
        
    output_path = "meddialog_sample_for_llm.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(annotated_samples, f, indent=2)
        
    print(f"\nSaved {len(annotated_samples)} samples to '{output_path}'")
    print("Next step: Run these raw strings through an LLM to annotate UMLS entities.")

def create_mock_meddialog(path):
    print(f"Creating sample MedDialog data at {path}...")
    mock_data = [
        {
            "id": "1",
            "text": "Patient: Doctor, I have had a severe headache and fever for the last 3 days. What should I do?\nDoctor: It sounds like you might have a viral infection. You should take ibuprofen for the fever and rest."
        },
        {
             "id": "2",
             "text": "Patient: I am experiencing sharp chest pain and shortness of breath.\nDoctor: These are serious symptoms. You need to go to the emergency room immediately for an ECG to rule out a heart attack."
        },
        {
             "id": "3",
             "text": "Patient: I've been diagnosed with Type 2 Diabetes. What medication should I take?\nDoctor: I will prescribe Metformin. You also need to monitor your blood sugar daily."
        }
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(mock_data, f, indent=2)

if __name__ == "__main__":
    main()
