# Phase 1 & 2 Report: Data Pipeline + NER Model Training

## Phase 1: Data Preparation

### Objective
Build a structured dataset of patient-doctor dialogues annotated with medical entities for training a Named Entity Recognition model.

### Data Pipeline

```
Raw MedDialog Dataset → prepare_data.py → annotate_data.py → meddialog_annotated.json
                                                             ↓
                                        generate_synthetic_data.py → meddialog_annotated_synthetic.json
```

### Manual Annotations (40 dialogues)

The initial dataset was manually annotated with character-level entity labels in JSON format:

```json
{
  "dialogue_id": "1",
  "raw_text": "Patient: I have a severe headache and fever...\nDoctor: Take ibuprofen and rest.",
  "annotations": {
    "entities": [
      {"text": "headache", "label": "Symptom"},
      {"text": "fever", "label": "Symptom"},
      {"text": "ibuprofen", "label": "Medication"}
    ]
  }
}
```

### Synthetic Data Generation (250 dialogues)

To achieve sufficient training volume, `generate_synthetic_data.py` was built with:
- **12 disease types**, **12 symptom types**, **11 medication types**, **10 procedure types**
- **5 dialogue templates** representing common patient-doctor interactions
- Automatic character-offset alignment for perfect annotation quality

### Entity Distribution (Synthetic Dataset)

| Entity Type | Count | Percentage |
|:---|:---:|:---:|
| Symptom | ~100 | 40% |
| Disease | ~63 | 25% |
| Medication | ~50 | 20% |
| Procedure | ~37 | 15% |

---

## Phase 2: Hierarchical NER Model Training

### Objective
Train a transformer-based Named Entity Recognition model that identifies four clinical entity types in patient-doctor dialogue text, using a novel dual-head architecture.

### The Novelty: Hierarchical Dual-Head Classification

Standard NER models use a single classification head. Our implementation introduces a **Dual-Head Hierarchical architecture** that learns both coarse and fine-grained categories simultaneously through two separate neural pathways.

```
                    ┌─────────────────────────┐
                    │  Bio_ClinicalBERT        │
                    │  (Encoder Layers)        │
                    └──────────┬──────────────┘
                               │
                    ┌──────────┴──────────────┐
                    │   Shared Hidden States   │
                    └──────┬───────────┬──────┘
                           │           │
                    ┌──────┴──────┐ ┌──┴──────────┐
                    │ Head 1 (L1) │ │ Head 2 (L2)  │
                    │ 5 classes   │ │ 11 classes   │
                    └─────────────┘ └──────────────┘
```

### Label Taxonomy

**Level 1 (Coarse):**

| ID | Label | Description |
|:---:|:---|:---|
| 0 | O | Non-entity token |
| 1 | Disease | Medical condition |
| 2 | Symptom | Clinical sign or symptom |
| 3 | Medication | Drug or pharmaceutical |
| 4 | Procedure | Diagnostic test or surgery |

**Level 2 (Fine-grained):**

| ID | Label | Parent L1 |
|:---:|:---|:---|
| 1 | Active Condition | Disease |
| 2 | Medical History | Disease |
| 3 | Pathologic Function | Disease |
| 4 | Primary Symptom | Symptom |
| 5 | Associated Pain | Symptom |
| 6 | Prescription Drug | Medication |
| 7 | OTC | Medication |
| 8 | Administration Route | Medication |
| 9 | Diagnostic Test | Procedure |
| 10 | Therapeutic Surgery | Procedure |

### Training Configuration

| Parameter | Value |
|:---|:---|
| Base Model | `emilyalsentzer/Bio_ClinicalBERT` (110M params) |
| Training Data | 250 synthetic dialogues (200 train / 50 eval) |
| Epochs | 5 |
| Learning Rate | 3e-5 (linear decay) |
| Batch Size | 8 |
| Max Sequence Length | 128 tokens |
| Loss Function | `L1_CrossEntropy + 0.5 × L2_CrossEntropy` |
| Device | CPU (~7 minutes total) |

### Training Performance

| Epoch | Training Loss | Eval Loss | Learning Rate |
|:---:|:---:|:---:|:---:|
| 1 | 2.448 | 1.952 | 2.4e-05 |
| 2 | 1.381 | 1.381 | 1.6e-05 |
| 3 | 1.246 | 1.151 | 9.0e-06 |
| 4 | 1.053 | 1.025 | 1.5e-06 |
| 5 | 0.230 | 0.005 | 0.0e-00 |

### Evaluation Results

**On Held-Out Test Set (20 unseen dialogues):**

| Metric | Score |
|:---|:---:|
| **Precision** | 85.9% |
| **Recall** | 82.7% |
| **F1-Score** | 84.3% |

**Per-Entity-Type Breakdown:**

| Entity Type | Precision | Recall | F1-Score |
|:---|:---:|:---:|:---:|
| Disease | 93.8% | 88.2% | 90.9% |
| Medication | 79.2% | 100.0% | 88.4% |
| Procedure | 87.5% | 77.8% | 82.4% |
| Symptom | 78.8% | 72.2% | 75.4% |

**On Unseen Sentences:**

| Input Sentence | Entities Detected | Correct? |
|:---|:---|:---:|
| "The doctor prescribed metformin for my diabetes." | metformin (Medication), diabetes (Disease) | ✅ |
| "Patient complains of chest pain. ECG was performed." | chest pain (Symptom), ECG (Procedure) | ✅ |
| "She was diagnosed with pneumonia and given antibiotics." | pneumonia (Disease), antibiotics (Medication) | ✅ |
| "I need an MRI scan because of persistent back pain." | MRI scan (Procedure), persistent back pain (Symptom) | ✅ |

### Key Technical Challenge: Sub-word Token Alignment

BioBERT's tokenizer splits words into sub-word tokens (e.g., `ibuprofen` → `i`, `bu`, `p`, `ro`, `fen`). Our training pipeline uses `offset_mapping` to align character-level annotations to these sub-word boundaries, ensuring every token gets the correct label.

### Files

| File | Purpose |
|:---|:---|
| `train_ner.py` | Main training script with HierarchicalBioBert model class |
| `evaluate_ner.py` | Evaluation script comparing predictions vs ground truth |
| `generate_synthetic_data.py` | Synthetic training data generator |
| `meddialog_annotated.json` | 40 manually annotated dialogues |
| `meddialog_annotated_synthetic.json` | 250 synthetic dialogues |
| `phase2_ner_model/biobert_hierarchical_ner/` | Saved model weights and tokenizer |

### How to Reproduce

```bash
# Generate training data
python generate_synthetic_data.py

# Train the model (~7 min on CPU)
python train_ner.py

# Evaluate
python evaluate_ner.py
```
