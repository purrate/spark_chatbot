import sys
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, PreTrainedModel, PretrainedConfig

class HierarchicalNERConfig(PretrainedConfig):
    model_type = "hierarchical_biobert"
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.num_level_1_labels = 5
        self.num_level_2_labels = 11

class HierarchicalBioBert(PreTrainedModel):
    config_class = HierarchicalNERConfig

    # ✅ FIX: Override this classmethod to avoid the __file__ lookup that
    # crashes in Colab/Jupyter where __main__ has no __file__ attribute.
    @classmethod
    def _can_set_experts_implementation(cls):
        return False

    def __init__(self, config):
        super().__init__(config)
        self.num_level_1_labels = config.num_level_1_labels
        self.num_level_2_labels = config.num_level_2_labels
        
        self.bert = AutoModel.from_pretrained("emilyalsentzer/Bio_ClinicalBERT", add_pooling_layer=False)
        self.dropout = nn.Dropout(0.1)
        
        self.classifier_level_1 = nn.Linear(self.bert.config.hidden_size, self.num_level_1_labels)
        self.classifier_level_2 = nn.Linear(self.bert.config.hidden_size, self.num_level_2_labels)
        
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, labels_level_1=None, labels_level_2=None):
        # 1. Get contextualized embeddings from BioBERT
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        
        sequence_output = outputs[0]
        sequence_output = self.dropout(sequence_output)
        
        # 2. Predict Level 1 (Coarse entities like Disease vs Symptom)
        logits_level_1 = self.classifier_level_1(sequence_output)
        
        # 3. Predict Level 2 (Fine-grained entities)
        # Advanced Idea: We could concatenate the Level 1 predictions into the Level 2 head,
        # but for simplicity in this baseline, we just branch from the shared hidden states.
        logits_level_2 = self.classifier_level_2(sequence_output)

        loss = None
        if labels_level_1 is not None and labels_level_2 is not None:
            loss_fct = nn.CrossEntropyLoss()
            
            # Only compute loss for active tokens (ignore padding)
            if attention_mask is not None:
                active_loss = attention_mask.view(-1) == 1
                active_logits_1 = logits_level_1.view(-1, self.num_level_1_labels)[active_loss]
                active_labels_1 = labels_level_1.view(-1)[active_loss]
                loss_level_1 = loss_fct(active_logits_1, active_labels_1)
                
                active_logits_2 = logits_level_2.view(-1, self.num_level_2_labels)[active_loss]
                active_labels_2 = labels_level_2.view(-1)[active_loss]
                loss_level_2 = loss_fct(active_logits_2, active_labels_2)
            else:
                loss_level_1 = loss_fct(logits_level_1.view(-1, self.num_level_1_labels), labels_level_1.view(-1))
                loss_level_2 = loss_fct(logits_level_2.view(-1, self.num_level_2_labels), labels_level_2.view(-1))

            # Combine the two losses. Alpha hyperparameter dictates weight balance.
            alpha = 0.5 
            loss = loss_level_1 + (alpha * loss_level_2)

        return {
            "loss": loss,
            "logits_level_1": logits_level_1,
            "logits_level_2": logits_level_2,
            "hidden_states": outputs.hidden_states,
        }

if __name__ == "__main__":
    print("Setting up HierarchicalBioBert Architecture...")
    import os
    import re
    import json
    import numpy as np
    from collections import Counter
    from datasets import Dataset
    from transformers import TrainingArguments, Trainer
    
    # 1. Initialize tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
    print("✓ Loaded Bio_ClinicalBERT Tokenizer")
    
    config = HierarchicalNERConfig()
    model = HierarchicalBioBert(config)
    print("✓ Initialized Dual-Head Hierarchical NER Model")
    
    # 2. Load the JSON dataset we built in Phase 1
    # Resolve path relative to this script's location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(script_dir, "data", "meddialog_annotated_synthetic.json")
    if not os.path.exists(dataset_path):
        print(f"Error: Could not find '{dataset_path}'. Run Phase 1 scripts first.")
        exit(1)
        
    with open(dataset_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    
    print(f"✓ Loaded {len(raw_data)} annotated dialogues from {os.path.basename(dataset_path)}")
    
    # ── Label Mappings ─────────────────────────────────────────────────────
    # Maps annotation labels → L1 token-classification IDs
    # "Test" in the annotation data maps to "Procedure" per the Phase 0 ontology
    # (tests are Diagnostic Procedures under UMLS TUI T060)
    LABEL_TO_L1_ID = {
        "Disease": 1, "Symptom": 2, "Medication": 3, "Procedure": 4, "Test": 4,
    }
    # Maps annotation labels → L2 default sub-type IDs
    LABEL_TO_L2_ID = {
        "Disease": 1,      # Active Condition
        "Symptom": 4,      # Primary Symptom
        "Medication": 6,   # Prescription Drug
        "Procedure": 9,    # Diagnostic Test
        "Test": 9,         # Diagnostic Test
    }
    # Reverse maps for decoding predictions back to label names
    L1_ID2LABEL = {0: "O", 1: "Disease", 2: "Symptom", 3: "Medication", 4: "Procedure"}
    L2_ID2LABEL = {
        0: "O", 1: "Active Condition", 2: "Medical History", 3: "Pathologic Function",
        4: "Primary Symptom", 5: "Associated Pain", 6: "Prescription Drug",
        7: "OTC", 8: "Administration Route", 9: "Diagnostic Test", 10: "Therapeutic Surgery",
    }
    
    MAX_LEN = 128
    
    # ── Token-level Entity Alignment ──────────────────────────────────────
    # For each dialogue, we find where each annotated entity appears in the
    # raw text (character offsets), then map those character spans to the
    # sub-word token positions produced by the tokenizer.
    print("Aligning entity annotations to sub-word tokens...")
    processed_data = {"input_ids": [], "attention_mask": [], "labels_level_1": [], "labels_level_2": []}
    
    entity_stats = Counter()   # track how many entity tokens we labelled
    skipped_entities = 0
    
    for sample in raw_data:
        text = sample["raw_text"]
        entities = sample.get("annotations", {}).get("entities", [])
        
        # Tokenize with offset_mapping so we know each token's character span
        tokenized = tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_offsets_mapping=True,
        )
        offsets = tokenized.pop("offset_mapping")  # list of (start_char, end_char)
        
        processed_data["input_ids"].append(tokenized["input_ids"])
        processed_data["attention_mask"].append(tokenized["attention_mask"])
        
        # Find character-level spans for each annotated entity
        entity_spans = []  # list of (char_start, char_end, label)
        for ent in entities:
            ent_text = ent["text"]
            label = ent["label"]
            # Case-insensitive search for the entity text in the dialogue
            match = re.search(re.escape(ent_text), text, re.IGNORECASE)
            if match:
                entity_spans.append((match.start(), match.end(), label))
                entity_stats[label] += 1
            else:
                skipped_entities += 1
        
        # Assign L1 and L2 labels to each token based on character overlap
        l1_labels = [0] * MAX_LEN  # 0 = 'O' (Outside any entity)
        l2_labels = [0] * MAX_LEN
        
        for tok_idx, (tok_start, tok_end) in enumerate(offsets):
            if tok_start == tok_end:  # Special tokens ([CLS], [SEP], [PAD])
                continue
            for ent_start, ent_end, label in entity_spans:
                # Token is inside entity if its character span overlaps
                if tok_start >= ent_start and tok_end <= ent_end:
                    l1_labels[tok_idx] = LABEL_TO_L1_ID.get(label, 0)
                    l2_labels[tok_idx] = LABEL_TO_L2_ID.get(label, 0)
                    break
        
        processed_data["labels_level_1"].append(l1_labels)
        processed_data["labels_level_2"].append(l2_labels)
    
    # Print alignment statistics
    total_entities = sum(entity_stats.values())
    print(f"✓ Aligned {total_entities} entities across {len(raw_data)} dialogues")
    if skipped_entities > 0:
        print(f"  ⚠ {skipped_entities} entities could not be found in their dialogue text (skipped)")
    print(f"  Entity distribution: {dict(entity_stats)}")

    hf_dataset = Dataset.from_dict(processed_data)
    
    # Split into train and eval sets (80/20 split)
    split_dataset = hf_dataset.train_test_split(test_size=0.2, seed=42)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]
    
    print(f"✓ Dataset ready. Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")
    
    # 3. Define the Training Arguments
    # These args are optimized for Google Colab T4 GPU limits
    save_dir = os.path.join(script_dir, "biobert_hierarchical_ner")
    training_args = TrainingArguments(
        output_dir=save_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=5,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        # Mixed precision drastically speeds up training on modern GPUs (like Colab's T4)
        fp16=torch.cuda.is_available(), 
        logging_dir=os.path.join(script_dir, 'logs'),
        logging_steps=5,
        report_to="none" # Turn off wandb/tensorboard for simplicity
    )

    # 4. Custom Data Collator
    # Because our model takes `labels_level_1` and `labels_level_2`, standard collators fail.
    # We write a tiny custom collator to stack our PyTorch tensors correctly in the batch.
    def custom_data_collator(features):
        batch = {}
        batch['input_ids'] = torch.tensor([f['input_ids'] for f in features], dtype=torch.long)
        batch['attention_mask'] = torch.tensor([f['attention_mask'] for f in features], dtype=torch.long)
        batch['labels_level_1'] = torch.tensor([f['labels_level_1'] for f in features], dtype=torch.long)
        batch['labels_level_2'] = torch.tensor([f['labels_level_2'] for f in features], dtype=torch.long)
        return batch

    # 5. Initialize Hugging Face Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=custom_data_collator,
        # To calculate seqeval Precision/Recall/F1, we would pass a compute_metrics function here
        # compute_metrics=compute_metrics_hierarchical 
    )

    print("\nStarting Phase 2 Fine-Tuning Loop...")
    device_info = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
    print(f"Training device: {device_info}")
    
    # ── Train ─────────────────────────────────────────────────────────────
    train_result = trainer.train()
    
    # Print training metrics
    print("\n── Training Results ────────────────────────────────────")
    for key, val in train_result.metrics.items():
        print(f"  {key:30s} {val:.4f}" if isinstance(val, float) else f"  {key:30s} {val}")
    
    # Evaluate on held-out eval set
    eval_result = trainer.evaluate()
    print("\n── Evaluation Results ──────────────────────────────────")
    for key, val in eval_result.items():
        print(f"  {key:30s} {val:.4f}" if isinstance(val, float) else f"  {key:30s} {val}")
    
    # ── Save model + tokenizer ────────────────────────────────────────────
    final_save_dir = os.path.join(script_dir, "phase2_ner_model", "biobert_hierarchical_ner")
    os.makedirs(final_save_dir, exist_ok=True)
    trainer.save_model(final_save_dir)
    tokenizer.save_pretrained(final_save_dir)
    print(f"\n✓ Model and tokenizer saved to: {final_save_dir}")
    
    # ── Quick Inference Demo ──────────────────────────────────────────────
    print("\n── Quick Inference Demo ────────────────────────────────")
    demo_text = "Patient has a severe headache and fever. Doctor prescribed ibuprofen."
    print(f"Input: {demo_text!r}")
    
    model.eval()
    demo_tokens = tokenizer(
        demo_text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LEN,
        return_offsets_mapping=True,
    )
    demo_offsets = demo_tokens.pop("offset_mapping")[0].tolist()
    demo_tokens = {k: v.to(model.device) for k, v in demo_tokens.items()}
    
    with torch.no_grad():
        output = model(**demo_tokens)
    
    preds_l1 = output["logits_level_1"][0].argmax(dim=-1).cpu().tolist()
    preds_l2 = output["logits_level_2"][0].argmax(dim=-1).cpu().tolist()
    
    print(f"{'Token':<20} {'L1 Prediction':<18} {'L2 Prediction'}")
    print("─" * 58)
    for i, (l1_id, l2_id) in enumerate(zip(preds_l1, preds_l2)):
        start, end = demo_offsets[i]
        if start == end:  # skip special tokens
            continue
        token_text = demo_text[start:end]
        l1_name = L1_ID2LABEL.get(l1_id, "O")
        l2_name = L2_ID2LABEL.get(l2_id, "O")
        if l1_name != "O":
            print(f"  {token_text:<20} {l1_name:<18} {l2_name}")
    
    print("\n✓ Phase 2 training complete!")
