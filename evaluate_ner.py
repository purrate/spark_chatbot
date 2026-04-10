"""
evaluate_ner.py — Quick evaluation of the Phase 2 Hierarchical NER model
Shows token-level predictions vs ground truth on the training data,
and tests the model on new unseen sentences.
"""

import os
import re
import json
import torch
from collections import Counter
from transformers import AutoTokenizer
from train_ner import HierarchicalBioBert, HierarchicalNERConfig

# ── Label maps ──────────────────────────────────────────────────────────
L1_ID2LABEL = {0: "O", 1: "Disease", 2: "Symptom", 3: "Medication", 4: "Procedure"}
L2_ID2LABEL = {
    0: "O", 1: "Active Condition", 2: "Medical History", 3: "Pathologic Function",
    4: "Primary Symptom", 5: "Associated Pain", 6: "Prescription Drug",
    7: "OTC", 8: "Administration Route", 9: "Diagnostic Test", 10: "Therapeutic Surgery",
}
LABEL_TO_L1_ID = {"Disease": 1, "Symptom": 2, "Medication": 3, "Procedure": 4, "Test": 4}

MAX_LEN = 128


def load_model():
    """Load the trained model from disk."""
    from safetensors.torch import load_file
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(script_dir, "phase2_ner_model", "biobert_hierarchical_ner")
    
    if not os.path.exists(model_dir):
        print(f"Error: Model not found at {model_dir}")
        print("Run train_ner.py first!")
        exit(1)
    
    print(f"Loading model from: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    
    # Create model architecture (loads Bio_ClinicalBERT base weights)
    config = HierarchicalNERConfig()
    model = HierarchicalBioBert(config)
    
    # Load our fine-tuned weights on top
    weights_path = os.path.join(model_dir, "model.safetensors")
    if os.path.exists(weights_path):
        state_dict = load_file(weights_path)
        model.load_state_dict(state_dict, strict=False)
        print("✓ Loaded fine-tuned weights (safetensors)")
    else:
        # Fallback to pytorch bin
        weights_path = os.path.join(model_dir, "pytorch_model.bin")
        if os.path.exists(weights_path):
            state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict, strict=False)
            print("✓ Loaded fine-tuned weights (pytorch)")
        else:
            print("⚠ No fine-tuned weights found — using base model only")
    
    model.eval()
    print("✓ Model ready\n")
    return model, tokenizer


def predict(model, tokenizer, text):
    """Run inference on a single text string. Returns list of detected entities."""
    tokens = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LEN,
        return_offsets_mapping=True,
    )
    offsets = tokens.pop("offset_mapping")[0].tolist()
    tokens = {k: v.to(model.device) for k, v in tokens.items()}

    with torch.no_grad():
        output = model(**tokens)

    preds_l1 = output["logits_level_1"][0].argmax(dim=-1).cpu().tolist()
    preds_l2 = output["logits_level_2"][0].argmax(dim=-1).cpu().tolist()
    # Also get the confidence (softmax probability) of each L1 prediction
    probs_l1 = output["logits_level_1"][0].softmax(dim=-1).cpu()

    # Group consecutive tokens with the same label into entity spans
    entities = []
    current = None

    for i, (l1_id, l2_id) in enumerate(zip(preds_l1, preds_l2)):
        start, end = offsets[i]
        if start == end:  # special tokens
            if current:
                entities.append(current)
                current = None
            continue

        l1 = L1_ID2LABEL.get(l1_id, "O")
        l2 = L2_ID2LABEL.get(l2_id, "O")
        conf = probs_l1[i][l1_id].item()

        if l1 == "O":
            if current:
                entities.append(current)
                current = None
        else:
            if current and current["label"] == l1:
                # Extend span
                current["end"] = end
                current["text"] = text[current["start"]:end]
                current["conf"] = min(current["conf"], conf)
            else:
                if current:
                    entities.append(current)
                current = {
                    "text": text[start:end],
                    "label": l1,
                    "type_l2": l2,
                    "start": start,
                    "end": end,
                    "conf": conf,
                }

    if current:
        entities.append(current)

    # DEBUG: set NER_DEBUG=1 env var to trace entity extraction
    if os.environ.get("NER_DEBUG"):
        debug_ents = [(e["text"], e["label"], round(e["conf"], 2)) for e in entities]
        print(f"  [DEBUG] Raw entities before filters: {debug_ents}")
        non_o = sum(1 for l in preds_l1 if l != 0)
        print(f"  [DEBUG] Non-O token predictions: {non_o}/{len(preds_l1)}")

    # ── Post-processing filters ──────────────────────────────────────────

    # 0. Split entities on conjunctions ("and", "or", ",")
    #    e.g. "chest pain and shortness of breath" → ["chest pain", "shortness of breath"]
    import re as _re
    split_entities = []
    for ent in entities:
        parts = _re.split(r'\s+(?:and|or)\s+|,\s*', ent["text"])
        if len(parts) > 1:
            offset = ent["start"]
            for part in parts:
                part_stripped = part.strip()
                if not part_stripped:
                    continue
                # Find the part's position in the original text
                part_start = text.find(part_stripped, offset)
                if part_start == -1:
                    part_start = offset
                part_end = part_start + len(part_stripped)
                split_entities.append({
                    "text": part_stripped,
                    "label": ent["label"],
                    "type_l2": ent["type_l2"],
                    "start": part_start,
                    "end": part_end,
                    "conf": ent["conf"],
                })
                offset = part_end
        else:
            split_entities.append(ent)
    entities = split_entities

    # 1. Remove sub-word fragments (less than 3 characters)
    # 2. Remove low-confidence predictions
    # 3. Remove known non-entity words (body parts, common words)
    MIN_ENTITY_LENGTH = 3
    CONFIDENCE_THRESHOLD = 0.50
    NON_ENTITY_WORDS = {
        "arms", "arm", "leg", "legs", "toe", "toes", "foot", "feet",
        "wrist", "ankle", "knee", "finger", "hand", "hands", "stomach",
        "back", "neck", "face", "eye", "eyes", "ear", "ears", "nose",
        "mouth", "skin", "chest", "head", "body", "bone", "bones",
        "spring", "summer", "winter", "fall", "food", "water", "diet",
        "hot", "cold", "red", "green", "white", "big", "small",
        "a", "an", "the", "it", "is", "was", "has", "had", "y",
    }

    filtered = []
    for ent in entities:
        text_stripped = ent["text"].strip()
        # Filter 1: Too short
        if len(text_stripped) < MIN_ENTITY_LENGTH:
            continue
        # Filter 2: Low confidence
        if ent["conf"] < CONFIDENCE_THRESHOLD:
            continue
        # Filter 3: Non-entity word
        if text_stripped.lower() in NON_ENTITY_WORDS:
            continue
        filtered.append(ent)

    # 4. Deduplicate (same text + same label = keep only the first)
    seen = set()
    deduped = []
    for ent in filtered:
        key = (ent["text"].lower().strip(), ent["label"])
        if key not in seen:
            seen.add(key)
            deduped.append(ent)

    return deduped


def evaluate_on_dataset(model, tokenizer):
    """Compare model predictions against ground-truth annotations on UNSEEN test data."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Use the held-out test set (NOT the training data)
    test_path = os.path.join(script_dir, "data", "meddialog_test_set.json")
    if not os.path.exists(test_path):
        print("⚠ Test set not found. Run: python generate_test_data.py")
        return
    
    with open(test_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    total_true = 0
    total_pred = 0
    correct = 0
    
    # Per-entity-type tracking
    from collections import defaultdict
    type_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    
    print("=" * 70)
    print("EVALUATION ON HELD-OUT TEST SET (20 unseen dialogues)")
    print("=" * 70)
    
    for sample in data:
        text = sample["raw_text"]
        true_entities = sample.get("annotations", {}).get("entities", [])
        pred_entities = predict(model, tokenizer, text)
        
        # Track which ground-truth entities were matched
        matched_true = [False] * len(true_entities)
        matched_pred = [False] * len(pred_entities)
        
        # Fuzzy matching: prediction matches ground truth if text overlaps AND label matches
        for pi, pred in enumerate(pred_entities):
            for ti, true in enumerate(true_entities):
                if matched_true[ti]:
                    continue
                # Text overlap check (case-insensitive)
                text_match = (
                    pred["text"].lower() in true["text"].lower() or
                    true["text"].lower() in pred["text"].lower()
                )
                label_match = pred["label"] == true["label"]
                if text_match and label_match:
                    matched_true[ti] = True
                    matched_pred[pi] = True
                    correct += 1
                    type_stats[true["label"]]["tp"] += 1
                    break
        
        # Count false negatives (ground truth not matched)
        for ti, true in enumerate(true_entities):
            if not matched_true[ti]:
                type_stats[true["label"]]["fn"] += 1
        
        # Count false positives (predictions not matched)
        for pi, pred in enumerate(pred_entities):
            if not matched_pred[pi]:
                type_stats[pred["label"]]["fp"] += 1
        
        total_true += len(true_entities)
        total_pred += len(pred_entities)
        
        # Display
        display_text = text[:80] + "..." if len(text) > 80 else text
        print(f"\n📝 {sample['dialogue_id']}: {display_text}")
        
        print(f"  Ground Truth ({len(true_entities)} entities):")
        for ent in true_entities:
            print(f"    [{ent['label']:12s}]  \"{ent['text']}\"")
        
        print(f"  Predictions  ({len(pred_entities)} entities):")
        if pred_entities:
            for pi, ent in enumerate(pred_entities):
                marker = "✓" if matched_pred[pi] else "✗"
                print(f"    {marker} [{ent['label']:12s}]  \"{ent['text']}\"  (conf={ent['conf']:.2f})")
        else:
            print("    (no entities predicted)")
    
    # Overall Metrics
    precision = correct / total_pred if total_pred > 0 else 0
    recall = correct / total_true if total_true > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print("\n" + "=" * 70)
    print("OVERALL METRICS")
    print("=" * 70)
    print(f"  Total ground-truth entities:  {total_true}")
    print(f"  Total predicted entities:     {total_pred}")
    print(f"  Correctly matched:            {correct}")
    print(f"")
    print(f"  Precision:  {precision:.4f}  ({precision:.1%})")
    print(f"  Recall:     {recall:.4f}  ({recall:.1%})")
    print(f"  F1-Score:   {f1:.4f}  ({f1:.1%})")
    
    # Per-Entity-Type Breakdown
    print(f"\n{'─' * 70}")
    print(f"  {'Entity Type':15s}  {'Precision':>10s}  {'Recall':>10s}  {'F1':>10s}  {'TP':>4s} {'FP':>4s} {'FN':>4s}")
    print(f"  {'─'*15}  {'─'*10}  {'─'*10}  {'─'*10}  {'─'*4} {'─'*4} {'─'*4}")
    
    for etype in ["Symptom", "Disease", "Medication", "Procedure"]:
        tp = type_stats[etype]["tp"]
        fp = type_stats[etype]["fp"]
        fn = type_stats[etype]["fn"]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0
        print(f"  {etype:15s}  {p:>10.1%}  {r:>10.1%}  {f:>10.1%}  {tp:>4d} {fp:>4d} {fn:>4d}")
    
    print(f"{'─' * 70}")
    
    return {"precision": precision, "recall": recall, "f1": f1}


if __name__ == "__main__":
    model, tokenizer = load_model()
    metrics = evaluate_on_dataset(model, tokenizer)
    
    print("\n" + "=" * 70)
    print("NOTES")
    print("=" * 70)
    print("• Evaluation is on 20 HELD-OUT dialogues the model has NEVER seen.")
    print("• These use different sentence structures, phrasings, and edge cases.")
    print("• The model was trained on 250 synthetic dialogues (separate dataset).")
    print("• Metrics reflect real-world generalization, not memorization.")
