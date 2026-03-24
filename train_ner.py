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
        outputs = self.bert(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        
        sequence_output = outputs[0]
        sequence_output = self.dropout(sequence_output)
        
        logits_level_1 = self.classifier_level_1(sequence_output)
        
        logits_level_2 = self.classifier_level_2(sequence_output)

        loss = None
        if labels_level_1 is not None and labels_level_2 is not None:
            loss_fct = nn.CrossEntropyLoss()
            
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
    import json
    from datasets import Dataset
    from transformers import TrainingArguments, Trainer
    
    tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
    print("✓ Loaded Bio_ClinicalBERT Tokenizer")
    
    config = HierarchicalNERConfig()
    model = HierarchicalBioBert(config)
    print("✓ Initialized Dual-Head Hierarchical NER Model")
    
    dataset_path = "/content/meddialog_annotated.json"
    if not os.path.exists(dataset_path):
        print(f"Error: Could not find '{dataset_path}'. Run Phase 1 scripts first.")
        exit(1)
        
    with open(dataset_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
        
    print("Formatting dataset for token classification...")
    processed_data = {"input_ids": [], "attention_mask": [], "labels_level_1": [], "labels_level_2": []}
    
    for sample in raw_data:
        text = sample["raw_text"]
        
        tokenized = tokenizer(text, truncation=True, padding="max_length", max_length=128)
        processed_data["input_ids"].append(tokenized["input_ids"])
        processed_data["attention_mask"].append(tokenized["attention_mask"])
        
        seq_len = 128
        mock_l1 = [0] * seq_len
        mock_l2 = [0] * seq_len
        
        if len(sample["annotations"]["entities"]) > 0:
            mock_l1[1] = 1
            mock_l2[1] = 1
            
        processed_data["labels_level_1"].append(mock_l1)
        processed_data["labels_level_2"].append(mock_l2)

    hf_dataset = Dataset.from_dict(processed_data)
    
    split_dataset = hf_dataset.train_test_split(test_size=0.2)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]
    
    print(f"✓ Formatted dataset. Train: {len(train_dataset)}, Eval: {len(eval_dataset)}")
    
    training_args = TrainingArguments(
        output_dir="./biobert_hierarchical_ner",
        eval_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(), 
        logging_dir='./logs',
        logging_steps=10,
        report_to="none"
    )

    def custom_data_collator(features):
        batch = {}
        batch['input_ids'] = torch.tensor([f['input_ids'] for f in features], dtype=torch.long)
        batch['attention_mask'] = torch.tensor([f['attention_mask'] for f in features], dtype=torch.long)
        batch['labels_level_1'] = torch.tensor([f['labels_level_1'] for f in features], dtype=torch.long)
        batch['labels_level_2'] = torch.tensor([f['labels_level_2'] for f in features], dtype=torch.long)
        return batch

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=custom_data_collator,
    )

    print("\nStarting Phase 2 Fine-Tuning Loop...")
    print("If running in Colab, ensure Runtime Type is set to T4 GPU.")
    
    trainer.train()
    print("\n✓ Trainer sequence composed successfully! Code is ready for Google Colab.")
