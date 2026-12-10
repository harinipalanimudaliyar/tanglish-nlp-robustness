import re
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from sklearn.metrics import f1_score, classification_report
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

MODEL_NAME = "google/muril-base-cased"

def normalize_tanglish(text: str) -> str:
    # Collapse 3 or more repeated characters (e.g., "thalaivaaaa" -> "thalaivaa")
    text = re.sub(r"(.)\1{2,}", r"\1\1", str(text))
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text

dataset = load_dataset("community-datasets/tamilmixsentiment")
label_names = dataset["train"].features["label"].names

# Apply Tanglish normalization
dataset = dataset.map(lambda b: {"norm_text": [normalize_tanglish(t) for t in b["text"]]}, batched=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(batch):
    return tokenizer(batch["norm_text"], truncation=True, padding="max_length", max_length=128)

tokenized = dataset.map(tokenize_fn, batched=True)

# Compute balanced class weights from training labels
train_labels = np.array(dataset["train"]["label"])
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(label_names)),
    y=train_labels,
)
weights_tensor = torch.tensor(class_weights, dtype=torch.float32)

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = nn.CrossEntropyLoss(weight=weights_tensor.to(logits.device))
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(label_names))

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"macro_f1": f1_score(labels, preds, average="macro")}

training_args = TrainingArguments(
    output_dir="./results/muril_weighted",
    eval_strategy="epoch",
    save_strategy="no",
    learning_rate=3e-5,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    num_train_epochs=4,
    weight_decay=0.01,
    seed=42,
    fp16=True,
    report_to="none",
)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    compute_metrics=compute_metrics,
)

trainer.train()

preds_output = trainer.predict(tokenized["validation"])
preds = np.argmax(preds_output.predictions, axis=-1)
labels = preds_output.label_ids

print("\n=== WEIGHTED + NORMALIZED VALIDATION REPORT ===")
print(classification_report(labels, preds, target_names=label_names, digits=4, zero_division=0))
