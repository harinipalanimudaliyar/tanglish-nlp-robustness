import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.metrics import f1_score, classification_report
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

# 1. Load Dataset
dataset = load_dataset("community-datasets/tamilmixsentiment")
MODEL_NAME = "google/muril-base-cased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
label_names = dataset["train"].features["label"].names

# 2. Tokenize
def tokenize_fn(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)

tokenized = dataset.map(tokenize_fn, batched=True)

# 3. Load Model
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(label_names))

# 4. Macro-F1 Metric
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"macro_f1": f1_score(labels, preds, average="macro")}

# 5. Train without filling Colab disk
training_args = TrainingArguments(
    output_dir="./results/muril_baseline",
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

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    compute_metrics=compute_metrics,
)

trainer.train()

# 6. Classification Report & Error Export
preds_output = trainer.predict(tokenized["validation"])
preds = np.argmax(preds_output.predictions, axis=-1)
labels = preds_output.label_ids

print("\n=== VALIDATION CLASSIFICATION REPORT ===")
print(classification_report(labels, preds, target_names=label_names, digits=4, zero_division=0))

# Save misclassified examples for Phase 3 Error Analysis
val_texts = dataset["validation"]["text"]
errors = [
    {"text": t, "true": label_names[y], "pred": label_names[p]}
    for t, y, p in zip(val_texts, labels, preds) if y != p
]
pd.DataFrame(errors).head(50).to_csv("errors_baseline.csv", index=False)
print(f"\nSaved top 50 errors out of {len(errors)} total misclassifications to errors_baseline.csv")
