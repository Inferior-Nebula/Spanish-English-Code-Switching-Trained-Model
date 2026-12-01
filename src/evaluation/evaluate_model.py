
import json
import csv
import torch
import numpy as np

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "xlm_roberta_oversampled"
DATA_PATH = ROOT / "data" / "processed" / "validation.jsonl"
OUTPUT_PATH = ROOT / "results"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

LABELS = [
    "ambiguous",
    "fw",
    "lang1",
    "lang2",
    "mixed",
    "ne",
    "other",
    "unk"
]

label2id = {label: i for i, label in enumerate(LABELS)}

MAX_LENGTH = 128

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ==========================================
# LOAD MODEL
# ==========================================

print("Using device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("\nLoading trained model...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH)
)

model = AutoModelForTokenClassification.from_pretrained(
    str(MODEL_PATH)
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully.")

# ==========================================
# LOAD VALIDATION DATA
# ==========================================

print("\nLoading validation dataset...")

with open(DATA_PATH, "r", encoding="utf-8") as file:
    dataset = [
        json.loads(line)
        for line in file
    ]

print("Sentences loaded:", len(dataset))

# ==========================================
# EVALUATION
# ==========================================

all_predictions = []
all_labels = []
token_results = []
truncated_words = 0

print("\nRunning predictions...")

with torch.no_grad():

    for sentence_index, record in enumerate(dataset):

        words = record["words"]
        gold_labels = record["lid"]

        encoding = tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        word_ids = encoding.word_ids()
        included_word_ids = {
            word_id for word_id in word_ids
            if word_id is not None
        }

        truncated_words += len(words) - len(included_word_ids)

        inputs = {
            key: value.to(DEVICE)
            for key, value in encoding.items()
        }

        outputs = model(**inputs)

        predictions = torch.argmax(
            outputs.logits,
            dim=-1
        )[0].cpu().tolist()

        previous_word_id = None

        for token_index, word_id in enumerate(word_ids):

            if word_id is None:
                previous_word_id = None
                continue

            # Ignore continuation subword pieces.
            if word_id == previous_word_id:
                continue

            previous_word_id = word_id

            if word_id >= len(gold_labels):
                continue

            gold_id = label2id[gold_labels[word_id]]
            predicted_id = predictions[token_index]

            all_labels.append(gold_id)
            all_predictions.append(predicted_id)

            token_results.append({
                "sentence_id": sentence_index,
                "word": words[word_id],
                "actual": LABELS[gold_id],
                "predicted": LABELS[predicted_id],
                "correct": gold_id == predicted_id
            })

        if (sentence_index + 1) % 500 == 0:
            print(
                f"Processed {sentence_index + 1}/"
                f"{len(dataset)} sentences"
            )

# ==========================================
# METRICS
# ==========================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

print("\n========== FINAL EVALUATION ==========")

print(f"Tokens evaluated: {len(all_labels)}")
print(f"Words truncated:  {truncated_words}")
print(f"Accuracy:         {accuracy:.4f}")
print(f"Macro F1:         {macro_f1:.4f}")
print(f"Weighted F1:      {weighted_f1:.4f}")

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(LABELS))),
    target_names=LABELS,
    zero_division=0,
    digits=4
)

print("\n========== CLASSIFICATION REPORT ==========")
print(report)

with open(
    OUTPUT_PATH / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("Code-Switching Model Evaluation\n\n")
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Macro F1: {macro_f1:.4f}\n")
    file.write(f"Weighted F1: {weighted_f1:.4f}\n\n")
    file.write(report)

# ==========================================
# CONFUSION MATRIX
# ==========================================

matrix = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(LABELS)))
)

with open(
    OUTPUT_PATH / "confusion_matrix.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(["Actual / Predicted"] + LABELS)

    for label, row in zip(LABELS, matrix):
        writer.writerow([label] + row.tolist())

# ==========================================
# TOKEN-LEVEL PREDICTIONS
# ==========================================

with open(
    OUTPUT_PATH / "token_predictions.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "sentence_id",
            "word",
            "actual",
            "predicted",
            "correct"
        ]
    )

    writer.writeheader()
    writer.writerows(token_results)

# ==========================================
# ERROR ANALYSIS
# ==========================================

errors = [
    result for result in token_results
    if not result["correct"]
]

with open(
    OUTPUT_PATH / "incorrect_predictions.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "sentence_id",
            "word",
            "actual",
            "predicted",
            "correct"
        ]
    )

    writer.writeheader()
    writer.writerows(errors)

print("\n========== EVALUATION COMPLETE ==========")

print("Incorrect predictions:", len(errors))
print("Results saved to:", OUTPUT_PATH)
