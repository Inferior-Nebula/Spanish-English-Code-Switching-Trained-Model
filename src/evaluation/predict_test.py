
import json
import csv
import torch

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification
)

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models" / "xlm_roberta_oversampled"
DATA_PATH = ROOT / "data" / "processed" / "test.jsonl"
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

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

model = AutoModelForTokenClassification.from_pretrained(
    str(MODEL_PATH)
)

model.to(DEVICE)
model.eval()

print("Model loaded successfully.")

# ==========================================
# LOAD TEST DATA
# ==========================================

print("\nLoading unlabeled test dataset...")

with open(DATA_PATH, "r", encoding="utf-8") as file:
    dataset = [json.loads(line) for line in file]

print("Sentences loaded:", len(dataset))

# ==========================================
# GENERATE PREDICTIONS
# ==========================================

results = []
truncated_words = 0

print("\nGenerating token predictions...")

with torch.no_grad():

    for sentence_index, record in enumerate(dataset):

        words = record["words"]
        sentence_id = record.get("idx", sentence_index)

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

        truncated_words += (
            len(words) - len(included_word_ids)
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in encoding.items()
        }

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

        predictions = torch.argmax(
            probabilities,
            dim=-1
        ).cpu().tolist()

        previous_word_id = None

        for token_index, word_id in enumerate(word_ids):

            if word_id is None:
                previous_word_id = None
                continue

            if word_id == previous_word_id:
                continue

            previous_word_id = word_id

            predicted_id = predictions[token_index]
            confidence = probabilities[
                token_index, predicted_id
            ].item()

            results.append({
                "sentence_id": sentence_id,
                "word": words[word_id],
                "predicted_label": LABELS[predicted_id],
                "confidence": round(confidence, 4)
            })

        if (sentence_index + 1) % 500 == 0:
            print(
                f"Processed {sentence_index + 1}/"
                f"{len(dataset)} sentences"
            )

# ==========================================
# SAVE RESULTS
# ==========================================

output_file = OUTPUT_PATH / "test_predictions.csv"

with open(
    output_file,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "sentence_id",
            "word",
            "predicted_label",
            "confidence"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

# ==========================================
# SUMMARY
# ==========================================

print("\n========== TEST INFERENCE COMPLETE ==========")

print("Sentences processed:", len(dataset))
print("Tokens predicted:", len(results))
print("Words truncated:", truncated_words)

print("\nLabel distribution:")

for label in LABELS:
    count = sum(
        result["predicted_label"] == label
        for result in results
    )

    print(f"{label:12s}: {count}")

print("\nPredictions saved to:", output_file)
