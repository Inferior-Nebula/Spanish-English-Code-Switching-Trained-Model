
import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def load_dataset(split):
    file_path = PROCESSED_DIR / f"{split}.jsonl"

    with open(file_path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def analyze_split(data):
    label_counts = Counter()

    for sentence in data:
        label_counts.update(sentence["lid"])

    total_tokens = sum(label_counts.values())

    return label_counts, total_tokens


def main():
    train_data = load_dataset("train")
    validation_data = load_dataset("validation")

    train_counts, train_total = analyze_split(train_data)
    val_counts, val_total = analyze_split(validation_data)

    all_labels = sorted(set(train_counts) | set(val_counts))

    print("\n========== DATASET COMPARISON ==========")
    print(f"Training sentences:   {len(train_data):,}")
    print(f"Validation sentences: {len(validation_data):,}")
    print(f"Training tokens:      {train_total:,}")
    print(f"Validation tokens:    {val_total:,}")

    print("\n========== LABEL DISTRIBUTIONS ==========")
    print(f"{'Label':<15}{'Train %':>12}{'Val %':>12}{'Difference':>15}")

    for label in all_labels:
        train_pct = train_counts[label] / train_total * 100
        val_pct = val_counts[label] / val_total * 100
        difference = val_pct - train_pct

        print(
            f"{label:<15}"
            f"{train_pct:>11.2f}%"
            f"{val_pct:>11.2f}%"
            f"{difference:>+14.2f}%"
        )


if __name__ == "__main__":
    main()
