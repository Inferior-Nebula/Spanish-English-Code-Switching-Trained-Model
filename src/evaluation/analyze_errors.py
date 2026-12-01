
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

errors = pd.read_csv(
    RESULTS / "incorrect_predictions.csv"
)

all_tokens = pd.read_csv(
    RESULTS / "token_predictions.csv"
)

print("\n========== ERROR SUMMARY ==========")

print("Total incorrect predictions:", len(errors))

print("\nMost common incorrect label predictions:")

confusions = (
    errors.groupby(["actual", "predicted"])
    .size()
    .sort_values(ascending=False)
)

print(confusions.head(15))

print("\n========== MOST COMMON MISCLASSIFIED WORDS ==========")

word_errors = (
    errors.groupby(["word", "actual", "predicted"])
    .size()
    .sort_values(ascending=False)
)

print(word_errors.head(20))

print("\n========== EXAMPLE INCORRECT PREDICTIONS ==========")

for _, row in errors.head(30).iterrows():
    print(
        f"Sentence {row['sentence_id']} | "
        f"Word: {row['word']} | "
        f"Actual: {row['actual']} | "
        f"Predicted: {row['predicted']}"
    )

print("\n========== PER-LABEL ACCURACY ==========")

for label, group in all_tokens.groupby("actual"):
    accuracy = group["correct"].mean()

    print(
        f"{label}: {accuracy:.4%} "
        f"({group['correct'].sum()}/{len(group)})"
    )
