
import json
import joblib

from pathlib import Path
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "models" / "logistic_regression_baseline.joblib"


def load_dataset():
    data = []

    with open(
        PROCESSED_DIR / "validation.jsonl",
        "r",
        encoding="utf-8"
    ) as file:
        for line in file:
            data.append(json.loads(line))

    return data


def extract_features(data):
    contexts = []
    labels = []

    for sentence in data:
        words = sentence["words"]

        for i, word in enumerate(words):
            previous_word = (
                words[i - 1].lower() if i > 0 else "<BOS>"
            )

            next_word = (
                words[i + 1].lower()
                if i < len(words) - 1
                else "<EOS>"
            )

            contexts.append(
                f"{previous_word} {word.lower()} {next_word}"
            )

            labels.append(sentence["lid"][i])

    return contexts, labels


def main():
    print("Loading validation dataset...")

    data = load_dataset()
    X_val, y_val = extract_features(data)

    print("Loading trained model...")

    model = joblib.load(MODEL_PATH)

    print("Generating predictions...")

    predictions = model.predict(X_val)

    labels = sorted(set(y_val) | set(predictions))

    matrix = confusion_matrix(
        y_val,
        predictions,
        labels=labels
    )

    print("\nLabels:", labels)
    print("\nConfusion Matrix:")
    print(matrix)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=labels
    )

    display.plot(
        cmap="Blues",
        xticks_rotation=45
    )

    plt.title("Logistic Regression Confusion Matrix")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
